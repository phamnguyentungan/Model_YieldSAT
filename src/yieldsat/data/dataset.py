"""PyTorch Dataset and fold-safe normalization for multi-country YieldSAT."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from .constants import (
    CLAY_MEAN,
    CLAY_STD,
    DEM_PREFIXES,
    S2_10BANDS_INDICES_0BASE,
    VALID_SCL_VALUES,
    YIELD_FILENAME,
)
from .transforms import (
    apply_spatial_augmentation,
    encode_clay_latlon,
    encode_clay_time,
    extract_raw_weather_features,
    pad_or_crop_raster,
    parse_metadata_date,
    read_band_nan,
)


def extract_farm_id(field_id: str, metadata: Optional[Dict] = None) -> str:
    """Extract unique country-scoped farm identifier (e.g., 'Argentina_farm12')."""
    country = ""
    if metadata is not None:
        country = str(metadata.get("adm_units", {}).get("country", "")).strip()
        farm_ident = metadata.get("farm_identifier")
        if farm_ident:
            return f"{country}_{farm_ident}" if country else str(farm_ident)

    match = re.search(r"farm\d+", field_id)
    farm_tok = match.group(0) if match else field_id
    return f"{country}_{farm_tok}" if country else farm_tok


def extract_region_id(field_id: str, metadata: Optional[Dict] = None) -> str:
    """
    Extract normalized administrative region (province/state) identifier for LORO CV.
    Normalizes inconsistent spaces/underscores in YieldSAT metadata
    (e.g., 'Buenos Aires' and 'Buenos_Aires' -> 'Argentina_Buenos_Aires').
    """
    country = ""
    raw_region = ""
    if metadata is not None:
        adm = metadata.get("adm_units") or {}
        country = str(adm.get("country", "")).strip()
        for key in ("adm_unit0", "adm_1", "adm_unit1", "adm_2"):
            val = adm.get(key)
            if val is not None and str(val).strip():
                raw_region = str(val).strip()
                break

    if not raw_region:
        return extract_farm_id(field_id, metadata)

    norm_region = re.sub(r"[\s_]+", "_", raw_region).strip("_")
    return f"{country}_{norm_region}" if country else norm_region


@dataclass
class NormalizationStats:
    """Per-fold channel statistics fitted strictly on training folds."""

    adm_mean: np.ndarray
    adm_std: np.ndarray
    weather_mean: np.ndarray
    weather_std: np.ndarray
    yield_mean: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "adm_mean": self.adm_mean,
            "adm_std": self.adm_std,
            "weather_mean": self.weather_mean,
            "weather_std": self.weather_std,
            "yield_mean": float(self.yield_mean),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "NormalizationStats":
        return cls(
            adm_mean=np.asarray(data["adm_mean"], dtype=np.float32),
            adm_std=np.asarray(data["adm_std"], dtype=np.float32),
            weather_mean=np.asarray(data["weather_mean"], dtype=np.float32),
            weather_std=np.asarray(data["weather_std"], dtype=np.float32),
            yield_mean=float(data.get("yield_mean", 0.0)),
        )


class YieldSatDataset(Dataset):
    """
    Multi-country, multi-crop YieldSAT PyTorch Dataset.

    Supports:
    - All 4 YieldSAT countries (Argentina, Brazil, Germany, Uruguay) or a single country dir.
    - Filtering by country, crop, year, and yieldmap_quality.
    - Real Clay v1.5 cyclical `time` (per phenology window) and `latlon` encodings.
    - Leakage-free disk caching (Clay-normalized S2 + raw ADM/Weather).
    """

    def __init__(
        self,
        root_dir: str,
        cache_dir: Optional[str] = None,
        target_size: Tuple[int, int] = (224, 224),
        num_windows: int = 3,
        countries: Optional[Sequence[str]] = None,
        crops: Optional[Sequence[str]] = None,
        qualities: Optional[Sequence[str]] = None,
        years: Optional[Sequence[int]] = None,
        mask_non_positive_yield: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.target_h, self.target_w = int(target_size[0]), int(target_size[1])
        self.num_windows = int(num_windows)
        self.mask_non_positive_yield = mask_non_positive_yield
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        countries_set = {c.lower() for c in countries} if countries else None
        crops_set = {c.lower() for c in crops} if crops else None
        qualities_set = {q.lower() for q in qualities} if qualities else None
        years_set = {int(y) for y in years} if years else None

        records = []
        candidate_dirs = self._discover_field_dirs(self.root_dir, countries_set, crops_set)
        for field_dir in candidate_dirs:
            fid = field_dir.name
            meta_path = field_dir / f"metadata-{fid}.json"
            if not meta_path.exists():
                continue
            has_weather = (field_dir / "weather" / f"{fid}.csv").exists()
            has_yield = (field_dir / "yield_masks" / YIELD_FILENAME).exists()
            if not (has_weather and has_yield):
                continue

            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue

            country = str(meta.get("adm_units", {}).get("country", "")).strip()
            if not country:
                country = fid.split("_")[0]
            crop = str(meta.get("crop", "")).strip().lower()
            quality = str(meta.get("yieldmap_quality", "")).strip().lower()
            year = int(meta.get("year", 0))

            if countries_set is not None and country.lower() not in countries_set:
                continue
            if crops_set is not None and crop not in crops_set:
                continue
            if qualities_set is not None and quality not in qualities_set:
                continue
            if years_set is not None and year not in years_set:
                continue

            records.append(
                {
                    "path": field_dir,
                    "field_id": fid,
                    "farm_id": extract_farm_id(fid, meta),
                    "region_id": extract_region_id(fid, meta),
                    "country": country,
                    "crop": crop,
                    "year": year,
                    "quality": quality,
                }
            )

        self.field_paths: List[Path] = [r["path"] for r in records]
        self.field_ids: np.ndarray = np.array([r["field_id"] for r in records])
        self.farm_ids: np.ndarray = np.array([r["farm_id"] for r in records])
        self.region_ids: np.ndarray = np.array([r["region_id"] for r in records])
        self.countries: np.ndarray = np.array([r["country"] for r in records])
        self.crops: np.ndarray = np.array([r["crop"] for r in records])
        self.years: np.ndarray = np.array([r["year"] for r in records], dtype=np.int64)
        self.qualities: np.ndarray = np.array([r["quality"] for r in records])

        crop_counts = {
            str(c): int((self.crops == c).sum()) for c in sorted(set(self.crops.tolist()))
        }
        print(
            f"[Dataset] Loaded {len(self.field_paths)} fields | "
            f"Regions={len(set(self.region_ids.tolist()))} | "
            f"Farms={len(set(self.farm_ids.tolist()))} | "
            f"Years={sorted(set(self.years.tolist()))} | Crops={crop_counts}"
        )

    @staticmethod
    def _discover_field_dirs(
        root_dir: Path,
        countries_set: Optional[set],
        crops_set: Optional[set],
        max_depth: int = 4,
    ) -> List[Path]:
        """
        Fast directory scanner avoiding `rglob` descent into `s2_images/`, `scl_masks/`,
        `dem/`, `soil/`, `weather/`, `yield_masks/` (39k+ files on Kaggle GCS FUSE).
        """
        skip_subdirs = {"s2_images", "scl_masks", "dem", "soil", "weather", "yield_masks"}
        known_countries = {"argentina", "brazil", "germany", "uruguay"}
        known_crops = {"corn", "soybean", "wheat", "rapeseed", "rice"}
        found: List[Path] = []

        def _walk(cur: Path, depth: int) -> None:
            if depth > max_depth:
                return
            try:
                entries = list(os.scandir(cur))
            except OSError:
                return

            for entry in entries:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                name = entry.name
                lname = name.lower()
                if lname in skip_subdirs or name.startswith("."):
                    continue

                # Skip non-matching country directories immediately
                if countries_set is not None and lname in known_countries and lname not in countries_set:
                    continue

                p = Path(entry.path)
                # Fast check: is this a field directory?
                if "_field" in lname or (p / f"metadata-{name}.json").exists():
                    # Pre-filter by country/crop tokens in folder name to avoid extra I/O
                    tokens = set(lname.split("_"))
                    if countries_set is not None and (tokens & known_countries) and not (tokens & countries_set):
                        continue
                    if crops_set is not None and (tokens & known_crops) and not (tokens & crops_set):
                        continue
                    found.append(p)
                    continue

                _walk(p, depth + 1)

        _walk(root_dir, 0)
        found.sort()
        return found

    def __len__(self) -> int:
        return len(self.field_paths)

    def _get_phenology_windows(
        self, seeding_date: datetime, harvest_date: datetime
    ) -> List[Tuple[datetime, datetime]]:
        """Split growing season into `self.num_windows` phenological windows."""
        total_days = max(1, (harvest_date - seeding_date).days)
        if self.num_windows == 3:
            edges = [0.0, 0.35, 0.70, 1.0]
        else:
            edges = np.linspace(0.0, 1.0, self.num_windows + 1).tolist()

        windows: List[Tuple[datetime, datetime]] = []
        for i in range(self.num_windows):
            start = seeding_date + pd.Timedelta(days=int(total_days * edges[i]))
            end = seeding_date + pd.Timedelta(days=int(total_days * edges[i + 1]))
            windows.append((start, end))
        return windows

    def _load_sentinel2_time_series(
        self, field_dir: Path, seeding_date: datetime, harvest_date: datetime
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (s2_windows [W, 10, H, W], window_times [W, 4])."""
        s2_dir = field_dir / "s2_images"
        scl_dir = field_dir / "scl_masks"
        s2_files = sorted(s2_dir.glob("S2_L2A_*.tif"))

        image_records = []
        for f in s2_files:
            date_str = f.stem.split("_")[-1]
            img_date = datetime.strptime(date_str, "%Y%m%d")
            scl_file = scl_dir / f"S2_L2A_SCL_{date_str}.tif"
            image_records.append(
                {
                    "date": img_date,
                    "s2_path": f,
                    "scl_path": scl_file if scl_file.exists() else None,
                }
            )

        windows = self._get_phenology_windows(seeding_date, harvest_date)
        window_composites = []
        window_times = []

        for win_idx, (win_start, win_end) in enumerate(windows):
            is_last = win_idx == len(windows) - 1
            win_imgs = []
            win_dates = []
            for rec in image_records:
                in_win = (
                    (win_start <= rec["date"] <= win_end)
                    if is_last
                    else (win_start <= rec["date"] < win_end)
                )
                if not in_win:
                    continue

                with rasterio.open(rec["s2_path"]) as src:
                    raw_data = src.read()
                    if raw_data.shape[0] >= 12:
                        bands = raw_data[S2_10BANDS_INDICES_0BASE].astype(np.float32)
                    else:
                        bands = raw_data[:10].astype(np.float32)

                if rec["scl_path"] is not None:
                    with rasterio.open(rec["scl_path"]) as scl_src:
                        scl_mask = scl_src.read(1)
                        if scl_mask.shape == bands.shape[1:]:
                            bands[:, ~np.isin(scl_mask, VALID_SCL_VALUES)] = np.nan

                bands = pad_or_crop_raster(
                    bands, self.target_h, self.target_w, pad_value=np.nan
                )
                win_imgs.append(bands)
                win_dates.append(rec["date"])

            if win_imgs:
                stacked = np.stack(win_imgs, axis=0)
                win_median = np.full(
                    (10, self.target_h, self.target_w), np.nan, dtype=np.float32
                )
                valid_px = np.any(np.isfinite(stacked), axis=0)
                if valid_px.any():
                    win_median[valid_px] = np.nanmedian(stacked[:, valid_px], axis=0)
                mid_date = win_dates[len(win_dates) // 2]
            else:
                win_median = np.full(
                    (10, self.target_h, self.target_w), np.nan, dtype=np.float32
                )
                mid_date = win_start + (win_end - win_start) / 2

            win_median = (win_median - CLAY_MEAN[:, None, None]) / (
                CLAY_STD[:, None, None] + 1e-8
            )
            win_median = np.nan_to_num(win_median, nan=0.0)
            window_composites.append(win_median)
            window_times.append(encode_clay_time(mid_date))

        return (
            np.stack(window_composites, axis=0).astype(np.float32),
            np.stack(window_times, axis=0).astype(np.float32),
        )

    def _load_adm_and_targets(
        self, field_dir: Path, field_id: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dem_paths = [field_dir / "dem" / f"{prefix}-{field_id}.tif" for prefix in DEM_PREFIXES]
        soil_paths = sorted((field_dir / "soil").glob("*.tif"))

        adm_list = [
            pad_or_crop_raster(
                read_band_nan(p)[None, :, :],
                self.target_h,
                self.target_w,
                pad_value=np.nan,
            )[0]
            for p in dem_paths + soil_paths
        ]
        adm_raw = np.stack(adm_list, axis=0).astype(np.float32)

        yield_file = field_dir / "yield_masks" / YIELD_FILENAME
        yield_raw = read_band_nan(yield_file)[None, :, :]
        yield_arr = pad_or_crop_raster(
            yield_raw, self.target_h, self.target_w, pad_value=np.nan
        )

        if self.mask_non_positive_yield:
            yield_mask = (~np.isnan(yield_arr) & (yield_arr > 0)).astype(np.float32)
        else:
            yield_mask = (~np.isnan(yield_arr)).astype(np.float32)

        yield_arr = np.nan_to_num(yield_arr, nan=0.0).astype(np.float32)
        return adm_raw, yield_arr, yield_mask

    def _cache_path(self, field_id: str) -> Path:
        return self.cache_dir / f"{field_id}_w{self.num_windows}_v3.npz"

    def load_raw_sample(self, idx: int) -> Dict[str, object]:
        """Load raw (unnormalized ADM & weather) preprocessed arrays for a single field."""
        field_dir = self.field_paths[idx]
        field_id = field_dir.name

        if self.cache_dir is not None:
            cache_file = self._cache_path(field_id)
            if cache_file.exists():
                try:
                    with np.load(cache_file) as data:
                        return {
                            "weather_meta": data["weather_meta"].astype(np.float32),
                            "weather_stats": data["weather_stats"].astype(np.float32),
                            "s2_windows": data["s2_windows"].astype(np.float32),
                            "window_times": data["window_times"].astype(np.float32),
                            "latlon": data["latlon"].astype(np.float32),
                            "adm_raw": data["adm_raw"].astype(np.float32),
                            "target_yield": data["target_yield"].astype(np.float32),
                            "yield_mask": data["yield_mask"].astype(np.float32),
                            "farm_id": str(data["farm_id"].item()),
                            "crop": str(data["crop"].item()),
                            "country": str(data["country"].item()),
                            "year": int(data["year"].item()),
                            "field_id": field_id,
                        }
                except Exception:
                    pass  # Recompute if cache file is corrupted or outdated

        meta_file = field_dir / f"metadata-{field_id}.json"
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        seeding_date = parse_metadata_date(metadata["seeding_date"])
        harvest_date = parse_metadata_date(metadata["harvesting_date"])
        crop_type = str(metadata.get("crop", "")).strip().lower()
        country = str(metadata.get("adm_units", {}).get("country", "")).strip() or field_id.split("_")[0]
        year = int(metadata.get("year", 0))
        lat = float(metadata.get("centroid_latitude_wgs84", 0.0))
        lon = float(metadata.get("centroid_longitude_wgs84", 0.0))
        latlon = encode_clay_latlon(lat, lon)

        weather_meta, weather_stats = extract_raw_weather_features(
            field_dir / "weather" / f"{field_id}.csv",
            seeding_date,
            harvest_date,
            crop_type,
        )
        s2_windows, window_times = self._load_sentinel2_time_series(
            field_dir, seeding_date, harvest_date
        )
        adm_raw, yield_arr, yield_mask = self._load_adm_and_targets(field_dir, field_id)
        farm_id = extract_farm_id(field_id, metadata)

        if self.cache_dir is not None:
            final_path = self._cache_path(field_id)
            tmp_path = self.cache_dir / f".{field_id}_w{self.num_windows}_{os.getpid()}.tmp.npz"
            try:
                with open(tmp_path, "wb") as f_out:
                    np.savez(
                        f_out,
                        weather_meta=weather_meta,
                        weather_stats=weather_stats,
                        s2_windows=s2_windows.astype(np.float16),
                        window_times=window_times,
                        latlon=latlon,
                        adm_raw=adm_raw,
                        target_yield=yield_arr,
                        yield_mask=yield_mask,
                        farm_id=farm_id,
                        crop=crop_type,
                        country=country,
                        year=year,
                    )
                os.replace(tmp_path, final_path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        return {
            "weather_meta": weather_meta,
            "weather_stats": weather_stats,
            "s2_windows": s2_windows,
            "window_times": window_times,
            "latlon": latlon,
            "adm_raw": adm_raw,
            "target_yield": yield_arr,
            "yield_mask": yield_mask,
            "farm_id": farm_id,
            "crop": crop_type,
            "country": country,
            "year": year,
            "field_id": field_id,
        }

    def prebuild_cache(
        self,
        indices: Optional[Sequence[int]] = None,
        num_workers: int = 8,
    ) -> None:
        """Build missing disk cache files in parallel (6-8x faster on Kaggle GCS FUSE)."""
        if self.cache_dir is None:
            return
        target_indices = list(range(len(self.field_paths))) if indices is None else [int(i) for i in indices]
        missing = [
            idx
            for idx in target_indices
            if not self._cache_path(self.field_paths[idx].name).exists()
        ]
        if not missing:
            print(
                f"[Cache] All {len(target_indices)} fields already cached in '{self.cache_dir}'.",
                flush=True,
            )
            return

        already = len(target_indices) - len(missing)
        print(
            f"[Cache] Building {len(missing)} missing fields in parallel "
            f"(workers={num_workers}, already cached={already}/{len(target_indices)})...",
            flush=True,
        )
        done = 0
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(self.load_raw_sample, idx) for idx in missing]
            for fut in as_completed(futures):
                fut.result()
                done += 1
                if done % 10 == 0 or done == len(missing):
                    print(
                        f"[Cache] Cached {done}/{len(missing)} new fields "
                        f"({already + done}/{len(target_indices)} total)",
                        flush=True,
                    )

    def __getitem__(self, idx: int) -> Dict[str, object]:
        raw = self.load_raw_sample(idx)
        weather_vec = np.concatenate([raw["weather_meta"], raw["weather_stats"]], axis=0)
        adm_arr = np.nan_to_num(raw["adm_raw"], nan=0.0)
        return {
            "weather": torch.from_numpy(weather_vec.astype(np.float32)),
            "s2_windows": torch.from_numpy(raw["s2_windows"]),
            "window_times": torch.from_numpy(raw["window_times"]),
            "latlon": torch.from_numpy(raw["latlon"]),
            "adm": torch.from_numpy(adm_arr.astype(np.float32)),
            "target_yield": torch.from_numpy(raw["target_yield"]),
            "yield_mask": torch.from_numpy(raw["yield_mask"]),
            "farm_id": raw["farm_id"],
            "crop": raw["crop"],
            "country": raw["country"],
            "year": raw["year"],
            "field_id": raw["field_id"],
        }


# Backward-compatible alias
YieldSatArgentinaDataset = YieldSatDataset


def fit_normalization_stats(
    dataset: YieldSatDataset, indices: Sequence[int]
) -> NormalizationStats:
    """
    Compute channel-wise mean and std for ADM and Weather strictly on training indices.
    Uses streaming sum/sum-of-squares to avoid loading all rasters into RAM at once.
    """
    dataset.prebuild_cache(indices, num_workers=8)
    weather_list = []
    adm_sum: Optional[np.ndarray] = None
    adm_sq_sum: Optional[np.ndarray] = None
    adm_count: Optional[np.ndarray] = None
    yield_sum = 0.0
    yield_cnt = 0.0

    total = len(indices)
    for step, idx in enumerate(indices, start=1):
        raw = dataset.load_raw_sample(int(idx))
        if step % 50 == 0 or step == total:
            print(f"[Norm] Computed stats on {step}/{total} train fields...", flush=True)
        weather_list.append(raw["weather_stats"])

        y_arr = raw["target_yield"]
        y_mask = (raw["yield_mask"] > 0.5) & np.isfinite(y_arr)
        if y_mask.any():
            yield_sum += float(y_arr[y_mask].astype(np.float64).sum())
            yield_cnt += float(y_mask.sum())

        adm = raw["adm_raw"]  # (C, H, W), may contain NaNs
        valid = np.isfinite(adm)
        safe_adm = np.where(valid, adm, 0.0).astype(np.float64)

        c_sum = safe_adm.sum(axis=(1, 2))
        c_sq_sum = (safe_adm ** 2).sum(axis=(1, 2))
        c_cnt = valid.sum(axis=(1, 2)).astype(np.float64)

        if adm_sum is None:
            adm_sum, adm_sq_sum, adm_count = c_sum, c_sq_sum, c_cnt
        else:
            adm_sum += c_sum
            adm_sq_sum += c_sq_sum
            adm_count += c_cnt

    weather_arr = np.stack(weather_list, axis=0)
    weather_mean = np.nanmean(weather_arr, axis=0).astype(np.float32)
    weather_std = np.nanstd(weather_arr, axis=0).astype(np.float32)
    weather_std = np.where(weather_std < 1e-6, 1.0, weather_std)

    safe_cnt = np.maximum(adm_count, 1.0)
    adm_mean = (adm_sum / safe_cnt).astype(np.float32)
    adm_var = np.maximum((adm_sq_sum / safe_cnt) - (adm_mean.astype(np.float64) ** 2), 0.0)
    adm_std = np.sqrt(adm_var).astype(np.float32)
    adm_std = np.where(adm_std < 1e-6, 1.0, adm_std)
    yield_mean = float(yield_sum / max(yield_cnt, 1.0))

    return NormalizationStats(
        adm_mean=adm_mean,
        adm_std=adm_std,
        weather_mean=weather_mean,
        weather_std=weather_std,
        yield_mean=yield_mean,
    )


class NormalizedSubset(Dataset):
    """Subset wrapper applying fold-specific NormalizationStats and optional D4 augmentation."""

    def __init__(
        self,
        dataset: YieldSatDataset,
        indices: Sequence[int],
        stats: NormalizationStats,
        augment: bool = False,
    ):
        self.dataset = dataset
        self.indices = list(indices)
        self.stats = stats
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict[str, object]:
        raw = self.dataset.load_raw_sample(int(self.indices[i]))

        weather_norm = (raw["weather_stats"] - self.stats.weather_mean) / (
            self.stats.weather_std + 1e-8
        )
        weather_norm = np.clip(
            np.nan_to_num(weather_norm, nan=0.0, posinf=0.0, neginf=0.0),
            -10.0,
            10.0,
        )
        weather_vec = np.concatenate([raw["weather_meta"], weather_norm], axis=0).astype(
            np.float32
        )

        adm_norm = (raw["adm_raw"] - self.stats.adm_mean[:, None, None]) / (
            self.stats.adm_std[:, None, None] + 1e-8
        )
        adm_norm = np.clip(
            np.nan_to_num(adm_norm, nan=0.0, posinf=0.0, neginf=0.0),
            -10.0,
            10.0,
        ).astype(np.float32)

        s2_windows = raw["s2_windows"]
        target_yield = raw["target_yield"]
        yield_mask = raw["yield_mask"]

        if self.augment:
            s2_windows, adm_norm, target_yield, yield_mask, _, _ = apply_spatial_augmentation(
                s2_windows, adm_norm, target_yield, yield_mask
            )

        return {
            "weather": torch.from_numpy(weather_vec),
            "s2_windows": torch.from_numpy(s2_windows),
            "window_times": torch.from_numpy(raw["window_times"]),
            "latlon": torch.from_numpy(raw["latlon"]),
            "adm": torch.from_numpy(adm_norm),
            "target_yield": torch.from_numpy(target_yield),
            "yield_mask": torch.from_numpy(yield_mask),
            "farm_id": raw["farm_id"],
            "crop": raw["crop"],
            "country": raw["country"],
            "year": raw["year"],
            "field_id": raw["field_id"],
        }
