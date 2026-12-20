"""Raster, temporal, geospatial, weather, and augmentation utilities."""

from datetime import datetime
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import rasterio

from .constants import TEMP_FEATURES, WEATHER_FEATURES


def parse_metadata_date(date_str: str) -> datetime:
    """Parse date strings formatted as DD.MM.YYYY from YieldSAT metadata."""
    return datetime.strptime(date_str.strip(), "%d.%m.%Y")


def encode_clay_time(dt: datetime) -> np.ndarray:
    """
    Encode a timestamp into Clay v1.5's 4D cyclical representation:
    [sin(week), cos(week), sin(hour), cos(hour)].
    """
    week = dt.isocalendar()[1] * 2.0 * math.pi / 52.0
    hour = (dt.hour if dt.hour > 0 else 12) * 2.0 * math.pi / 24.0
    return np.array(
        [math.sin(week), math.cos(week), math.sin(hour), math.cos(hour)],
        dtype=np.float32,
    )


def encode_clay_latlon(lat: float, lon: float) -> np.ndarray:
    """
    Encode WGS84 (latitude, longitude) in degrees into Clay v1.5's 4D cyclical representation:
    [sin(lat), cos(lat), sin(lon), cos(lon)].
    """
    lat_rad = math.radians(float(lat))
    lon_rad = math.radians(float(lon))
    return np.array(
        [math.sin(lat_rad), math.cos(lat_rad), math.sin(lon_rad), math.cos(lon_rad)],
        dtype=np.float32,
    )


def read_band_nan(path: Path) -> np.ndarray:
    """Read a single raster band with NoData safely converted to np.nan."""
    with rasterio.open(path) as src:
        return src.read(1, masked=True).astype(np.float32).filled(np.nan)


def pad_or_crop_raster(
    array: np.ndarray,
    target_h: int = 224,
    target_w: int = 224,
    pad_value: float = np.nan,
) -> np.ndarray:
    """Center-pad or center-crop a (C, H, W) raster to (C, target_h, target_w)."""
    _, h, w = array.shape

    if h < target_h:
        pad_top = (target_h - h) // 2
        pad_bottom = target_h - h - pad_top
        array = np.pad(
            array,
            ((0, 0), (pad_top, pad_bottom), (0, 0)),
            mode="constant",
            constant_values=pad_value,
        )
    elif h > target_h:
        start_h = (h - target_h) // 2
        array = array[:, start_h : start_h + target_h, :]

    if w < target_w:
        pad_left = (target_w - w) // 2
        pad_right = target_w - w - pad_left
        array = np.pad(
            array,
            ((0, 0), (0, 0), (pad_left, pad_right)),
            mode="constant",
            constant_values=pad_value,
        )
    elif w > target_w:
        start_w = (w - target_w) // 2
        array = array[:, :, start_w : start_w + target_w]

    return array


def apply_spatial_augmentation(
    s2_windows: np.ndarray,
    adm: np.ndarray,
    target_yield: np.ndarray,
    yield_mask: np.ndarray,
    s1_windows: Optional[np.ndarray] = None,
    uav: Optional[np.ndarray] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """
    Apply synchronized dihedral (D4) spatial augmentations:
    random horizontal flip, vertical flip, and 90-degree rotations.
    All arrays keep their spatial axes at (-2, -1).
    """
    do_hflip = np.random.rand() < 0.5
    do_vflip = np.random.rand() < 0.5
    k_rot = int(np.random.randint(0, 4))

    def _transform(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        out = arr
        if do_hflip:
            out = np.flip(out, axis=-1)
        if do_vflip:
            out = np.flip(out, axis=-2)
        if k_rot > 0:
            out = np.rot90(out, k=k_rot, axes=(-2, -1))
        return np.ascontiguousarray(out)

    return (
        _transform(s2_windows),
        _transform(adm),
        _transform(target_yield),
        _transform(yield_mask),
        _transform(s1_windows),
        _transform(uav),
    )


def extract_raw_weather_features(
    weather_csv_path: Path,
    seeding_date: datetime,
    harvest_date: datetime,
    crop_type: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract unnormalized seasonal + 3-stage (early/mid/late) weather statistics and crop metadata.

    Returns:
        weather_meta:  shape (2,)  -> [c3_c4_code, duration_days / 100.0]
        weather_stats: shape (28,) -> 16 whole-season [mean, std, min, max] x 4 vars
                                      + 12 per-stage (early/mid/late) [Tmean, Tmax, Tmin, Prec_sum]
    """
    df = pd.read_csv(weather_csv_path)
    date_col = "date" if "date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])

    mask = (df[date_col] >= seeding_date) & (df[date_col] <= harvest_date)
    season_df = df.loc[mask].copy()

    if season_df.empty:
        # Fallback to full CSV if season dates slightly miss weather range
        season_df = df.copy()
    if season_df.empty:
        raise ValueError(f"Empty weather CSV for {weather_csv_path}")

    # Convert Kelvin to Celsius if temperature values appear to be in Kelvin
    for col in TEMP_FEATURES:
        if col in season_df.columns:
            season_df[col] = np.where(
                season_df[col] > 200.0,
                season_df[col] - 273.15,
                season_df[col],
            )

    stats = []
    for feat in WEATHER_FEATURES:
        if feat in season_df.columns:
            vals = season_df[feat].to_numpy(dtype=np.float32)
            if np.all(np.isnan(vals)):
                stats.extend([0.0, 0.0, 0.0, 0.0])
            else:
                stats.extend(
                    [
                        float(np.nanmean(vals)),
                        float(np.nanstd(vals)) if len(vals) > 1 else 0.0,
                        float(np.nanmin(vals)),
                        float(np.nanmax(vals)),
                    ]
                )
        else:
            stats.extend([0.0, 0.0, 0.0, 0.0])

    # 3-stage phenology weather summaries (early 0-35%, mid 35-70%, late 70-100%)
    total_days = max(1, (harvest_date - seeding_date).days)
    stage_edges = [
        (seeding_date, seeding_date + pd.Timedelta(days=int(total_days * 0.35))),
        (
            seeding_date + pd.Timedelta(days=int(total_days * 0.35)),
            seeding_date + pd.Timedelta(days=int(total_days * 0.70)),
        ),
        (seeding_date + pd.Timedelta(days=int(total_days * 0.70)), harvest_date),
    ]
    for s_idx, (s_start, s_end) in enumerate(stage_edges):
        if s_idx == 2:
            sub = season_df.loc[(season_df[date_col] >= s_start) & (season_df[date_col] <= s_end)]
        else:
            sub = season_df.loc[(season_df[date_col] >= s_start) & (season_df[date_col] < s_end)]
        if sub.empty:
            sub = season_df

        def _safe_stat(col_name: str, fn) -> float:
            if col_name not in sub.columns:
                return 0.0
            arr = sub[col_name].to_numpy(dtype=np.float32)
            if arr.size == 0 or np.all(np.isnan(arr)):
                return 0.0
            return float(fn(arr))

        stats.extend(
            [
                _safe_stat("Temp_mean", np.nanmean),
                _safe_stat("Temp_max", np.nanmax),
                _safe_stat("Temp_min", np.nanmin),
                _safe_stat("Total_prec", np.nansum),
            ]
        )

    c3_c4_code = 1.0 if any(c in crop_type.lower() for c in ("corn", "maize")) else 0.0
    duration_days = max(1, (harvest_date - seeding_date).days)
    duration_scaled = duration_days / 100.0

    weather_meta = np.array([c3_c4_code, duration_scaled], dtype=np.float32)
    weather_stats = np.array(stats, dtype=np.float32)
    return weather_meta, weather_stats
