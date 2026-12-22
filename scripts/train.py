#!/usr/bin/env python3
"""
CLI training script for YieldSAT Multimodal & Clay-Only Benchmark Experiments.

Supports all 4 YieldSAT countries, per-crop subsetting, 3 official paper CV splits
(`kfold`, `loro`, `loyo`), both `clay_only` and `full` modes, Field+Pixel metrics,
and compact trainable-only checkpoints (~25-30 MB).

Examples (Kaggle):
    # Full Multimodal 10-fold CV on Argentina Wheat (ARG-W)
    python scripts/train.py --config configs/default.yaml --country Argentina --crop wheat --mode full --all-folds

    # Clay-only (S2-only) 10-fold CV on Argentina Soybean (ARG-S)
    python scripts/train.py --config configs/clay_only.yaml --country Argentina --crop soybean --all-folds

    # LORO or LOYO generalization test on ARG-S
    python scripts/train.py --config configs/default.yaml --country Argentina --crop soybean --split loro --all-folds
    python scripts/train.py --config configs/default.yaml --country Argentina --crop soybean --split loyo --all-folds
"""

import argparse
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

# Ensure `src/` is importable even without `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yieldsat.data import NormalizedSubset, YieldSatDataset, fit_normalization_stats
from yieldsat.engine import evaluate, save_prediction_figure, train_one_epoch, unwrap_model
from yieldsat.losses import MaskedMSELoss
from yieldsat.models import MultimodalYieldModel
from yieldsat.utils import load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YieldSAT Model (Clay-only / Full)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset root dir.")
    parser.add_argument("--ckpt-path", type=str, default=None, help="Override Clay checkpoint path.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override cache dir.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output dir.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["clay_only", "full"],
        default=None,
        help="Model mode: 'clay_only' (S2 only) or 'full' (S2 + ADM + Weather).",
    )
    parser.add_argument(
        "--country",
        type=str,
        nargs="+",
        default=None,
        help="Filter by country name(s), e.g. --country Argentina",
    )
    parser.add_argument(
        "--crop",
        type=str,
        nargs="+",
        default=None,
        help="Filter by crop name(s), e.g. --crop soybean",
    )
    parser.add_argument(
        "--quality",
        type=str,
        nargs="+",
        default=None,
        help="Optional yieldmap_quality filter, e.g. --quality good average",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["kfold", "kfold_random", "loro", "lofo", "loyo"],
        default=None,
        help="CV split protocol: 'kfold' (paper stratified 10-fold), 'kfold_random', 'loro' (Leave-One-Region-Out by normalized province/state), 'lofo' (Leave-One-Farm-Out), or 'loyo' (Leave-One-Year-Out).",
    )
    parser.add_argument("--n-splits", type=int, default=None, help="Override number of folds.")
    parser.add_argument("--num-windows", type=int, default=None, help="Override S2 phenology windows (e.g. 6).")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--no-latlon", action="store_true", help="Zero out Clay lat/lon input.")
    parser.add_argument("--no-time", action="store_true", help="Zero out Clay time input.")
    parser.add_argument("--no-skip", action="store_true", help="Disable 10m high-res S2 skip.")
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="1-based fold indices to run (e.g. --folds 1 2 3).",
    )
    parser.add_argument("--all-folds", action="store_true", help="Run all CV folds.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip folds that already have metrics.csv & best_model.pth and merge their results.",
    )
    return parser.parse_args()


def build_model(cfg: Dict[str, Any], ckpt_path: str) -> MultimodalYieldModel:
    mcfg = cfg["model"]
    ccfg = mcfg["clay"]
    dcfg = mcfg["decoder"]
    return MultimodalYieldModel(
        ckpt_path=ckpt_path,
        mode=mcfg.get("mode", "full"),
        use_adm=bool(mcfg.get("use_adm", True)),
        use_weather=bool(mcfg.get("use_weather", True)),
        use_s1=bool(mcfg.get("use_s1", False)),
        use_uav=bool(mcfg.get("use_uav", False)),
        use_highres_skip=bool(mcfg.get("use_highres_skip", True)),
        weather_input_dim=int(mcfg["weather_input_dim"]),
        weather_out_channels=int(mcfg["weather_out_channels"]),
        adm_in_channels=int(mcfg["adm_in_channels"]),
        adm_out_channels=int(mcfg["adm_out_channels"]),
        s1_out_channels=int(mcfg.get("s1_out_channels", 256)),
        uav_in_channels=int(mcfg.get("uav_in_channels", 4)),
        uav_out_channels=int(mcfg.get("uav_out_channels", 64)),
        num_windows=int(cfg["data"]["num_windows"]),
        clay_target_layers=ccfg["target_layers"],
        clay_embed_dim=int(ccfg["embed_dim"]),
        clay_out_dim=int(ccfg["out_fused_dim"]),
        temporal_aggregation=ccfg["temporal_aggregation"],
        gsd=float(ccfg["gsd"]),
        use_time=bool(ccfg.get("use_time", True)),
        use_latlon=bool(ccfg.get("use_latlon", True)),
        ppm_reduction_dim=int(dcfg["ppm_reduction_dim"]),
        ppm_bins=dcfg["ppm_bins"],
        out_channels=int(dcfg["out_channels"]),
        dropout=float(mcfg.get("dropout", 0.15)),
    )


def _safe_fold_slug(name: str) -> str:
    """Convert region/farm name (possibly accented) into a clean ASCII folder name."""
    norm = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", norm).strip("_")
    return slug or "unknown"


def _compute_r2_rmse(preds: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    if preds.size == 0:
        return float("nan"), float("nan")
    mse = float(np.mean((preds - targets) ** 2))
    rmse = float(np.sqrt(mse))
    ss_tot = float(np.sum((targets - float(np.mean(targets))) ** 2))
    r2 = (
        float(1.0 - float(np.sum((preds - targets) ** 2)) / ss_tot)
        if ss_tot > 1e-12
        else float("nan")
    )
    return r2, rmse


def _json_float(val: Any) -> Any:
    f = float(val)
    return f if math.isfinite(f) else None


def build_cv_splits(
    dataset: YieldSatDataset,
    split_protocol: str,
    n_splits: int,
    seed: int,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Create CV splits matching the YieldSAT paper protocols:
      - 'kfold': Standard K-fold CV (grouped by field, stratified by crop/farm/year).
      - 'loro':  Leave-One-Region-Out grouped by normalized province/state (region_id).
      - 'lofo':  Leave-One-Farm-Out grouped by farm_id.
      - 'loyo':  Leave-One-Year-Out grouped by harvest year.
    """
    n_samples = len(dataset)
    dummy_x = np.zeros(n_samples)
    splits: List[Tuple[str, np.ndarray, np.ndarray]] = []

    if split_protocol == "kfold":
        # Paper-aligned 10-fold CV: grouped by field (1 sample = 1 field) and
        # stratified by (crop, farm_id, year) via seeded round-robin assignment so
        # every region/farm and year is evenly distributed across all k folds.
        k = min(n_splits, n_samples)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_samples)
        # Stable sort by (crop, farm_id, year) after random tie-breaking
        sort_keys = [
            (str(dataset.crops[i]), str(dataset.farm_ids[i]), int(dataset.years[i]), pos)
            for pos, i in enumerate(perm)
        ]
        ordered = [perm[item[3]] for item in sorted(sort_keys)]
        fold_bins: List[List[int]] = [[] for _ in range(k)]
        for rank, sample_idx in enumerate(ordered):
            fold_bins[rank % k].append(int(sample_idx))
        all_idx = np.arange(n_samples)
        for idx, val_list in enumerate(fold_bins, start=1):
            va = np.array(sorted(val_list), dtype=np.int64)
            tr = np.setdiff1d(all_idx, va, assume_unique=True)
            splits.append((f"fold_{idx:02d}", tr, va))

    elif split_protocol == "kfold_random":
        k = min(n_splits, n_samples)
        unique_crops, crop_counts = np.unique(dataset.crops, return_counts=True)
        if len(unique_crops) > 1 and int(crop_counts.min()) >= k:
            splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            raw_splits = splitter.split(dummy_x, dataset.crops)
        else:
            splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
            raw_splits = splitter.split(dummy_x)
        for idx, (tr, va) in enumerate(raw_splits, start=1):
            splits.append((f"fold_{idx:02d}", tr, va))

    elif split_protocol == "loro":
        unique_regions = sorted(set(dataset.region_ids.tolist()))
        if len(unique_regions) < 2:
            raise RuntimeError(
                f"Need at least 2 unique regions for LORO, found {unique_regions}."
            )
        logo = LeaveOneGroupOut()
        for tr, va in logo.split(dummy_x, groups=dataset.region_ids):
            held_region = _safe_fold_slug(str(dataset.region_ids[va[0]]))
            splits.append((f"loro_{held_region}", tr, va))

    elif split_protocol == "lofo":
        unique_farms = sorted(set(dataset.farm_ids.tolist()))
        if len(unique_farms) < 2:
            raise RuntimeError(
                f"Need at least 2 unique farms for LOFO, found {len(unique_farms)}."
            )
        logo = LeaveOneGroupOut()
        for tr, va in logo.split(dummy_x, groups=dataset.farm_ids):
            held_farm = _safe_fold_slug(str(dataset.farm_ids[va[0]]))
            splits.append((f"lofo_{held_farm}", tr, va))

    elif split_protocol == "loyo":
        unique_years = sorted(set(dataset.years.tolist()))
        if len(unique_years) < 2:
            raise RuntimeError(f"Need at least 2 unique years for LOYO, found {unique_years}.")
        logo = LeaveOneGroupOut()
        for tr, va in logo.split(dummy_x, groups=dataset.years):
            held_year = int(dataset.years[va[0]])
            splits.append((f"loyo_{held_year}", tr, va))

    else:
        raise ValueError(f"Unknown split protocol '{split_protocol}'.")

    return splits


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir
    if args.ckpt_path is not None:
        cfg["paths"]["clay_ckpt"] = args.ckpt_path
    if args.cache_dir is not None:
        cfg["paths"]["cache_dir"] = args.cache_dir
    if args.output_dir is not None:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.mode is not None:
        cfg["model"]["mode"] = args.mode
    if args.country is not None:
        cfg["data"]["countries"] = args.country
    if args.crop is not None:
        cfg["data"]["crops"] = args.crop
    if args.quality is not None:
        cfg["data"]["qualities"] = args.quality
    if args.split is not None:
        cfg["training"]["split_protocol"] = args.split
    if args.n_splits is not None:
        cfg["training"]["n_splits"] = args.n_splits
    if args.num_windows is not None:
        cfg["data"]["num_windows"] = args.num_windows
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.no_latlon:
        cfg["model"]["clay"]["use_latlon"] = False
    if args.no_time:
        cfg["model"]["clay"]["use_time"] = False
    if args.no_skip:
        cfg["model"]["use_highres_skip"] = False
    if args.all_folds:
        cfg["training"]["folds_to_run"] = None
    elif args.folds is not None:
        cfg["training"]["folds_to_run"] = args.folds

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    print("=" * 65)
    print(f"YieldSAT Training | Mode={cfg['model']['mode']} | Device={device} (GPUs={n_gpus})")
    print(
        f"Data Filter       | Countries={cfg['data'].get('countries')} | "
        f"Crops={cfg['data'].get('crops')} | Split={cfg['training'].get('split_protocol', 'kfold')}"
    )
    print("=" * 65)

    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    full_dataset = YieldSatDataset(
        root_dir=cfg["paths"]["data_dir"],
        cache_dir=cfg["paths"]["cache_dir"],
        target_size=tuple(cfg["data"]["target_size"]),
        num_windows=int(cfg["data"]["num_windows"]),
        countries=cfg["data"].get("countries"),
        crops=cfg["data"].get("crops"),
        qualities=cfg["data"].get("qualities"),
        mask_non_positive_yield=bool(cfg["data"]["mask_non_positive_yield"]),
    )

    if len(full_dataset) == 0:
        raise RuntimeError(
            f"No valid fields found in '{cfg['paths']['data_dir']}' matching filters "
            f"(countries={cfg['data'].get('countries')}, crops={cfg['data'].get('crops')})."
        )

    # Pre-build missing cache files in parallel (8 threads) before training starts
    full_dataset.prebuild_cache(num_workers=8)

    split_protocol = cfg["training"].get("split_protocol", "kfold")
    n_splits = int(cfg["training"]["n_splits"])
    splits = build_cv_splits(full_dataset, split_protocol, n_splits, seed)
    folds_to_run = cfg["training"].get("folds_to_run")

    epochs = int(cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 2))
    pin_memory = bool(cfg["data"].get("pin_memory", True)) and device.type == "cuda"
    use_aug = bool(cfg["data"].get("augment", True))

    all_cv_rows: List[Dict[str, Any]] = []
    all_oof_field_rows: List[Dict[str, Any]] = []

    for fold_idx, (fold_name, train_idx, val_idx) in enumerate(splits, start=1):
        if folds_to_run is not None and fold_idx not in folds_to_run:
            continue

        fold_dir = output_dir / fold_name
        fold_dir.mkdir(parents=True, exist_ok=True)

        metrics_csv = fold_dir / "metrics.csv"
        field_pred_csv = fold_dir / "field_predictions.csv"
        ckpt_pth = fold_dir / "best_model.pth"
        if args.resume and metrics_csv.exists() and ckpt_pth.exists():
            try:
                prev_rows = pd.read_csv(metrics_csv).to_dict(orient="records")
                if prev_rows:
                    all_cv_rows.extend(prev_rows)
                    if field_pred_csv.exists():
                        prev_fields = pd.read_csv(field_pred_csv).to_dict(orient="records")
                        for r in prev_fields:
                            r.setdefault("fold", fold_idx)
                            r.setdefault("fold_name", fold_name)
                        all_oof_field_rows.extend(prev_fields)
                    print(
                        f"\n[Resume] Skipping completed {fold_name} "
                        f"(loaded {len(prev_rows)} row(s) from {metrics_csv})",
                        flush=True,
                    )
                    continue
            except Exception as exc:
                print(f"[Resume] Could not read {metrics_csv} ({exc}); re-running {fold_name}.")

        print(f"\n---> [{fold_name} ({fold_idx}/{len(splits)})] Train={len(train_idx)} | Val={len(val_idx)}")
        stats = fit_normalization_stats(full_dataset, train_idx)

        train_ds = NormalizedSubset(full_dataset, train_idx, stats, augment=use_aug)
        val_ds = NormalizedSubset(full_dataset, val_idx, stats, augment=False)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=(len(train_ds) >= batch_size),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        raw_model = build_model(cfg, cfg["paths"]["clay_ckpt"]).to(device)
        raw_model.init_output_bias(stats.yield_mean)
        print(f"[Model] Initialized output bias to train mean yield = {stats.yield_mean:.3f} t/ha")

        param_groups = raw_model.get_optimizer_param_groups(
            lr=float(cfg["training"]["lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
            gate_lr_mult=float(cfg["training"].get("gate_lr_mult", 20.0)),
        )

        model: nn.Module = raw_model
        if n_gpus > 1 and bool(cfg["training"].get("use_data_parallel", True)):
            print(f"[GPU] Wrapping model with DataParallel across {n_gpus} GPUs.")
            model = nn.DataParallel(model)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable_params)
        print(f"[Model] Trainable parameters: {n_trainable:,}")

        criterion = MaskedMSELoss(
            field_loss_weight=float(cfg["training"].get("field_loss_weight", 0.5))
        )
        optimizer = AdamW(param_groups)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = (
            torch.amp.GradScaler("cuda")
            if bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
            else None
        )

        best_val_loss = float("inf")
        best_metrics: Dict[str, Any] = {}
        best_group_rows: List[Dict[str, Any]] = []
        best_field_rows: List[Dict[str, Any]] = []
        best_sample = None
        history_rows: List[Dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                grad_clip_norm=float(cfg["training"].get("grad_clip_norm", 1.0)),
                scaler=scaler,
            )
            scheduler.step()

            val_metrics, group_rows, field_rows, sample_vis = evaluate(
                model, val_loader, criterion, device
            )
            lr_now = scheduler.get_last_lr()[0]
            ep_sec = time.perf_counter() - t_ep

            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_metrics["val_loss"],
                    "pixel_R2": val_metrics["pixel_R2"],
                    "pixel_RMSE": val_metrics["pixel_RMSE"],
                    "field_R2": val_metrics["field_R2"],
                    "field_RMSE": val_metrics["field_RMSE"],
                    "lr": lr_now,
                    "epoch_sec": ep_sec,
                }
            )

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] ({ep_sec:.1f}s) | "
                f"Train={train_loss:.4f} | Val={val_metrics['val_loss']:.4f} | "
                f"Pixel R2={val_metrics['pixel_R2']:.4f} RMSE={val_metrics['pixel_RMSE']:.4f} | "
                f"Field R2={val_metrics['field_R2']:.4f} RMSE={val_metrics['field_RMSE']:.4f} | "
                f"LR={lr_now:.2e}",
                flush=True,
            )

            is_better = math.isfinite(val_metrics["val_loss"]) and (
                val_metrics["val_loss"] < best_val_loss
            )
            if is_better or not best_group_rows:
                if math.isfinite(val_metrics["val_loss"]):
                    best_val_loss = val_metrics["val_loss"]
                best_metrics = val_metrics
                best_group_rows = group_rows
                best_field_rows = field_rows
                best_sample = sample_vis

                base_model = unwrap_model(model)
                torch.save(
                    {
                        "fold": fold_idx,
                        "fold_name": fold_name,
                        "epoch": epoch,
                        "trainable_state_dict": base_model.get_trainable_state_dict(),
                        "gates": base_model.get_gate_values(),
                        "metrics": val_metrics,
                        "norm_stats": stats.to_dict(),
                        "config": cfg,
                    },
                    fold_dir / "best_model.pth",
                )

        # Save fold artifacts
        pd.DataFrame(history_rows).to_csv(fold_dir / "training_history.csv", index=False)
        pd.DataFrame(best_field_rows).to_csv(fold_dir / "field_predictions.csv", index=False)
        for r in best_field_rows:
            all_oof_field_rows.append({"fold": fold_idx, "fold_name": fold_name, **r})

        fold_metric_rows = [{"fold": fold_idx, "fold_name": fold_name, **r} for r in best_group_rows]
        pd.DataFrame(fold_metric_rows).to_csv(fold_dir / "metrics.csv", index=False)
        all_cv_rows.extend(fold_metric_rows)

        if best_sample is not None:
            save_prediction_figure(best_sample, fold_dir / "validation_example.png")

        gates = unwrap_model(model).get_gate_values()
        gate_str = f" | Gates={gates}" if gates else ""
        print(
            f"[{fold_name} Best] Pixel R2={best_metrics.get('pixel_R2', 0.0):.4f} "
            f"RMSE={best_metrics.get('pixel_RMSE', float('nan')):.4f} | "
            f"Field R2={best_metrics.get('field_R2', 0.0):.4f} "
            f"RMSE={best_metrics.get('field_RMSE', float('nan')):.4f}{gate_str}",
            flush=True,
        )

        # Free GPU VRAM cleanly before instantiating the next fold's model
        del raw_model, model, optimizer, scheduler, scaler, train_loader, val_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save overall CV summary
    cv_df = pd.DataFrame(all_cv_rows)
    cv_df.to_csv(output_dir / "cv_results.csv", index=False)

    summary: Dict[str, Any] = {}
    if not cv_df.empty:
        for grp, sub in cv_df.groupby("group"):
            px_w = sub["n_pixels"].to_numpy(dtype=np.float64)
            px_rmse = sub["pixel_RMSE"].to_numpy(dtype=np.float64)
            valid_w = np.isfinite(px_rmse) & (px_w > 0)
            px_rmse_weighted = (
                float(np.sqrt(np.sum(px_w[valid_w] * (px_rmse[valid_w] ** 2)) / np.sum(px_w[valid_w])))
                if valid_w.any()
                else float("nan")
            )
            summary[str(grp)] = {
                "n_folds": int(len(sub)),
                "n_fields_total": int(sub["n_fields"].sum()),
                "pixel_R2_mean": _json_float(sub["pixel_R2"].mean()),
                "pixel_R2_std": _json_float(sub["pixel_R2"].std(ddof=0)),
                "pixel_RMSE_mean": _json_float(sub["pixel_RMSE"].mean()),
                "pixel_RMSE_std": _json_float(sub["pixel_RMSE"].std(ddof=0)),
                "pixel_RMSE_weighted": _json_float(px_rmse_weighted),
                "field_R2_mean": _json_float(sub["field_R2"].mean()),
                "field_R2_std": _json_float(sub["field_R2"].std(ddof=0)),
                "field_RMSE_mean": _json_float(sub["field_RMSE"].mean()),
                "field_RMSE_std": _json_float(sub["field_RMSE"].std(ddof=0)),
            }

    if all_oof_field_rows:
        oof_df = pd.DataFrame(all_oof_field_rows)
        oof_df.to_csv(output_dir / "oof_field_predictions.csv", index=False)
        oof_p = oof_df["pred_mean"].to_numpy(dtype=np.float64)
        oof_t = oof_df["gt_mean"].to_numpy(dtype=np.float64)
        oof_r2, oof_rmse = _compute_r2_rmse(oof_p, oof_t)
        summary["OOF_POOLED"] = {
            "n_fields": int(len(oof_df)),
            "field_R2": _json_float(oof_r2),
            "field_RMSE": _json_float(oof_rmse),
        }

    with open(output_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 65)
    print(f"[Done] Saved cv_results.csv and cv_summary.json to {output_dir}")
    print(json.dumps(summary, indent=2))
    print("=" * 65)


if __name__ == "__main__":
    main()
