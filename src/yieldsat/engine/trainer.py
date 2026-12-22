"""Training, Field/Pixel evaluation, UDA (CORAL), and visualization routines."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return underlying module if wrapped in DataParallel / DistributedDataParallel."""
    return model.module if hasattr(model, "module") else model


def _forward_batch(
    model: nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
    return_features: bool = False,
):
    s2_windows = batch["s2_windows"].to(device, non_blocking=True)
    weather = batch["weather"].to(device, non_blocking=True) if "weather" in batch else None
    adm = batch["adm"].to(device, non_blocking=True) if "adm" in batch else None
    window_times = (
        batch["window_times"].to(device, non_blocking=True)
        if "window_times" in batch
        else None
    )
    latlon = batch["latlon"].to(device, non_blocking=True) if "latlon" in batch else None
    s1_windows = (
        batch["s1_windows"].to(device, non_blocking=True)
        if "s1_windows" in batch and batch["s1_windows"] is not None
        else None
    )
    uav = (
        batch["uav"].to(device, non_blocking=True)
        if "uav" in batch and batch["uav"] is not None
        else None
    )

    return model(
        s2_windows=s2_windows,
        weather=weather,
        adm=adm,
        window_times=window_times,
        latlon=latlon,
        s1_windows=s1_windows,
        uav=uav,
        return_features=return_features,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float = 1.0,
    scaler: Optional[torch.amp.GradScaler] = None,
    target_loader: Optional[DataLoader] = None,
    da_criterion: Optional[nn.Module] = None,
    da_weight: float = 0.0,
) -> float:
    """
    Run one training epoch and return mean loss.
    Optionally performs Unsupervised Domain Adaptation (e.g. Deep CORAL) when
    `target_loader`, `da_criterion`, and `da_weight > 0` are provided.
    """
    model.train()
    total_loss = 0.0
    valid_batches = 0
    use_amp = scaler is not None and device.type == "cuda"
    use_da = target_loader is not None and da_criterion is not None and da_weight > 0.0
    target_iter = iter(target_loader) if use_da else None

    for batch in loader:
        target = batch["target_yield"].to(device, non_blocking=True)
        mask = batch["yield_mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if use_da:
                pred, src_feat = _forward_batch(model, batch, device, return_features=True)
                sup_loss = criterion(pred, target, mask)

                try:
                    t_batch = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_loader)
                    t_batch = next(target_iter)

                _, tgt_feat = _forward_batch(model, t_batch, device, return_features=True)
                da_loss = da_criterion(src_feat, tgt_feat)
                loss = sup_loss + da_weight * da_loss
            else:
                pred = _forward_batch(model, batch, device, return_features=False)
                loss = criterion(pred, target, mask)

        if not torch.isfinite(loss) or loss.item() <= 0.0:
            continue

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip_norm,
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip_norm,
            )
            optimizer.step()

        total_loss += float(loss.item())
        valid_batches += 1

    return total_loss / max(1, valid_batches)


def _compute_regression_metrics(
    preds: np.ndarray, targets: np.ndarray
) -> Tuple[float, float]:
    if preds.size == 0:
        return float("nan"), float("nan")
    rmse = math.sqrt(float(np.mean((preds - targets) ** 2)))
    r2 = float(r2_score(targets, preds)) if np.unique(targets).size > 1 else float("nan")
    return r2, rmse


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Evaluate model on a validation/test loader at BOTH Pixel-Level and Field-Level,
    matching the YieldSAT paper's official benchmark tables.

    Returns:
        metrics: overall dict (`val_loss`, `pixel_R2`, `pixel_RMSE`, `field_R2`, `field_RMSE`,
                 `n_fields`, `n_pixels`).
        group_rows: list of dicts with `ALL` + per-crop breakdown (for `metrics.csv` / `cv_results.csv`).
        field_rows: list of per-field mean prediction vs ground truth (for `field_predictions.csv`).
        sample_vis: sample dict for saving a visual comparison figure.
    """
    model.eval()
    total_loss = 0.0
    valid_batches = 0

    pixel_preds_by_crop: Dict[str, List[np.ndarray]] = {}
    pixel_targets_by_crop: Dict[str, List[np.ndarray]] = {}
    field_rows: List[Dict[str, Any]] = []
    sample_vis: Optional[Dict[str, Any]] = None

    for batch_idx, batch in enumerate(loader):
        target = batch["target_yield"].to(device, non_blocking=True)
        mask = batch["yield_mask"].to(device, non_blocking=True)

        pred = _forward_batch(model, batch, device, return_features=False)
        loss = criterion(pred, target, mask)
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            valid_batches += 1

        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        mask_np = mask.cpu().numpy()

        batch_size = pred_np.shape[0]
        crops = batch.get("crop", ["unknown"] * batch_size)
        field_ids = batch.get("field_id", [f"field_{i}" for i in range(batch_size)])
        farm_ids = batch.get("farm_id", ["unknown"] * batch_size)
        countries = batch.get("country", ["unknown"] * batch_size)
        years = batch.get("year", [0] * batch_size)

        for i in range(batch_size):
            valid = (mask_np[i, 0] > 0.5) & np.isfinite(target_np[i, 0]) & np.isfinite(pred_np[i, 0])
            if not valid.any():
                continue

            p_vals = pred_np[i, 0][valid]
            t_vals = target_np[i, 0][valid]
            crop_name = str(crops[i])

            pixel_preds_by_crop.setdefault(crop_name, []).append(p_vals)
            pixel_targets_by_crop.setdefault(crop_name, []).append(t_vals)

            y_val = int(years[i].item()) if hasattr(years[i], "item") else int(years[i])
            field_rows.append(
                {
                    "field_id": str(field_ids[i]),
                    "farm_id": str(farm_ids[i]),
                    "country": str(countries[i]),
                    "crop": crop_name,
                    "year": y_val,
                    "n_pixels": int(valid.sum()),
                    "gt_mean": float(np.mean(t_vals)),
                    "pred_mean": float(np.mean(p_vals)),
                    "field_abs_err": float(abs(np.mean(p_vals) - np.mean(t_vals))),
                }
            )

        if batch_idx == 0:
            sample_vis = {
                "target": target_np[0, 0],
                "pred": pred_np[0, 0],
                "mask": mask_np[0, 0],
                "farm_id": str(farm_ids[0]),
                "field_id": str(field_ids[0]),
            }

    all_p = [arr for lst in pixel_preds_by_crop.values() for arr in lst]
    all_t = [arr for lst in pixel_targets_by_crop.values() for arr in lst]

    if all_p:
        all_p_arr = np.concatenate(all_p, axis=0)
        all_t_arr = np.concatenate(all_t, axis=0)
        pixel_r2, pixel_rmse = _compute_regression_metrics(all_p_arr, all_t_arr)
    else:
        all_p_arr = np.array([], dtype=np.float32)
        pixel_r2, pixel_rmse = float("nan"), float("nan")

    f_preds = np.array([r["pred_mean"] for r in field_rows], dtype=np.float32)
    f_targets = np.array([r["gt_mean"] for r in field_rows], dtype=np.float32)
    field_r2, field_rmse = _compute_regression_metrics(f_preds, f_targets)

    metrics = {
        "val_loss": total_loss / max(1, valid_batches),
        "n_fields": len(field_rows),
        "n_pixels": int(all_p_arr.size),
        "pixel_R2": pixel_r2,
        "pixel_RMSE": pixel_rmse,
        "field_R2": field_r2,
        "field_RMSE": field_rmse,
    }

    group_rows: List[Dict[str, Any]] = [
        {
            "group": "ALL",
            "n_fields": len(field_rows),
            "n_pixels": int(all_p_arr.size),
            "pixel_R2": pixel_r2,
            "pixel_RMSE": pixel_rmse,
            "field_R2": field_r2,
            "field_RMSE": field_rmse,
        }
    ]

    for crop_name in sorted(pixel_preds_by_crop.keys()):
        cp = np.concatenate(pixel_preds_by_crop[crop_name], axis=0)
        ct = np.concatenate(pixel_targets_by_crop[crop_name], axis=0)
        c_pr2, c_prmse = _compute_regression_metrics(cp, ct)

        c_fields = [r for r in field_rows if r["crop"] == crop_name]
        c_fp = np.array([r["pred_mean"] for r in c_fields], dtype=np.float32)
        c_ft = np.array([r["gt_mean"] for r in c_fields], dtype=np.float32)
        c_fr2, c_frmse = _compute_regression_metrics(c_fp, c_ft)

        group_rows.append(
            {
                "group": crop_name,
                "n_fields": len(c_fields),
                "n_pixels": int(cp.size),
                "pixel_R2": c_pr2,
                "pixel_RMSE": c_prmse,
                "field_R2": c_fr2,
                "field_RMSE": c_frmse,
            }
        )

    return metrics, group_rows, field_rows, sample_vis


def save_prediction_figure(sample: Dict[str, Any], save_path: Path) -> None:
    """Save side-by-side Ground Truth, Prediction (shared color scale), and Yield Mask."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    mask = sample["mask"] > 0.5
    gt_masked = np.where(mask, sample["target"], np.nan)
    pred_masked = np.where(mask, sample["pred"], np.nan)

    valid_vals = gt_masked[np.isfinite(gt_masked)]
    vmin = float(np.nanpercentile(valid_vals, 2)) if valid_vals.size > 0 else 0.0
    vmax = float(np.nanpercentile(valid_vals, 98)) if valid_vals.size > 0 else 10.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(gt_masked, cmap="YlGn", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Ground Truth: {sample['field_id']}")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], label="t/ha")

    im1 = axes[1].imshow(pred_masked, cmap="YlGn", vmin=vmin, vmax=vmax)
    axes[1].set_title("Prediction")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], label="t/ha")

    axes[2].imshow(mask.astype(np.float32), cmap="gray")
    axes[2].set_title("Valid Yield Mask")
    axes[2].axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
