#!/usr/bin/env python3
"""
Domain Adaptation CLI for YieldSAT (Cross-Country & Future Vietnam Rice + S1/UAV).

Supports three DA regimes:
  1. `zero_shot`: Load source checkpoint -> evaluate directly on target domain.
  2. `uda_coral`: Unsupervised Domain Adaptation using Deep CORAL alignment on
                  labeled source + unlabeled target batches (no target yield labels).
  3. `few_shot`:  Load source checkpoint (Core + Decoder) -> fine-tune on a small
                  fraction of labeled target fields (`--target-ratio 0.1`), with
                  Zero-Init Gated support for plugging in new S1 / UAV branches.

Examples:
    # Zero-shot ARG-W -> DEU-W
    python scripts/domain_adapt.py --config configs/domain_adaptation.yaml \
        --source-ckpt outputs/arg_w/fold_01/best_model.pth --method zero_shot

    # UDA (Deep CORAL) ARG-W -> DEU-W
    python scripts/domain_adapt.py --config configs/domain_adaptation.yaml \
        --source-ckpt outputs/arg_w/fold_01/best_model.pth --method uda_coral --coral-weight 0.5

    # Few-shot Fine-tuning (10% target labels) ARG-W -> DEU-W
    python scripts/domain_adapt.py --config configs/domain_adaptation.yaml \
        --source-ckpt outputs/arg_w/fold_01/best_model.pth --method few_shot --target-ratio 0.10
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yieldsat.data import (
    NormalizationStats,
    NormalizedSubset,
    YieldSatDataset,
    fit_normalization_stats,
)
from yieldsat.engine import evaluate, save_prediction_figure, train_one_epoch, unwrap_model
from yieldsat.losses import DeepCORALLoss, MaskedMSELoss
from yieldsat.models import MultimodalYieldModel
from yieldsat.utils import load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YieldSAT Domain Adaptation Runner")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "domain_adaptation.yaml"),
        help="Path to DA YAML config.",
    )
    parser.add_argument(
        "--source-ckpt",
        type=str,
        required=True,
        help="Path to pretrained source `best_model.pth` checkpoint.",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["zero_shot", "uda_coral", "few_shot"],
        default=None,
        help="Domain adaptation method.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["clay_only", "full"],
        default=None,
        help="Override model mode ('clay_only' or 'full').",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset root dir.")
    parser.add_argument("--ckpt-path", type=str, default=None, help="Override Clay checkpoint path.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override cache dir.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output dir.")
    parser.add_argument("--source-country", type=str, nargs="+", default=None)
    parser.add_argument("--source-crop", type=str, nargs="+", default=None)
    parser.add_argument("--target-country", type=str, nargs="+", default=None)
    parser.add_argument("--target-crop", type=str, nargs="+", default=None)
    parser.add_argument("--target-ratio", type=float, default=None, help="Labeled target fraction for few_shot.")
    parser.add_argument("--coral-weight", type=float, default=None, help="CORAL loss weight for uda_coral.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--target-norm",
        action="store_true",
        help="Compute ADM/Weather normalization stats on target domain inputs (no labels used).",
    )
    return parser.parse_args()


def build_model_from_cfg(cfg: Dict[str, Any], ckpt_path: str) -> MultimodalYieldModel:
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
        use_latlon=bool(ccfg.get("use_latlon", False)),
        ppm_reduction_dim=int(dcfg["ppm_reduction_dim"]),
        ppm_bins=dcfg["ppm_bins"],
        out_channels=int(dcfg["out_channels"]),
        dropout=float(mcfg.get("dropout", 0.15)),
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    da_cfg = cfg["domain_adaptation"]

    if args.method is not None:
        da_cfg["method"] = args.method
    if args.mode is not None:
        cfg["model"]["mode"] = args.mode
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir
    if args.ckpt_path is not None:
        cfg["paths"]["clay_ckpt"] = args.ckpt_path
    if args.cache_dir is not None:
        cfg["paths"]["cache_dir"] = args.cache_dir
    if args.output_dir is not None:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.source_country is not None:
        da_cfg["source_countries"] = args.source_country
    if args.source_crop is not None:
        da_cfg["source_crops"] = args.source_crop
    if args.target_country is not None:
        da_cfg["target_countries"] = args.target_country
    if args.target_crop is not None:
        da_cfg["target_crops"] = args.target_crop
    if args.target_ratio is not None:
        da_cfg["few_shot_ratio"] = args.target_ratio
    if args.coral_weight is not None:
        da_cfg["coral_weight"] = args.coral_weight
    if args.epochs is not None:
        da_cfg["epochs"] = args.epochs
    if args.lr is not None:
        da_cfg["lr"] = args.lr
    if args.target_norm:
        da_cfg["use_target_norm"] = True

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    method = da_cfg["method"]
    output_dir = Path(cfg["paths"]["output_dir"]) / method
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load source checkpoint
    src_payload = torch.load(args.source_ckpt, map_location="cpu", weights_only=False)
    src_stats = NormalizationStats.from_dict(src_payload["norm_stats"])

    model: nn.Module = build_model_from_cfg(cfg, cfg["paths"]["clay_ckpt"]).to(device)
    missing, unexpected = unwrap_model(model).load_trainable_state_dict(
        src_payload["trainable_state_dict"], strict=False
    )
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpus > 1 and bool(cfg["training"].get("use_data_parallel", True)):
        print(f"[GPU] Wrapping DA model with DataParallel across {n_gpus} GPUs.")
        model = nn.DataParallel(model)
    print(f"[DA] Loaded source checkpoint '{args.source_ckpt}'")
    print(f"[DA] Missing trainable keys (new branches, e.g. S1/UAV): {len(missing)} | Unexpected: {len(unexpected)}")

    target_ds = YieldSatDataset(
        root_dir=cfg["paths"]["data_dir"],
        cache_dir=cfg["paths"]["cache_dir"],
        target_size=tuple(cfg["data"]["target_size"]),
        num_windows=int(cfg["data"]["num_windows"]),
        countries=da_cfg.get("target_countries"),
        crops=da_cfg.get("target_crops"),
        mask_non_positive_yield=bool(cfg["data"]["mask_non_positive_yield"]),
    )
    if len(target_ds) == 0:
        raise RuntimeError("Target dataset is empty. Check target_countries/target_crops.")
    target_ds.prebuild_cache(num_workers=8)

    all_target_idx = np.arange(len(target_ds))
    use_target_norm = bool(da_cfg.get("use_target_norm", True))
    tgt_stats = fit_normalization_stats(target_ds, all_target_idx) if use_target_norm else src_stats

    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 2))
    pin_memory = bool(cfg["data"].get("pin_memory", True)) and device.type == "cuda"
    criterion = MaskedMSELoss(
        field_loss_weight=float(cfg["training"].get("field_loss_weight", 0.5))
    )

    if method == "zero_shot":
        eval_ds = NormalizedSubset(target_ds, all_target_idx, tgt_stats, augment=False)
        eval_loader = DataLoader(
            eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        )
        metrics, group_rows, field_rows, sample_vis = evaluate(model, eval_loader, criterion, device)

    elif method == "uda_coral":
        source_ds = YieldSatDataset(
            root_dir=cfg["paths"]["data_dir"],
            cache_dir=cfg["paths"]["cache_dir"],
            target_size=tuple(cfg["data"]["target_size"]),
            num_windows=int(cfg["data"]["num_windows"]),
            countries=da_cfg.get("source_countries"),
            crops=da_cfg.get("source_crops"),
            mask_non_positive_yield=bool(cfg["data"]["mask_non_positive_yield"]),
        )
        source_ds.prebuild_cache(num_workers=8)
        src_loader = DataLoader(
            NormalizedSubset(source_ds, np.arange(len(source_ds)), src_stats, augment=True),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        tgt_train_loader = DataLoader(
            NormalizedSubset(target_ds, all_target_idx, tgt_stats, augment=True),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        eval_loader = DataLoader(
            NormalizedSubset(target_ds, all_target_idx, tgt_stats, augment=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        epochs = int(da_cfg.get("epochs", 15))
        coral_weight = float(da_cfg.get("coral_weight", 0.5))
        da_criterion = DeepCORALLoss()
        optimizer = AdamW(
            unwrap_model(model).get_optimizer_param_groups(
                lr=float(da_cfg.get("lr", 5e-5)),
                weight_decay=float(cfg["training"]["weight_decay"]),
                gate_lr_mult=float(cfg["training"].get("gate_lr_mult", 20.0)),
            )
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            tr_loss = train_one_epoch(
                model=model,
                loader=src_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                target_loader=tgt_train_loader,
                da_criterion=da_criterion,
                da_weight=coral_weight,
            )
            scheduler.step()
            metrics, group_rows, field_rows, sample_vis = evaluate(model, eval_loader, criterion, device)
            ep_sec = time.perf_counter() - t_ep
            print(
                f"[UDA-CORAL Epoch {epoch:02d}/{epochs:02d}] ({ep_sec:.1f}s) Loss={tr_loss:.4f} | "
                f"Target Pixel R2={metrics['pixel_R2']:.4f} RMSE={metrics['pixel_RMSE']:.4f} | "
                f"Field R2={metrics['field_R2']:.4f} RMSE={metrics['field_RMSE']:.4f}",
                flush=True,
            )
        base_model = unwrap_model(model)
        torch.save(
            {
                "method": method,
                "epoch": epochs,
                "trainable_state_dict": base_model.get_trainable_state_dict(),
                "gates": base_model.get_gate_values(),
                "metrics": metrics,
                "norm_stats": tgt_stats.to_dict(),
                "config": cfg,
            },
            output_dir / "adapted_model.pth",
        )

    elif method == "few_shot":
        ratio = float(da_cfg.get("few_shot_ratio", 0.10))
        rng = np.random.RandomState(seed)
        perm = rng.permutation(all_target_idx)
        n_adapt = max(2, int(round(len(perm) * ratio)))
        adapt_idx = perm[:n_adapt]
        test_idx = perm[n_adapt:]
        print(f"[Few-Shot DA] Adapt fields={len(adapt_idx)} ({ratio*100:.1f}%) | Held-out test={len(test_idx)}")

        adapt_stats = fit_normalization_stats(target_ds, adapt_idx) if use_target_norm else src_stats
        adapt_bs = min(batch_size, len(adapt_idx))
        adapt_loader = DataLoader(
            NormalizedSubset(target_ds, adapt_idx, adapt_stats, augment=True),
            batch_size=adapt_bs,
            shuffle=True,
            drop_last=(len(adapt_idx) > adapt_bs),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        eval_loader = DataLoader(
            NormalizedSubset(target_ds, test_idx, adapt_stats, augment=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        epochs = int(da_cfg.get("epochs", 20))
        optimizer = AdamW(
            unwrap_model(model).get_optimizer_param_groups(
                lr=float(da_cfg.get("lr", 5e-5)),
                weight_decay=float(cfg["training"]["weight_decay"]),
                gate_lr_mult=float(cfg["training"].get("gate_lr_mult", 20.0)),
            )
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        best_val = float("inf")
        metrics, group_rows, field_rows, sample_vis = {}, [], [], None

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            tr_loss = train_one_epoch(
                model=model,
                loader=adapt_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
            )
            scheduler.step()
            ep_metrics, ep_groups, ep_fields, ep_vis = evaluate(model, eval_loader, criterion, device)
            ep_sec = time.perf_counter() - t_ep
            print(
                f"[Few-Shot Epoch {epoch:02d}/{epochs:02d}] ({ep_sec:.1f}s) Loss={tr_loss:.4f} | "
                f"Test Pixel R2={ep_metrics['pixel_R2']:.4f} RMSE={ep_metrics['pixel_RMSE']:.4f} | "
                f"Field R2={ep_metrics['field_R2']:.4f} RMSE={ep_metrics['field_RMSE']:.4f}",
                flush=True,
            )
            is_better = math.isfinite(ep_metrics["val_loss"]) and (ep_metrics["val_loss"] < best_val)
            if is_better or not group_rows:
                if math.isfinite(ep_metrics["val_loss"]):
                    best_val = ep_metrics["val_loss"]
                metrics, group_rows, field_rows, sample_vis = ep_metrics, ep_groups, ep_fields, ep_vis
                base_model = unwrap_model(model)
                torch.save(
                    {
                        "method": method,
                        "epoch": epoch,
                        "trainable_state_dict": base_model.get_trainable_state_dict(),
                        "gates": base_model.get_gate_values(),
                        "metrics": metrics,
                        "norm_stats": adapt_stats.to_dict(),
                        "config": cfg,
                    },
                    output_dir / "adapted_model.pth",
                )

    pd.DataFrame(group_rows).to_csv(output_dir / "da_metrics.csv", index=False)
    pd.DataFrame(field_rows).to_csv(output_dir / "field_predictions.csv", index=False)
    if sample_vis is not None:
        save_prediction_figure(sample_vis, output_dir / "da_example.png")

    with open(output_dir / "da_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": method,
                "metrics": metrics,
                "gates": unwrap_model(model).get_gate_values(),
            },
            f,
            indent=2,
        )

    print(f"\n[DA Done] Results saved to {output_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
