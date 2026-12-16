# Model_YieldSAT

Multimodal subfield crop yield prediction framework built on **Clay v1.5** (Earth Observation Foundation Model) with a **Plug-and-Play Zero-Init Gated Fusion** architecture — aligned with the **YieldSAT** benchmark protocol and designed for **Domain Adaptation** (cross-country & future Vietnam Rice + Sentinel-1 / UAV).

## Key Features

- **Two Apples-to-Apples Training Modes:**
  - `clay_only`: Core Sentinel-2 backbone (`Clay v1.5` + 10m `HighResS2SkipEncoder` + `UperNetDecoder`).
  - `full`: Core S2 + **ADM** (DEM & Soil 2D-CNN) + **Weather** (ERA5 + Crop MLP) fused via **Zero-Init Gated Residual** (`out = base + tanh(gate) * proj(extra)`).
- **Plug-and-Play Ready for Vietnam Rice + S1 / UAV:**
  - Core + Decoder shapes are invariant across all modes.
  - Native **Sentinel-1 RTC** (`ClayS1BranchEncoder`, sharing the frozen Clay backbone) and **UAV** (`UAVHighResEncoder`) branches are pre-built and toggleable via `use_s1` / `use_uav`.
  - Checkpoints save **trainable weights only (~25–30 MB)** instead of the 5.16 GB frozen Clay backbone, and load cleanly with `strict=False` when adding new modalities.
- **Aligned with YieldSAT Paper Benchmarks:**
  - Supports all **4 countries** (`Argentina`, `Brazil`, `Germany`, `Uruguay`) and per-crop subsetting (`soybean`, `corn`, `wheat`, `rapeseed`).
  - Supports all **3 official CV protocols**: `kfold` (10-fold CV), `loro` (Leave-One-Region-Out by `farm_id`), and `loyo` (Leave-One-Year-Out by `year`).
  - Reports **both Pixel-Level and Field-Level R² & RMSE (t/ha)**, plus exports `cv_results.csv`, `cv_summary.json`, `training_history.csv`, `field_predictions.csv`, and `validation_example.png`.
  - Feeds real cyclical `time` (per phenology window) and `latlon` (WGS84 centroid) into Clay v1.5, plus synchronized D4 spatial augmentation (flips & 90° rotations) and fold-safe normalization.
- **Built-in Domain Adaptation (`scripts/domain_adapt.py`):**
  - `zero_shot`, `uda_coral` (Unsupervised Deep CORAL), and `few_shot` (fine-tuning with small target label ratio).

---

## Project Structure

```text
Model_YieldSAT/
├── configs/
│   ├── default.yaml             # Full Multimodal (S2 + 10m Skip + ADM + Weather)
│   ├── clay_only.yaml           # Clay-only (S2 + 10m Skip) ablation
│   └── domain_adaptation.yaml   # Cross-country & future Vietnam Rice + S1/UAV DA
├── scripts/
│   ├── train.py                 # Multi-country / per-crop / kfold-loro-loyo CLI
│   └── domain_adapt.py          # Zero-shot / UDA-CORAL / Few-shot DA CLI
├── src/yieldsat/
│   ├── data/                    # YieldSatDataset, Clay time/latlon, D4 aug, fold-safe norm
│   ├── models/                  # ClayS2/S1, HighResS2Skip, ADM/Weather/UAV, ZeroInitGate, UperNet
│   ├── losses/                  # MaskedMSELoss, DeepCORALLoss
│   ├── engine/                  # Field+Pixel evaluation, UDA training, shared-scale plots
│   └── utils/                   # Config & seeding helpers
├── pyproject.toml
└── requirements.txt
```

---

## Recommended 5 Benchmark Subsets

| Subset | Country | Crop | Fields | Role |
| :--- | :--- | :--- | :---: | :--- |
| `ARG-S` | Argentina | Soybean | 440 | Main benchmark (10-fold, LORO, LOYO) + Near-domain DA source |
| `ARG-C` | Argentina | Corn | 185 | Completes full Argentina 3-crop benchmark |
| `ARG-W` | Argentina | Wheat | 126 | Cereal crop closest to Rice + Cross-continent DA source |
| `URY-S` | Uruguay | Soybean | 572 | Near-domain DA target (`ARG-S -> URY-S`) |
| `DEU-W` | Germany | Wheat | 188 | Cross-continent DA target (`ARG-W -> DEU-W`) |

---

## Quickstart (Kaggle)

```bash
git clone https://github.com/<your-username>/Model_YieldSAT.git
cd Model_YieldSAT
pip install -r requirements.txt
```

### 1. Full Multimodal vs. Clay-Only (10-fold CV)
```bash
# Full Multimodal on ARG-W (10-fold CV)
python scripts/train.py \
  --config configs/default.yaml \
  --data-dir /kaggle/input/yieldsat-raw/Raw \
  --ckpt-path /kaggle/input/clay-v1-5/clay-v1.5.ckpt \
  --output-dir /kaggle/working/outputs/full_arg_w \
  --country Argentina --crop wheat --mode full --all-folds

# Clay-only (S2-only) on ARG-W (10-fold CV)
python scripts/train.py \
  --config configs/clay_only.yaml \
  --data-dir /kaggle/input/yieldsat-raw/Raw \
  --ckpt-path /kaggle/input/clay-v1-5/clay-v1.5.ckpt \
  --output-dir /kaggle/working/outputs/clay_only_arg_w \
  --country Argentina --crop wheat --mode clay_only --all-folds
```

### 2. LORO & LOYO Generalization (on `ARG-S`)
```bash
python scripts/train.py --config configs/default.yaml --country Argentina --crop soybean --split loro --all-folds
python scripts/train.py --config configs/default.yaml --country Argentina --crop soybean --split loyo --all-folds
```

### 3. Domain Adaptation (`ARG-W -> DEU-W`)
```bash
# Zero-shot transfer
python scripts/domain_adapt.py \
  --config configs/domain_adaptation.yaml \
  --source-ckpt /kaggle/working/outputs/full_arg_w/fold_01/best_model.pth \
  --method zero_shot --target-norm

# Unsupervised Domain Adaptation (Deep CORAL)
python scripts/domain_adapt.py \
  --config configs/domain_adaptation.yaml \
  --source-ckpt /kaggle/working/outputs/full_arg_w/fold_01/best_model.pth \
  --method uda_coral --coral-weight 0.5

# Few-shot Fine-tuning (10% labeled target fields)
python scripts/domain_adapt.py \
  --config configs/domain_adaptation.yaml \
  --source-ckpt /kaggle/working/outputs/full_arg_w/fold_01/best_model.pth \
  --method few_shot --target-ratio 0.10
```
