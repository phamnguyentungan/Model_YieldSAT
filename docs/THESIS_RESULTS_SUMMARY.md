# YieldSAT Experimental Results Summary (Clay v1.5 + Plug-and-Play Multimodal)

Full verified results from Google Drive (`YieldSAT_Outputs`), benchmarked against `Paper_YieldSAT.pdf` (arXiv:2604.00940v1, Tables 13–18).

## Phase 1: Standard 10-Fold CV (5 Strategic Datasets, 1,511 Fields)

| Dataset | Fields | `Clay-Only` Field R² / RMSE | `Full` Field R² / RMSE | Field Gain | `Clay-Only` Pixel R² / RMSE | `Full` Pixel R² / RMSE | Paper `AFF` Field / Pixel |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ARG-W` | 126 | `0.823 / 0.817` | **`0.856 / 0.737`** | `+3.3% / -9.8%` | `0.709 / 1.227` | **`0.738 / 1.154`** | `0.92/0.60` \| `0.84/0.96` |
| `DEU-W` | 188 | `0.433 / 1.368` | **`0.620 / 1.111`** | `+18.7% / -18.8%` | `0.239 / 2.517` | **`0.339 / 2.349`** | `0.74/0.96` \| `0.44/2.20` |
| `ARG-C` | 185 | `0.697 / 1.501` | **`0.756 / 1.347`** | `+5.9% / -10.3%` | `0.521 / 2.541` | **`0.562 / 2.419`** | `0.84/1.12` \| `0.70/2.03` |
| `ARG-S` | 440 | `0.753 / 0.578` | **`0.784 / 0.544`** | `+3.0% / -5.9%` | `0.613 / 0.931` | **`0.629 / 0.911`** | `0.84/0.49` \| `0.73/0.79` |
| `URY-S` | 572 | `0.704 / 0.565` | **`0.749 / 0.520`** | `+4.4% / -7.9%` | `0.384 / 1.234` | **`0.400 / 1.219`** | `0.81/0.46` \| `0.43/1.19` |
| **Mean** | **1,511** | `0.682 / 0.966` | **`0.753 / 0.852`** | **`+7.1% / -11.8%`** | `0.493 / 1.690` | **`0.534 / 1.610`** | — |

- **20/20 metric wins** for `Full` over `Clay-Only`.
- Beats Paper `Transformer (S2+ADM)` on **5/5 datasets**, beats `MMGF` on `URY-S` Field RMSE (`0.520` vs `0.53`), and ranks **#2/11 on `URY-S` Pixel RMSE (`1.219`)**.

## Phase 2A: Distribution Shift (`LOYO`, `LOFO`, `LORO` vs. Paper Tables 15–18)

| Split | Ours `Clay-Only` (F-R² / F-RMSE \| P-R² / P-RMSE) | Ours `Full` (F-R² / F-RMSE \| P-R² / P-RMSE) | Paper `AFF` | Paper `MMGF` | Paper `3D-ConvLSTM (S2+ADM)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DEU-W` LOYO (7y) | `0.052 / 1.570 \| 0.089 / 2.631` | **`0.068 / 1.540 \| 0.153 / 2.534` (#1 P-RMSE)** | `0.19 / 1.71 \| 0.16 / 2.70` | `-0.03 / 1.92 \| 0.06 / 2.86` | `0.46 / 1.39 \| 0.22 / 2.60` |
| `DEU-W` LOFO (6 farms) | `-0.727 / 1.571 \| -0.128 / 2.429` | **`-0.173 / 1.491 \| 0.062 / 2.259` (#1 F & P RMSE)** | `-1.85 / 3.21 \| -0.58 / 3.70` | `-0.95 / 2.65 \| -0.34 / 3.41` | `0.14 / 1.76 \| 0.07 / 2.84` |
| `ARG-C` LOYO (8y) | `0.345 / 1.802 \| 0.254 / 2.767` | **`0.395 / 1.711 \| 0.332 / 2.654` (#1 F & P RMSE)** | `0.33 / 2.30 \| 0.35 / 2.99` | `0.31 / 2.33 \| 0.30 / 3.10` | `-0.01 / 2.82 \| -0.02 / 3.75` |
| `ARG-C` LORO* (4 prov.) | `0.085 / 1.924 \| 0.288 / 2.797` | **`0.017 (OOF 0.505) / 1.795 \| 0.305 / 2.726`** | `0.53 / 1.92 \| 0.49 / 2.64` | `0.59 / 1.80 \| 0.50 / 2.63` | `0.68 / 1.59 \| 0.54 / 2.52` |

*\*Note: `ARG-C` LORO uses stricter normalized province-level splits (holding out Salta >1,200 km from Pampas), whereas `DEU-W` LOYO, `DEU-W` LOFO (6 farms), and `ARG-C` LOYO match the paper's exact split definitions.*

## Phase 2B: Cross-Country Domain Adaptation (Novel Contribution — Paper Future Work)

| Transfer Pair | Method | Target Labels | Field R² | Field RMSE | Pixel R² | Pixel RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ARG-S -> URY-S` | Zero-Shot | 0% (0) | `+0.364` | `0.853` | `+0.191` | `1.419` |
| `ARG-S -> URY-S` | UDA (Deep CORAL) | 0% (0) | `+0.140` | `0.992` | `+0.053` | `1.535` |
| `ARG-S -> URY-S` | Few-Shot 5% | 5% (29) | **`+0.579`** | `0.691` | `+0.306` | `1.313` |
| `ARG-S -> URY-S` | Few-Shot 10% | 10% (57) | `+0.542` | `0.711` | `+0.296` | `1.311` |
| `ARG-S -> URY-S` | Few-Shot 20% | 20% (114) | **`+0.577`** | **`0.682`** | **`+0.326`** | **`1.280`** |
| `ARG-W -> DEU-W` | Zero-Shot | 0% (0) | `-3.950` | `4.225` | `-1.595` | `4.748` |
| `ARG-W -> DEU-W` | UDA (Deep CORAL) | 0% (0) | `-4.164` | `4.315` | `-1.670` | `4.816` |
| `ARG-W -> DEU-W` | Few-Shot 5% | 5% (9) | `-0.772` | `2.468` | `-0.328` | `3.368` |
| `ARG-W -> DEU-W` | Few-Shot 10% | 10% (19) | `-0.099` | `1.955` | **`-0.028`** | **`2.975`** |
| `ARG-W -> DEU-W` | Few-Shot 20% | 20% (38) | **`-0.058`** | **`1.898`** | `-0.040` | `2.976` |

## Generating Publication Figures (CPU-Only, 0 CU on Colab)

```bash
python scripts/generate_thesis_figures.py --outputs-dir /content/drive/MyDrive/YieldSAT_Outputs
```
