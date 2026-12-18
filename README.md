# Full-Rank Sign Inversion and Spectral Ordering in Jacobian Density Estimation for JEPAs

Code, deterministic TSV ledgers, figure scripts, and LaTeX sources for **Full-Rank Sign Inversion and Spectral Ordering in Jacobian Density Estimation for JEPAs**.

## Overview

Joint-Embedding Predictive Architectures (JEPAs) regularized toward $\mathcal{N}(0, I_d)$ relate input log-density $\log p(x)$ to the log-volume of the encoder Jacobian, $\mathrm{JEPA\text{-}SCORE}(x) = \sum_{k} \log \sigma_k(J_f(x))$. When predictive invariance across overlapping stochastic views competes with characteristic-function Gaussianization (SIGReg in LeJEPA), density alignment undergoes a full-rank sign-inversion phase transition:

1. **Exact $1/p(x)$ slope ceiling and bijective KL contrast.** In 1D, Euler–Lagrange stationarity and weighted Poincaré inequalities prove an inverse-density $1/p(x)$ slope ceiling governed by $\rho_{\mathrm{inv}} = \frac{1-\lambda}{\lambda}(\sigma_{\mathrm{aug}}/\sigma_{\mathrm{mode}})^2$, forcing inter-mode valley cliffs whenever modes remain separated across a wide Poincaré window before amplitude collapse ($\mathrm{tr}\,\mathrm{Cov}(z) \to 0$). On identical 6-layer bijective `RealNVP4D` flows, SIGReg drops $1.25$ Spearman units into inversion (`-0.312` at $\rho_{\mathrm{inv}}=2.30$) whereas KL divergence stays positive across $\rho_{\mathrm{inv}} \in [10^{-3}, 999]$.
2. **Spectral ordering under small geometric jitter.** Local view covariance $\Sigma_{\mathrm{aug}}(x)$ predicts non-monotonic singular-value inversion. On FashionMNIST ConvNets ($\mathrm{LP}_{2048} = 89.0\%$, $\mathrm{RankMe} = 31.5/32$ at $\lambda = 0.50$), $\log\sigma_1(J_f)$ lifts OOD AUROC from `0.100 -> 0.943` on MNIST and `0.080 -> 0.871` on histogram-identical `FMNIST-PatchShuf`, outperforming same-layer Mahalanobis (`0.248`, `0.296`) and Deep $k$-NN (`0.635`, `0.714`) on the 32D SIGReg head.
3. **Causal breakdown on natural images and foundation JEPAs.** A 200-epoch $2 \times 2$ CIFAR-10 ResNet ablation (with eval BatchNorm folded into weights) shows that adding either `RandomResizedCrop` or `ColorJitter` alone inverts both full and Top-1 Jacobian scores (`0.716 -> 0.065` on SVHN) while lifting pre-head SSL Mahalanobis to `0.956`. At native $224 \times 224$ on ImageNet-1K (`Imagenette` ID), exact 64D JEPA-SCORE on 300-epoch LeJEPA ViT-S/16 and ViT-B/16 inverts on `Imagenette-PatchShuf` (`0.261`, `0.227`), whereas same-layer pre-head Mahalanobis and Deep $k$-NN reach `0.676–0.882` on `PatchShuf` and `0.869–1.000` on SVHN (with zero-shot $-\frac{1}{2}\|z\|_2^2$ reaching `0.958–0.996` on LeJEPA CLS and Meta I-JEPA ViT-H/14).
4. **Implementation and architectural confounders.** Controlled audits isolate 10-seed Epps–Pulley Nyquist aliasing on coarse `linspace(-5, 5, 17)` grids ($t_{\max}=5, M=9$), depth-matched $1/\mathrm{std}(h)$ contrast scaling in GroupNorm and Pre-LN blocks, and observation-noise OOD inflation (plus $\sigma_{\mathrm{obs}}=0.05$ attention dither) on frozen ViTs.

## Summary of Main Results

| Setting | Model | Main Observation | Ledger |
|---|---|---|---|
| **1D Variational Profiles** | 1D ResMLP & Monotone RBF Flow | At $\rho_{\mathrm{inv}}=4.0$, SIGReg forms a `+0.91` valley cliff vs. `-4.51` inside modes; KL keeps mode peaks (`+0.33`) above the valley (`-1.19`) | `results/variational_1d.tsv` |
| **4D Phase Diagram & Bijective KL** | `RealNVP4D` & ResMLP ($D=4, d=4$, 3 seeds) | Sign inversion at $\rho_{\mathrm{inv}} \approx 0.55$; `RealNVP4D + SIGReg` drops to `-0.312` vs. `+0.939` for `RealNVP4D + KL`; `tr Cov(z) -> 0` at $\rho_{\mathrm{inv}} = 999$ while `RankMe` rebounds to `3.41/4` | `results/phase_diagram.tsv`, `results/kl_and_collapse.tsv` |
| **FashionMNIST & Same-Layer Audit** | `SmoothConvEncoder` ($d=32$, 5 & 3 seeds) | At $\lambda=0.50$, $S_{1:32}$ (`0.100` MN, `0.080` Shuf) and $S_{1:256}(J_h)$ (`0.295`, `0.091`) invert; $\log\sigma_1(J_z)$ reaches `0.943` and `0.871`; exposes $\tau_{\mathrm{audit}}$ failure at $d=32$ | `results/fmnist_unified.tsv`, `results/fmnist_same_layer.tsv` |
| **200-Epoch CIFAR-10 $2\times 2$ Views** | `CIFARResNet18` (200 ep, fused BN, 3 seeds) | `Geom` keeps SVHN Top-1 (`0.716`) and $h_{256}$ VJP-16 (`0.946`) positive; `Crop` or `ColorJitter` inverts them (`0.065`, `0.035` combined) while $h_{256}$ Maha hits `0.956` (`79.9%` LP) | `results/cifar10_200ep.tsv`, `results/cifar10_resnet.tsv` |
| **Native $224\times 224$ Foundation JEPAs** | LeJEPA-S/B/16, I-JEPA-H/14, DINO, DINOv2 | Exact 64D JEPA-SCORE on ImageNet-1K LeJEPA-S/B/16 inverts on `Imagenette-PatchShuf` (`0.261`, `0.227`); same-layer CLS/patch Maha (`0.676–0.882` Shuf, `0.994–1.000` SVHN) and 0-shot $-\frac{1}{2}\|z\|_2^2$ (`0.958–0.996` SVHN) succeed | `results/foundation_jepa_vits.tsv` |
| **Nyquist, Norm & Noise Audits** | 10-seed ResMLP, 3/6-layer Conv, DINOv2 | `9/10` $16\times$-init seeds alias at $t_{\max}=5, M=9$ (median `CovErr = 66.22`); GN/Pre-LN drop clean MNIST AUROC by `29` pts; $\sigma_{\mathrm{obs}}=0.30$ inflates SVHN VJP-16 to `0.963` | `results/ablation_nyquist.tsv`, `results/ablation_norm_contrast.tsv`, `results/vit_noise_confound.tsv` |

## Repository Layout

```text
jepa-density-estimation/
├── pyproject.toml
├── src/jepa_score/
│   ├── sigreg.py                    # LeJEPA loss and folded Epps-Pulley SIGReg
│   ├── datasets.py                  # AnisotropicGMM, NoisySpiralManifold, ScaledDataset
│   ├── models.py                    # SmoothResidualEncoder, RealNVP4D, SmoothConvEncoder, ResidualConv6Encoder, CIFARResNet18
│   ├── pretrained_vits.py           # Loaders for ImageNet-1K LeJEPA, I-JEPA, DINO, and DINOv2 ViTs
│   ├── jacobian.py                  # Exact SVD, Gram-matrix image SVD, BackboneFeatureModule, and VJP sketch evaluators
│   └── metrics.py                   # RankMe, CovErr, stratified splits, PatchShuf, SSL Mahalanobis, Deep k-NN, bootstrap SEs
├── scripts/
│   ├── run_synthetic.py             # 1D variational profiles, 4D phase diagram, RealNVP KL vs SIGReg, spiral8, 10-seed Nyquist
│   ├── run_vision.py                # FashionMNIST, 2x2 normalization, CIFAR-10 B-scaling, DINOv2 noise, and unified entrypoint
│   ├── run_extended_vision.py       # Same-layer FashionMNIST, 200-epoch CIFAR-10 2x2 ablation, and 224px foundation JEPAs
│   ├── make_figures.py              # Generates native 5.5-inch vector PDFs (`paper/figures/fig1..fig4.pdf`, >=7.5pt)
│   ├── build_paper.py               # Compiles double-blind main.pdf, optional preprint.pdf, and OpenReview archives
│   ├── export_openreview_bundle.py  # Exports scrubbed double-blind LaTeX source and supplementary code/TSV archives
│   └── lint.py                      # Enforces comment hygiene, test bar docstrings, and module size caps
├── tests/
│   └── test_jepa_score.py           # Behavioural unit tests for SIGReg, scaling laws, BN fusion, Jacobians, Maha, and k-NN
├── results/                         # Deterministic TSV ledgers backing every figure and table
└── paper/                           # LaTeX manuscript, verified BibTeX, style files, and vector PDF figures
```

## Quickstart

Install dependencies with [uv](https://docs.astral.sh/uv/) (Python 3.11–3.13; runs on CPU, Apple Silicon MPS, or CUDA):

```bash
uv sync --python 3.12 --extra dev --extra vision
uv run pytest -q
uv run python scripts/lint.py --strict
```

Regenerate all four vector PDF figures from the precomputed TSV ledgers in `results/` and compile the paper:

```bash
uv run python scripts/make_figures.py
uv run python scripts/build_paper.py --preprint --bundle
```

- `paper/main.pdf` is compiled in double-blind review mode (`% \iclrfinalcopy`) with the standard ICLR running header.
- `paper/preprint.pdf` (gitignored) compiles the non-anonymized preprint with author names and repository link.
- `paper/iclr2027_anonymous_source.zip` and `paper/iclr2027_anonymous_supplementary.zip` (gitignored) package the scrubbed OpenReview LaTeX and code+TSV archives.

Re-run the synthetic and vision experiment suites from scratch:

```bash
uv run python scripts/run_synthetic.py --part all
uv run python scripts/run_vision.py --part all
```

## License

MIT — see [LICENSE](LICENSE).
