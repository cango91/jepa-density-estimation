# Beyond Dimensional Collapse: Full-Rank Jacobian Sign Inversion in Gaussianized JEPAs

Code, deterministic TSV ledgers, figure scripts, and LaTeX sources for **Beyond Dimensional Collapse: Full-Rank Jacobian Sign Inversion in Gaussianized JEPAs**.

## Overview

Joint-Embedding Predictive Architectures (JEPAs) regularized toward $\mathcal{N}(0, I_d)$ relate input log-density $\log p(x)$ to the log-volume of the encoder Jacobian, $\mathrm{JEPA\text{-}SCORE}(x) = \sum_{k} \log \sigma_k(J_f(x))$. When predictive invariance across overlapping stochastic views competes with characteristic-function Gaussianization (SIGReg in LeJEPA), density alignment undergoes a full-rank sign-inversion phase transition:

1. **Exact $1/p(x)$ slope ceiling and bijective KL contrast.** In 1D, Euler–Lagrange stationarity and weighted Poincaré inequalities prove an inverse-density $1/p(x)$ slope ceiling governed by $\rho_{\mathrm{inv}} = \frac{1-\lambda}{\lambda}(\sigma_{\mathrm{aug}}/\sigma_{\mathrm{mode}})^2$, forcing inter-mode valley cliffs whenever modes remain separated across a wide Poincaré window before amplitude collapse ($\mathrm{tr}\,\mathrm{Cov}(z) \to 0$). On identical 6-layer bijective `RealNVP4D` flows, SIGReg drops to `-0.312` at $\rho_{\mathrm{inv}}=2.30$ ($1.25$ Spearman units below KL) whereas KL divergence stays positive across $\rho_{\mathrm{inv}} \in [1.5\times 10^{-3}, 999]$.
2. **Spectral ordering under small geometric jitter.** Under a directional-decoupling hypothesis, local view covariance $\Sigma_{\mathrm{aug}}(x)$ accounts for non-monotonic singular-value inversion. On FashionMNIST ConvNets (backbone linear probe `88.9%`, $\mathrm{RankMe} = 31.53/32$ at $\lambda = 0.50$), $\log\sigma_1(J_f)$ reaches `0.926` OOD AUROC on MNIST and `0.873` on histogram-identical `FMNIST-PatchShuf` where full 32D JEPA-SCORE gets `0.128` and `0.083`, outperforming same-layer Mahalanobis (`0.185`, `0.288`) and Deep $k$-NN (`0.626`, `0.692`) on the 32D SIGReg head.
3. **Causal breakdown on natural images and foundation JEPAs.** A 200-epoch $2 \times 2$ CIFAR-10 ResNet ablation (with evaluation BatchNorm folded into weights) shows that replacing small affine jitter with `RandomResizedCrop` (`0.715 -> 0.240` on SVHN) or adding `ColorJitter` (`0.196`; `0.069` with both) inverts both full and Top-1 Jacobian scores while lifting pre-head SSL Mahalanobis to `0.964`, and a cleanly Gaussianized 100-epoch $32 \times 32$ CIFAR-10 `ViT-Tiny/4` ($\lambda_{\mathrm{eff}}=0.982, M=33, \mathrm{RankMe}=31.83/32, \mathrm{CovErr}=0.312$) still inverts on SVHN (`0.216`) and token-aligned `PatchShuf` (`0.423`). At native $224 \times 224$ on 10-class `Imagenette` ID, exact 64D JEPA-SCORE on Open-Knowledge-AI `lite_ssl` 300-epoch ImageNet-1K LeJEPA ViT-S/16 and ViT-B/16 heads inverts on `Imagenette-PatchShuf` (`0.261`, `0.227`; `0.255`, `0.225` on token-aligned $7\times 7$ grids), and exact 384-probe SVD on $n=100$ CLS subsets confirms full-spectrum inversion on `PatchShuf` (`0.157–0.345`) and SVHN (`0.000–0.018`) alongside `+203` to `+368` nats of upward Jensen bias in `VJP-16`, whereas fitted CLS/patch Mahalanobis reaches `0.676–0.882` on `PatchShuf` and `0.994–1.000` on SVHN (Deep $k$-NN: `0.603–0.670` and `0.869–0.999`; zero-shot `0-Rad`: `0.958–0.996` on LeJEPA CLS and Meta I-JEPA ViT-H/14).
4. **Implementation and architectural confounders.** Controlled audits isolate 10-seed Epps–Pulley Nyquist aliasing on coarse `linspace(-5, 5, 17)` grids ($t_{\max}=5, M=9$), depth-matched $1/\mathrm{std}(h)$ contrast scaling in GroupNorm and Pre-LN blocks, and observation-noise OOD inflation (plus $\sigma_{\mathrm{obs}}=0.05$ attention dither) on frozen ViTs.

## Summary of Main Results

| Setting | Model | Main Observation | Ledger |
|---|---|---|---|
| **1D Variational Profiles** | 1D ResMLP & Monotone RBF Flow | At $\rho_{\mathrm{inv}}=4.0$, SIGReg forms a `+0.91` valley cliff vs. `-4.51` inside modes; KL keeps mode peaks (`+0.33`) above the valley (`-1.19`) | `results/variational_1d.tsv` |
| **4D Phase Diagram & Bijective KL** | `RealNVP4D` & ResMLP ($D=4, d=4$, 3 seeds) | Sign inversion between $\rho_{\mathrm{inv}} \approx 0.43$ and `0.94`; `RealNVP4D + SIGReg` drops to `-0.312` vs. `+0.939` for `RealNVP4D + KL`; `tr Cov(z) -> 0` at $\rho_{\mathrm{inv}} = 999$ while `RankMe` rebounds to `3.42/4` | `results/phase_diagram.tsv`, `results/kl_and_collapse.tsv` |
| **FashionMNIST & Same-Layer Audit** | `SmoothConvEncoder` ($d=32$, 5 & 3 seeds) | At $\lambda=0.50$, $S_{1:32}$ (`0.128` MN, `0.083` Shuf) and $S_{1:256}(J_h)$ (`0.327`, `0.095`) invert; $\log\sigma_1(J_z)$ reaches `0.926` and `0.873`; exposes $\tau_{\mathrm{audit}}$ failure at $d=32$ | `results/fmnist_unified.tsv`, `results/fmnist_same_layer.tsv` |
| **200-Epoch CIFAR-10 $2\times 2$ & Clean ViT** | `CIFARResNet18` & `CIFARViTTiny` (3 seeds) | `Geom` keeps SVHN Top-1 (`0.715`) positive; `Crop` or `ColorJitter` inverts ResNet (`0.069`) and clean ViT (`0.216` SVHN, `0.423` Shuf at $\mathrm{CovErr}=0.312$) while pre-head Maha hits `0.964` / `0.921` | `results/cifar10_200ep.tsv`, `results/cifar10_vit.tsv`, `results/cifar10_resnet.tsv` |
| **Native $224\times 224$ Foundation JEPAs** | LeJEPA-S/B/16, I-JEPA-H/14, DINO, DINOv2 | Exact 64D JEPA-SCORE on third-party `lite_ssl` LeJEPA-S/B/16 inverts on `Imagenette-PatchShuf` (`0.261`, `0.227`; `0.255`, `0.225` on $7\times 7$ grids) and exact 384D CLS SVD confirms `PatchShuf`/`SVHN` inversion; CLS/patch Maha (`0.676–0.882` Shuf, `0.994–1.000` SVHN) and 0-shot `0-Rad` (`0.958–0.996` SVHN) succeed | `results/foundation_jepa_vits.tsv`, `results/foundation_cls_exact384.tsv`, `results/foundation_grid7.tsv` |
| **Nyquist, Norm & Noise Audits** | 10-seed ResMLP, 3/6-layer Conv, DINOv2 | `10/10` $16\times$-init seeds alias at $t_{\max}=5, M=9$ (median `CovErr = 46.90`); GN/Pre-LN drop clean MNIST AUROC by `28–32` pts; $\sigma_{\mathrm{obs}}=0.30$ inflates SVHN VJP-16 to `0.965` | `results/ablation_nyquist.tsv`, `results/ablation_norm_contrast.tsv`, `results/vit_noise_confound.tsv` |

## Repository Layout

```text
beyond-dimensional-collapse/
├── pyproject.toml
├── src/jepa_score/
│   ├── sigreg.py                    # LeJEPA loss and folded Epps-Pulley SIGReg
│   ├── datasets.py                  # AnisotropicGMM, NoisySpiralManifold, ScaledDataset
│   ├── models.py                    # SmoothResidualEncoder, RealNVP4D, SmoothConvEncoder, ResidualConv6Encoder, CIFARResNet18
│   ├── pretrained_vits.py           # CIFARViTTiny and loaders for ImageNet-1K LeJEPA, I-JEPA, DINO, and DINOv2 ViTs
│   ├── jacobian.py                  # Exact SVD, Gram-matrix image SVD, BackboneFeatureModule, and VJP sketch evaluators
│   └── metrics.py                   # RankMe, CovErr, stratified splits, PatchShuf, SSL Mahalanobis, Deep k-NN, bootstrap SEs
├── scripts/
│   ├── run_synthetic.py             # 1D variational profiles, 4D phase diagram, RealNVP KL vs SIGReg, spiral8, 10-seed Nyquist
│   ├── run_vision.py                # FashionMNIST, 2x2 normalization, CIFAR-10 B-scaling, DINOv2 noise, and unified entrypoint
│   ├── run_extended_vision.py       # Same-layer FashionMNIST, 200-epoch CIFAR-10 2x2 ablation, and 224px foundation JEPAs
│   ├── make_figures.py              # Generates native 5.5-inch vector PDFs (`paper/figures/fig1..fig4.pdf`, >=7.5pt)
│   ├── build_paper.py               # Compiles preprint main.pdf and optional double-blind review.pdf / archives
│   ├── export_openreview_bundle.py  # Exports scrubbed double-blind LaTeX source and supplementary code/TSV archives
│   └── lint.py                      # Enforces comment hygiene, test bar docstrings, and module size caps
├── tests/
│   └── test_jepa_score.py           # Behavioral unit tests for SIGReg, scaling laws, BN fusion, Jacobians, Maha, and k-NN
├── results/                         # Deterministic TSV ledgers backing every figure and table
├── lean/                            # Machine-checked Lean 4 + Mathlib4 formalization of Section 2 / Appendix A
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
uv run python scripts/build_paper.py
```

- `paper/main.pdf` is compiled in non-anonymous preprint mode (`\iclrfinalcopy`) with author names and repository link.
- Passing `--blind` additionally compiles a gitignored double-blind conference copy at `paper/review.pdf` (or `--blind-main` to write the double-blind build directly to `paper/main.pdf`); `--bundle` exports the scrubbed double-blind archives `paper/iclr2027_anonymous_source.zip` and `paper/iclr2027_anonymous_supplementary.zip` (gitignored).

Verify all machine-checked Lean 4 (`v4.37.1` + Mathlib4 `v4.37.1`) proofs in `lean/`:

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd lean && lake exe cache get && lake build
```

Re-run the synthetic and vision experiment suites from scratch:

```bash
uv run python scripts/run_synthetic.py --part all
uv run python scripts/run_vision.py --part all
```

## License

MIT + NOCLAUDE — see [LICENSE](LICENSE).
