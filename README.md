# Sign Inversion, Spectral Collapse, and Confounders in Jacobian Density Estimation for JEPAs

Code, experiment ledgers, figure scripts, and LaTeX sources for **Sign Inversion, Spectral Collapse, and Confounders in Jacobian Density Estimation for JEPAs**.

## Overview

Joint-Embedding Predictive Architectures (JEPAs) regularized toward $\mathcal{N}(0, I_d)$ relate input log-density $\log p(x)$ to the log-volume of the encoder Jacobian, $\mathrm{JEPA\text{-}SCORE}(x) = \sum_{k} \log \sigma_k(J_f(x))$. When predictive invariance across stochastic views competes with bounded characteristic-function Gaussianization (SIGReg in LeJEPA), density alignment undergoes a sharp phase transition:

1. **Full-rank sign inversion and the Poincaré window.** In 1D, Euler–Lagrange stationarity and weighted Poincaré inequalities give a $1/p(x)$ slope ceiling governed by the dimensionless ratio $\rho_{\mathrm{inv}} = \frac{1-\lambda}{\lambda}(\sigma_{\mathrm{aug}}/\sigma_{\mathrm{mode}})^2$. Because Epps–Pulley sample gradients are uniformly bounded, intra-mode slopes contract while steep transition cliffs concentrate in low-density valleys—flipping $\mathrm{JEPA\text{-}SCORE}$ relative to $\log p(x)$ while `RankMe` and linear-probe accuracy remain high. At extreme invariance ($\rho_{\mathrm{inv}} = 999$), embeddings hit amplitude collapse ($\mathrm{tr}\,\mathrm{Cov}(z) \to 0$) even as $0$-homogeneous `RankMe` rebounds on numerical noise. Kullback–Leibler normalizing flows enforce a $-\log|\det J_f|$ barrier with ceiling $1/\sqrt{\eta}$, flattening without inverting across $\rho_{\mathrm{inv}} \in [10^{-3}, 999]$.
2. **Non-monotonic spectral inversion and its natural-image boundary.** Expanding $\mathcal{L}_{\mathrm{pred}}$ under local view covariance $\Sigma_{\mathrm{aug}}(x)$ predicts that intermediate singular directions aligned with view perturbations invert first while leading semantic directions resist inversion under small geometric jitters. On FashionMNIST ConvNets ($\mathrm{LP}_{32} = 74.6\%$, $\mathrm{LP}_{2048} = 89.0\%$, $\mathrm{RankMe} = 31.5/32$ at $\lambda = 0.50$), `Top-1` ($\log\sigma_1$) lifts OOD AUROC from `0.100 -> 0.943` on MNIST and `0.080 -> 0.871` on histogram-matched patch-shuffled garments (`FMNIST-PatchShuf`). On natural RGB CIFAR-10 ResNets trained with crop and color-jitter views, however, $\sigma_1(J_f)$ tracks contrast rather than semantic density; feature-space Mahalanobis reaches `0.935` on SVHN without Jacobian evaluation.
3. **Three evaluation confounders.** Controlled ablations isolate:
   - **Epps–Pulley quadrature aliasing:** coarse `linspace(-5, 5, 17)` grids ($t_{\max}=5, M=9$ half-grid knots) fold pre-SIGReg logits exceeding $\pi/\Delta t = 5.03$ into spurious alias minima near $2\pi/\Delta t = 10.05$; $M \ge 33$ resolves both $t_{\max} \in \{3, 5\}$.
   - **Per-sample normalization scaling:** GroupNorm and Pre-LN blocks scale $J_f(x)$ by $1/\mathrm{std}(h)$, dropping FashionMNIST OOD AUROC by ~29 points at matched depth (`Plain-3` vs. `GN-3` and `PlainRes-6` vs. `PreLN-6`) and locking $2\times$ vs. $0.5\times$ contrast shifts onto $-34.6$ nats.
   - **Additive-noise ViT inflation:** on frozen Meta DINOv2 (`ViT-S/14`, `ViT-B/14`), adding $\sigma_{\mathrm{obs}} = 0.30$ Gaussian noise floors low-contrast SVHN patch variance inside LayerNorm, inflating SVHN VJP-16 AUROC from `0.497 -> 0.963` (`ViT-S/14`) while flipping the radial audit $\tau_{\mathrm{audit}}$ negative.

## Summary of Main Results

| Setting | Model | Main Observation | Ledger |
|---|---|---|---|
| **4D Phase Diagram & Scale** | 3-block ResMLP ($D=4, d=4$, 3 seeds) | Sign inversion at $\rho_{\mathrm{inv}} \approx 0.55$ with `RankMe >= 3.97/4`; input-scaled init $W_1/s$ cuts $1\times$-vs.-$2\times$ $|\Delta\rho|$ from `0.1770` to `0.0113` | `results/phase_diagram.tsv` |
| **KL Flow vs. SIGReg** | 6-layer RealNVP vs. ResMLP (3 seeds) | RealNVP KL stays positive (`+0.913` to `+0.485`) across $\rho_{\mathrm{inv}} \in [10^{-3}, 999]$; SIGReg inverts (`-0.867`) and collapses in amplitude (`tr Cov(z) = 0`) at $\rho_{\mathrm{inv}} = 999$ | `results/kl_and_collapse.tsv` |
| **FashionMNIST Spectral Sweep** | `SmoothConvEncoder` ($d=32$, 5 seeds) | At $\lambda=0.50$, full $S_{1:32}$ inverts (`0.100` MNIST, `0.080` `PatchShuf`); $\log\sigma_1$ recovers `0.943` and `0.871`; documents $m_{\mathrm{ID}}^*$ degradation on $\lambda \in [0.70, 0.94]$ | `results/fmnist_unified.tsv`, `results/fmnist_per_sv.tsv` |
| **CIFAR-10 Natural-Image Boundary** | `SmoothCIFARResNet` ($d=32$, 3 seeds) | `Top-1` fails on clean SVHN (`0.381–0.572`) and `PatchShuf` (`0.385–0.579`); pre-head Mahalanobis reaches `0.935` (`SVHN`, $\lambda=0.30$); verifies $c_B=13.75$ clip scaling | `results/cifar10_resnet.tsv` |
| **Nyquist & Normalization Audits** | ResMLP / 3- & 6-layer ConvNets (3 seeds) | $t_{\max}=5, M=9$ aliases wide initializations near $2\pi/\Delta t = 10.05$; GroupNorm and Pre-LN drop clean MNIST AUROC by ~29 points at matched depth | `results/ablation_nyquist.tsv`, `results/ablation_norm_contrast.tsv` |
| **Frozen DINOv2 Noise Audit** | `dinov2_vits14` & `dinov2_vitb14` ($n=500$) | Clean VJP-16 contrast shift matches $-d\ln 4$ within `1.4%` (`ViT-S/14`) and `2.9%` (`ViT-B/14`); $\sigma_{\mathrm{obs}}=0.30$ inflates SVHN VJP-16 by `+46.6` and `+24.9` points | `results/vit_noise_confound.tsv` |

## Repository Layout

```text
jepa-density-estimation/
├── pyproject.toml
├── src/jepa_score/
│   ├── sigreg.py                    # LeJEPA loss and folded Epps-Pulley SIGReg
│   ├── datasets.py                  # AnisotropicGMM, NoisySpiralManifold, ScaledDataset
│   ├── models.py                    # SmoothResidualEncoder, RealNVP4D, SmoothConvEncoder, ResidualConv6Encoder, SmoothCIFARResNet
│   ├── jacobian.py                  # Exact SVD, Gram-matrix image SVD, and orthonormal VJP sketch evaluators
│   └── metrics.py                   # RankMe, CovErr, stratified splits, PatchShuf, Mahalanobis, bootstrap SEs
├── scripts/
│   ├── run_synthetic.py             # Reproduces synthetic phase diagram, KL vs SIGReg, spiral8, and Nyquist ledgers
│   ├── run_vision.py                # Reproduces FashionMNIST, 2x2 normalization, CIFAR-10 ResNet, and DINOv2 ledgers
│   ├── make_figures.py              # Generates paper/figures/fig1..fig4.pdf from results/*.tsv
│   ├── build_paper.py               # Compiles double-blind main.pdf, optional preprint.pdf, and OpenReview zip
│   ├── export_openreview_bundle.py  # Exports anonymized LaTeX bundle verified free of author/repo identifiers
│   └── lint.py                      # Enforces comment hygiene, test bar docstrings, and module size caps
├── tests/
│   └── test_jepa_score.py           # Behavioural unit tests for SIGReg, scaling laws, Jacobians, and controls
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

- `paper/main.pdf` is compiled in double-blind review mode (`% \iclrfinalcopy`).
- `paper/preprint.pdf` (gitignored) compiles the non-anonymized preprint with author names and repository link.
- `paper/iclr2027_anonymous_source.zip` (gitignored) packages the anonymized OpenReview LaTeX archive.

Re-run the full synthetic and vision experiment suites from scratch:

```bash
uv run python scripts/run_synthetic.py --part all
uv run python scripts/run_vision.py --part all
```

## License

MIT — see [LICENSE](LICENSE).
