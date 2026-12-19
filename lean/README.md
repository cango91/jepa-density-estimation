# Lean 4 Formalization (`JepaScoreProofs`)

Machine-checked Lean 4 (`v4.37.1`) + Mathlib4 (`v4.37.1`) proofs for Section 2 and Appendix A of **Beyond Dimensional Collapse: Full-Rank Jacobian Sign Inversion in Gaussianized JEPAs** (see Appendix D of `paper/main.pdf`).

## Modules

- `JepaScoreProofs/SlopeCeiling.lean`: Proposition 1 (Part 1 Epps–Pulley kernel bound, AM–GM boundary vanishing, dual integral representations Eq. 10, CDF and `1/p(x)` slope ceiling Eq. 4, Gaussianization threshold `c₁(x₀)`; Part 2 inter-mode valley-cliff bound Eqs. 5 & 11; Part 3 Poincaré amplitude non-collapse window Eqs. 12–13).
- `JepaScoreProofs/FiniteBatch.lean`: Exact finite-minibatch (`B ≥ 1`) Epps–Pulley expectation bias identity, finite-`B` kernel bound `< 8(1 - 1/(2B))` and `1/p(x)` slope ceiling, tightened `M_mode^{(B)}` valley-cliff bound, exact finite-`B` Poincaré window (`C_{t_max}^{(B)}`, `C̃_{t_max}^{(B)}`), unconditional `B = 1` global collapse, and 1D `(2π / Δt)ℤ` Nyquist periodicity of `M`-knot trapezoidal SIGReg.
- `JepaScoreProofs/ScalingAndBatch.lean`: Corollary 1 (`ℝ^D` spatial rescaling invariance of joint views, Fréchet derivatives, `s_vol` / `s_CoV` / `s_rad`, Spearman rank order, and empirical OOD AUROC) and Remark 1 (`B×` minibatch scaling equivalence, `c_256 = 13.75`, gradient clipping, and AdamW `ε` homogeneity).
- `JepaScoreProofs/KLBarrier.lean`: Proposition 2 (pointwise Donsker–Varadhan KL quadratic tail inequality, general stationary slope root Eq. 6, clean-anchor `< 1/√η` ceiling and `0 < M̃_η(x) ≤ E_p[|X|]`, item (i) high-density/tail sandwich, item (ii) compact minimum and linear-in-`p(x)` valley barrier, item (iii) uniqueness under `E_p[X²] < ∞`, Gaussian closed form, and `e^{-x⁴}` super-Gaussian tail slope limit).
- `JepaScoreProofs/SubspaceVJP.lean`: Strict subspace-VJP Jensen bias (Schur-complement resolvent identity, `A`-invariant subspace characterization, spectral resolvent `symLog` integral Eq. 14, and strict upward expectation bias `E_U[ŝ_{VJP,m}] > S_{1:d}`).

## Build & Verify

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd lean
lake exe cache get
lake build
```

All theorems compile with zero `sorry` and depend only on Lean's three standard kernel axioms (`propext`, `Classical.choice`, `Quot.sound`).
