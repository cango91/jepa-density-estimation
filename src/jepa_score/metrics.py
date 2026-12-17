"""Representation diagnostics, complexity-matched controls, and bootstrap uncertainty."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def sample_sd(vals: list[float] | np.ndarray) -> float:
    """Unbiased sample standard deviation (`ddof=1`) across independent runs."""
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    """Effective rank of centered embeddings `z` (Garrido et al., 2023)."""
    z_centered = z - z.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(z_centered, compute_uv=False)
    p = sv / (np.sum(sv) + eps)
    p = p[p > eps]
    return float(np.exp(-np.sum(p * np.log(p))))


def covariance_error(z: np.ndarray) -> float:
    """Normalized Frobenius deviation `||Cov(z) - I_d||_F / sqrt(d)`."""
    cov = np.cov(z, rowvar=False)
    d = z.shape[-1]
    return float(np.linalg.norm(cov - np.eye(d), ord="fro") / math.sqrt(d))


def stratified_indices(targets: np.ndarray | list[int], n_total: int, seed: int = 2027) -> np.ndarray:
    """Deterministic class-balanced index subset drawn without replacement."""
    y = np.asarray(targets, dtype=np.int64)
    classes = np.unique(y)
    n_classes = len(classes)
    base_per_cls = n_total // n_classes
    rem = n_total - base_per_cls * n_classes
    rng = np.random.default_rng(seed)
    chosen = []
    for ci, c in enumerate(classes):
        idx_c = np.flatnonzero(y == c)
        take = base_per_cls + (1 if ci < rem else 0)
        chosen.append(rng.choice(idx_c, size=min(take, len(idx_c)), replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def make_patch_shuffled(imgs: torch.Tensor, grid: int = 4, seed: int = 999) -> torch.Tensor:
    """Permute non-overlapping `grid x grid` patches per image, preserving pixel histograms."""
    n, c, h, w = imgs.shape
    if h % grid != 0 or w % grid != 0:
        raise ValueError(f"Image size ({h}, {w}) must be divisible by grid={grid}")
    ph, pw = h // grid, w // grid
    patches = imgs.reshape(n, c, grid, ph, grid, pw).permute(0, 2, 4, 1, 3, 5).reshape(n, grid * grid, c, ph, pw)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.empty_like(patches)
    for i in range(n):
        perm = torch.randperm(grid * grid, generator=gen).to(imgs.device)
        if torch.all(perm == torch.arange(grid * grid, device=imgs.device)):
            perm = perm.roll(1)
        out[i] = patches[i, perm]
    return out.reshape(n, grid, grid, c, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(n, c, h, w).contiguous()


def fit_mahalanobis_scorer(h_fit: np.ndarray, reg: float = 0.1) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a shrinkage-regularized Gaussian log-density score `-0.5 * (h - mu)^T Sigma^{-1} (h - mu)`."""
    mu = h_fit.mean(0, keepdims=True).astype(np.float32)
    hc = h_fit - mu
    prec = np.linalg.inv((hc.T @ hc) / max(1, len(h_fit) - 1) + reg * np.eye(h_fit.shape[1])).astype(np.float32)

    def score_fn(h: np.ndarray) -> np.ndarray:
        d = h - mu
        return (-0.5 * np.einsum("ni,ij,nj->n", d, prec, d)).astype(np.float32)

    return score_fn


def bootstrap_auroc_se(
    scores_id: np.ndarray,
    scores_ood: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """Point estimate and bootstrap standard error of OOD AUROC (ID=1, OOD=0)."""
    y = np.concatenate([np.ones(len(scores_id)), np.zeros(len(scores_ood))])
    s = np.concatenate([scores_id, scores_ood])
    est = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n1, n0 = len(scores_id), len(scores_ood)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        i1 = rng.integers(0, n1, size=n1)
        i0 = rng.integers(0, n0, size=n0)
        vals[b] = roc_auc_score(y, np.concatenate([scores_id[i1], scores_ood[i0]]))
    return est, float(np.std(vals, ddof=1))


def bootstrap_spearman_se(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """Point estimate and bootstrap standard error of Spearman rank correlation."""
    est = float(spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[bi] = float(spearmanr(a[idx], b[idx]).statistic)
    return est, float(np.std(vals, ddof=1))
