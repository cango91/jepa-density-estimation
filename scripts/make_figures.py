#!/usr/bin/env python3
"""Render native 5.5-inch vector PDF figures (`paper/figures/fig1..fig4.pdf`) with >=7.5pt typography."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"

# Enforce >= 7.5pt print legibility floor at 1:1 ICLR 5.5-inch width.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.3,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Okabe-Ito colorblind-safe palette.
BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
AMBER = "#E69F00"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#666666"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def make_fig1() -> None:
    v1d = read_tsv(RESULTS_DIR / "variational_1d.tsv")
    rows = read_tsv(RESULTS_DIR / "phase_diagram.tsv")
    kl_rows = read_tsv(RESULTS_DIR / "kl_and_collapse.tsv")
    eq_rows = [r for r in rows if r["mode"] == "scale_equiv_wd0"]

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.21))

    # (a) 1D variational solutions: SIGReg cliff vs KL flattening vs aligned SIGReg.
    ax = axes[0, 0]
    xg = np.array([float(r["x"]) for r in v1d])
    log_p = np.array([float(r["log_p"]) for r in v1d])
    ls_inv = np.array([float(r["log_slope_sigreg_inverted"]) for r in v1d])
    ls_kl = np.array([float(r["log_slope_kl_high_rho"]) for r in v1d])
    ls_aln = np.array([float(r["log_slope_sigreg_aligned"]) for r in v1d])

    # Shade dense mode cores while keeping all six zero-slope cusps unclipped above ylim.
    p_norm = np.exp(log_p - np.max(log_p))
    ax.fill_between(xg, -9.2, -9.2 + 2.5 * p_norm, color="#dddddd", alpha=0.75, label=r"Modes $p(x)$")
    ax.plot(xg, ls_inv, color=VERM, lw=1.45, ls="-", label=r"SIGReg ($\rho_{\mathrm{inv}}\!=\!4$)")
    ax.plot(xg, ls_kl, color=GREEN, lw=1.5, ls="-.", label=r"KL ($\rho_{\mathrm{inv}}\!=\!4$)")
    ax.plot(xg, ls_aln, color=BLUE, lw=1.25, ls="--", label=r"SIGReg ($\rho_{\mathrm{inv}}\!=\!0.01$)")
    ax.axhline(0.0, color=GRAY, ls=":", lw=0.65)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-9.2, 2.2)
    ax.set_yticks([-8, -4, 0])
    ax.set_xlabel(r"Input $x$ (modes at $\pm 1.5$)", labelpad=2)
    ax.set_ylabel(r"Log-slope $\log|f_\theta'(x)|$", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.6,
        handlelength=1.4,
        handletextpad=0.3,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (b) 4D phase diagram on log-spaced view noise with exact cell-boundary flip contour.
    ax = axes[0, 1]
    s1 = [r for r in eq_rows if float(r["scale"]) == 1.0]
    lams = np.array(sorted({float(r["lam"]) for r in s1}))
    augs = np.array(sorted({float(r["aug_sigma"]) for r in s1}))
    grid = np.zeros((len(lams), len(augs)))
    for r in s1:
        grid[np.searchsorted(lams, float(r["lam"])), np.searchsorted(augs, float(r["aug_sigma"]))] = float(r["sp_pure"])

    lam_edges = np.empty(len(lams) + 1)
    lam_edges[1:-1] = 0.5 * (lams[:-1] + lams[1:])
    lam_edges[0] = max(0.0, lams[0] - 0.5 * (lams[1] - lams[0]))
    lam_edges[-1] = min(1.00, lams[-1] + 0.5 * (lams[-1] - lams[-2]))

    log_augs = np.log(augs)
    log_aug_edges = np.empty(len(augs) + 1)
    log_aug_edges[1:-1] = 0.5 * (log_augs[:-1] + log_augs[1:])
    log_aug_edges[0] = log_augs[0] - 0.5 * (log_augs[1] - log_augs[0])
    log_aug_edges[-1] = log_augs[-1] + 0.5 * (log_augs[-1] - log_augs[-2])
    aug_edges = np.exp(log_aug_edges)

    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    div_norm = mcolors.TwoSlopeNorm(vmin=-0.95, vcenter=0.0, vmax=0.95)
    im = ax.pcolormesh(aug_edges, lam_edges, grid, cmap="RdBu_r", norm=div_norm, shading="flat")

    # Trace exact staircase boundary between positive (blue) and negative (red) cells.
    step_x: list[float] = []
    step_y: list[float] = []
    for i_row in range(len(lams)):
        neg_cols = np.flatnonzero(grid[i_row] < 0.0)
        if len(neg_cols) == 0:
            break
        bx = float(aug_edges[int(neg_cols[0])])
        if not step_x:
            step_x.extend([bx, bx])
            step_y.extend([float(lam_edges[i_row]), float(lam_edges[i_row + 1])])
        else:
            step_x.extend([bx, bx])
            step_y.extend([step_y[-1], float(lam_edges[i_row + 1])])
    if step_x:
        step_x.append(float(aug_edges[-1]))
        step_y.append(step_y[-1])
        ax.plot(step_x, step_y, color=DARK, ls="--", lw=1.2, zorder=4)

    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(aug_edges[0], aug_edges[-1])
    ax.set_ylim(lam_edges[0], lam_edges[-1])
    ax.set_xticks(augs, [f"{a:.2f}" for a in augs])
    ax.set_yticks(lams, [f"{l:.2f}" for l in lams])
    ax.set_xlabel(r"View noise $\sigma_{\mathrm{aug}}$", labelpad=2)
    ax.set_ylabel(r"SIGReg weight $\lambda$", labelpad=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5, pad=1.5)
    cbar.set_ticks([-0.8, 0.0, 0.8])
    ax.set_title(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", fontsize=8.2, pad=5)
    ax.text(-0.27, 1.10, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (c) Bijective RealNVP (KL vs SIGReg) and ResMLP across rho_inv in [1e-3, 999].
    ax = axes[1, 0]
    kl_x = np.array([float(r["rho_inv"]) for r in kl_rows])
    kl_y = np.array([float(r["kl_sp_pure"]) for r in kl_rows])
    kl_sd = np.array([float(r["kl_sp_pure_sd"]) for r in kl_rows])
    fsg_y = np.array([float(r["flow_sigreg_sp_pure"]) for r in kl_rows])
    fsg_sd = np.array([float(r["flow_sigreg_sp_pure_sd"]) for r in kl_rows])
    sg_y = np.array([float(r["sigreg_sp_pure"]) for r in kl_rows])
    sg_sd = np.array([float(r["sigreg_sp_pure_sd"]) for r in kl_rows])

    ax.errorbar(kl_x * 0.88, kl_y, yerr=kl_sd, color=GREEN, marker="D", ls="-", lw=1.35, ms=3.3, capsize=1.4, label="RealNVP + KL")
    ax.errorbar(
        kl_x * 1.14,
        fsg_y,
        yerr=fsg_sd,
        color=PURPLE,
        marker="s",
        mfc="none",
        mec=PURPLE,
        mew=0.95,
        ls="--",
        lw=1.25,
        ms=3.3,
        capsize=1.4,
        label="RealNVP + SIGReg",
    )
    ax.errorbar(kl_x, sg_y, yerr=sg_sd, color=BLUE, marker="o", ls="-", lw=1.35, ms=3.2, capsize=1.4, label=r"ResMLP $1\times$ + SIGReg")
    sub_eq2 = [r for r in eq_rows if float(r["scale"]) == 2.0]
    ax.scatter(
        [float(r["rho_inv"]) for r in sub_eq2],
        [float(r["sp_pure"]) for r in sub_eq2],
        facecolors="none",
        edgecolors=VERM,
        marker="^",
        s=18,
        linewidths=0.85,
        label=r"ResMLP $2\times$ + SIGReg",
        zorder=5,
    )
    ax.set_xscale("log")
    ax.set_xlim(7e-4, 2.0e3)
    ax.axhline(0.0, color=DARK, ls="--", lw=0.75)
    ax.axvline(0.64, color=GRAY, ls=":", lw=0.85)
    ax.text(0.50, -0.58, "flip", ha="right", va="center", fontsize=7.5, color=GRAY)
    ax.set_xlabel(r"Invariance ratio $\rho_{\mathrm{inv}}$", labelpad=2)
    ax.set_ylabel(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", labelpad=2)
    ax.set_ylim(-1.05, 1.06)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.46, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.38,
        handlelength=1.3,
        handletextpad=0.25,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (d) Amplitude collapse vs 0-homogeneous RankMe across rho_inv.
    ax = axes[1, 1]
    rm_norm = np.array([float(r["sigreg_rankme"]) / 4.0 for r in kl_rows])
    rm_sd = np.array([float(r["sigreg_rankme_sd"]) / 4.0 for r in kl_rows])
    tr_norm = np.array([float(r["sigreg_tr_cov_z"]) / 4.0 for r in kl_rows])
    tr_sd = np.array([float(r["sigreg_tr_cov_z_sd"]) / 4.0 for r in kl_rows])
    fsg_tr = np.array([float(r["flow_sigreg_tr_cov_z"]) / 4.0 for r in kl_rows])

    ax.errorbar(kl_x, rm_norm, yerr=rm_sd, color=AMBER, marker="s", ls="-", lw=1.4, ms=3.4, capsize=1.5, label=r"RankMe$/d$ (ResMLP)")
    ax.errorbar(kl_x, tr_norm, yerr=tr_sd, color=BLUE, marker="o", ls="-", lw=1.4, ms=3.4, capsize=1.5, label=r"$\mathrm{tr}\,\mathrm{Cov}/d$ (ResMLP)")
    ax.plot(kl_x, fsg_tr, color=PURPLE, marker="^", ls=":", lw=1.2, ms=3.1, label=r"$\mathrm{tr}\,\mathrm{Cov}/d$ (RealNVP)")
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel(r"Invariance ratio $\rho_{\mathrm{inv}}$", labelpad=2)
    ax.set_ylabel("Normalized scale / rank", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.45,
        handlelength=1.25,
        handletextpad=0.25,
        labelspacing=0.18,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    fig.subplots_adjust(left=0.115, right=0.95, bottom=0.12, top=0.86, wspace=0.38, hspace=0.88)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_phase_diagram.pdf")
    plt.close(fig)


def make_fig2() -> None:
    sv_rows = read_tsv(RESULTS_DIR / "fmnist_per_sv.tsv")
    uni_rows = read_tsv(RESULTS_DIR / "fmnist_unified.tsv")
    sl_rows = read_tsv(RESULTS_DIR / "fmnist_same_layer.tsv")

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.21))

    # (a) Per-rank MNIST AUROC plotted on true continuous lambda coordinates via pcolormesh.
    lams = np.array(sorted({float(r["lam"]) for r in sv_rows}))
    ranks = np.array(sorted({int(r["sv_rank"]) for r in sv_rows}))
    mat = np.zeros((len(ranks), len(lams)))
    for r in sv_rows:
        mat[np.searchsorted(ranks, int(r["sv_rank"])), np.searchsorted(lams, float(r["lam"]))] = float(r["mn_auroc"])

    # Cell edges in true continuous lambda space so horizontal scale matches panels (b)-(c).
    lam_edges = np.empty(len(lams) + 1)
    lam_edges[1:-1] = 0.5 * (lams[:-1] + lams[1:])
    lam_edges[0] = max(0.04, lams[0] - 0.5 * (lams[1] - lams[0]))
    lam_edges[-1] = min(1.00, lams[-1] + 0.5 * (lams[-1] - lams[-2]))
    rank_edges = np.arange(0.5, len(ranks) + 1.5, 1.0)

    ax = axes[0, 0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    div50 = mcolors.TwoSlopeNorm(vmin=0.05, vcenter=0.50, vmax=0.95)
    im = ax.pcolormesh(lam_edges, rank_edges, mat, cmap="RdBu_r", norm=div50, shading="flat")
    ax.contour(lams, ranks, mat, levels=[0.50], colors=DARK, linestyles="--", linewidths=1.1)
    ax.invert_yaxis()
    ax.set_xlim(0.04, 1.00)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_yticks([1, 8, 16, 24, 32])
    ax.set_xlabel(r"SIGReg weight $\lambda$", labelpad=2)
    ax.set_ylabel(r"Singular rank $k$", labelpad=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5, pad=1.5)
    cbar.set_ticks([0.1, 0.5, 0.9])
    cbar.ax.set_title("AUROC", fontsize=7.5, pad=2.5)
    ax.set_title(r"MNIST $\log\sigma_k(J_f)$", fontsize=8.2, pad=4)
    ax.text(-0.26, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # Shared series for (b) MNIST and (c) PatchShuf across continuous lambda.
    p_lams = np.array([float(r["lam"]) for r in uni_rows])
    series_spec = [
        (BLUE, "o", "-", "top1", r"Top-1 ($\log\sigma_1$)", False),
        (SKY, "^", "--", "mstar", r"$S_{1:m_{\mathrm{ID}}^*}$", True),
        (DARK, "D", "-.", "maha_256", r"Maha ($h_{256}$)", True),
        (AMBER, "P", ":", "vjp8", "VJP-8 ($z_{32}$)", False),
        (VERM, "v", "-", "top32", r"Full-32 ($S_{1:32}$)", False),
    ]

    handles, labels_leg = [], []
    for ax_t, pref_k, ylabel, p_tag in [
        (axes[0, 1], "mn", "MNIST AUROC", "(b)"),
        (axes[1, 0], "shuf", "PatchShuf AUROC", "(c)"),
    ]:
        for col, mk, ls, suf, lbl, hollow in series_spec:
            key = f"{pref_k}_{suf}"
            ys = np.array([float(r[key]) for r in uni_rows])
            sd = np.array([float(r[f"{key}_sd"]) for r in uni_rows])
            ax_t.errorbar(
                p_lams,
                ys,
                yerr=sd,
                color=col,
                marker=mk,
                mfc=("none" if hollow else col),
                mec=col,
                mew=0.95,
                ls=ls,
                lw=1.3,
                ms=3.5,
                capsize=1.5,
                label=lbl,
            )
        ax_t.axhline(0.5, color=GRAY, ls=":", lw=0.75)
        ax_t.set_xlim(0.04, 1.00)
        ax_t.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        ax_t.set_ylim(0.03, 1.03)
        ax_t.set_yticks([0.25, 0.50, 0.75, 1.00])
        ax_t.set_xlabel(r"SIGReg weight $\lambda$", labelpad=2)
        ax_t.set_ylabel(ylabel, labelpad=2)
        ax_t.grid(alpha=0.20, lw=0.45)
        ax_t.text(-0.26, 1.10, p_tag, transform=ax_t.transAxes, fontweight="bold", fontsize=8.6)
        if p_tag == "(b)":
            handles, labels_leg = ax_t.get_legend_handles_labels()

    fig.legend(
        handles,
        labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=5,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.65,
        handletextpad=0.3,
        handlelength=1.5,
    )

    # (d) Same-layer comparison at lambda = 0.50: 32D SIGReg head z vs 256D pre-head h.
    ax = axes[1, 1]
    r50 = [r for r in sl_rows if abs(float(r["lam"]) - 0.50) < 1e-6][0]
    cats = ["Full", "Top-1", "Maha", "k-NN"]
    z_keys = ["mn_z_full32", "mn_z_top1", "mn_z_maha", "mn_z_knn"]
    h_keys = ["mn_h_full256", "mn_h_top1", "mn_h_maha", "mn_h_knn"]
    zs_keys = ["shuf_z_full32", "shuf_z_top1", "shuf_z_maha", "shuf_z_knn"]
    hs_keys = ["shuf_h_full256", "shuf_h_top1", "shuf_h_maha", "shuf_h_knn"]

    xp = np.arange(len(cats))
    w = 0.19
    for off, ks, col, lbl in [
        (-1.5 * w, z_keys, BLUE, r"$z_{32}$ MN"),
        (-0.5 * w, h_keys, SKY, r"$h_{256}$ MN"),
        (+0.5 * w, zs_keys, VERM, r"$z_{32}$ Shuf"),
        (+1.5 * w, hs_keys, AMBER, r"$h_{256}$ Shuf"),
    ]:
        vals = [float(r50[k]) for k in ks]
        errs = [float(r50[f"{k}_sd"]) for k in ks]
        ax.bar(xp + off, vals, yerr=errs, width=w * 0.92, color=col, capsize=1.3, error_kw={"lw": 0.75}, label=lbl)

    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xticks(xp, cats)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Tap $z_{32}$ vs. $h_{256}$ ($\lambda=0.50$)", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.6,
        handlelength=1.1,
        handletextpad=0.3,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.10, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    fig.subplots_adjust(left=0.11, right=0.95, bottom=0.12, top=0.86, wspace=0.38, hspace=0.92)
    fig.savefig(OUT_DIR / "fig2_spectral_inversion.pdf")
    plt.close(fig)


def make_fig3() -> None:
    c200_path = RESULTS_DIR / "cifar10_200ep.tsv"
    c10_rows = read_tsv(RESULTS_DIR / "cifar10_resnet.tsv")
    nyq_rows = read_tsv(RESULTS_DIR / "ablation_nyquist.tsv")
    norm_rows = read_tsv(RESULTS_DIR / "ablation_norm_contrast.tsv")

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.21))

    # (a) 200-epoch CIFAR-10 2x2 augmentation causal ablation (SVHN AUROC across z and h).
    ax = axes[0, 0]
    if c200_path.exists():
        c200 = {r["setting"]: r for r in read_tsv(c200_path)}
        order = [
            ("geom_nocolor_0.80", "Geom"),
            ("crop_nocolor_0.80", "Crop"),
            ("geom_color_0.80", "Geom+Col"),
            ("crop_color_0.80", "Crop+Col"),
        ]
        avail = [(k, lbl) for k, lbl in order if k in c200]
    else:
        c200 = {}
        avail = []

    if avail:
        xp = np.arange(len(avail))
        w = 0.20
        for off, key, col, lbl in [
            (-1.5 * w, "svhn_z_f32", VERM, r"$z_{32}$ Full"),
            (-0.5 * w, "svhn_z_top1", AMBER, r"$z_{32}$ Top-1"),
            (+0.5 * w, "svhn_h_vjp16", BLUE, r"$h_{256}$ VJP-16"),
            (+1.5 * w, "svhn_h_maha", GREEN, r"$h_{256}$ Maha"),
        ]:
            vals = [float(c200[tag][key]) for tag, _ in avail]
            errs = [float(c200[tag][f"{key}_sd"]) for tag, _ in avail]
            ax.bar(xp + off, vals, yerr=errs, width=w * 0.92, color=col, capsize=1.3, error_kw={"lw": 0.75}, label=lbl)
        ax.set_xticks(xp, [lbl for _, lbl in avail])
    else:
        unsc = [r for r in c10_rows if r["setting"].startswith("unscaled_")]
        lams_u = [float(r["lam"]) for r in unsc]
        ax.plot(lams_u, [float(r["svhn_maha"]) for r in unsc], color=GREEN, marker="D", label="SVHN Maha")
        ax.plot(lams_u, [float(r["svhn_top1"]) for r in unsc], color=AMBER, marker="^", label="SVHN Top-1")
        ax.plot(lams_u, [float(r["svhn_f32"]) for r in unsc], color=VERM, marker="o", label="SVHN Full")
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("SVHN OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.6,
        handlelength=1.1,
        handletextpad=0.3,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (b) CIFAR-10 lambda sweep with distinct colors + B-scaled matched stars.
    ax = axes[0, 1]
    unsc = [r for r in c10_rows if r["setting"].startswith("unscaled_")]
    b_match = [r for r in c10_rows if r["setting"] == "batchB_ref_0.05_matched"][0]
    lams = np.array([float(r["lam"]) for r in unsc])
    for col, mk, ls, hollow, key, lbl in [
        (GREEN, "D", "-.", True, "svhn_maha", "SVHN Maha"),
        (VERM, "o", "-", False, "svhn_f32", "SVHN Full"),
        (AMBER, "^", "--", True, "svhn_top1", "SVHN Top-1"),
        (BLUE, "s", "-", False, "shuf_f32", "Shuf Full"),
    ]:
        ys = [float(r[key]) for r in unsc]
        sd = [float(r[f"{key}_sd"]) for r in unsc]
        ax.errorbar(
            lams,
            ys,
            yerr=sd,
            color=col,
            marker=mk,
            mfc=("none" if hollow else col),
            mec=col,
            mew=0.95,
            ls=ls,
            lw=1.25,
            ms=3.4,
            capsize=1.4,
            label=lbl,
        )
    lam_ref = float(b_match["lam"])
    lam_eff = (256.0 * lam_ref) / ((1.0 - lam_ref) + 256.0 * lam_ref)
    b_specs = [
        ("svhn_maha", -0.025, GREEN),
        ("svhn_f32", -0.035, VERM),
        ("svhn_top1", +0.036, AMBER),
        ("shuf_f32", +0.028, BLUE),
    ]
    for k_b, dx_b, col_b in b_specs:
        ax.scatter(
            [lam_eff + dx_b],
            [float(b_match[k_b])],
            marker="*",
            s=34,
            facecolors=col_b,
            edgecolors=DARK,
            linewidths=0.6,
            zorder=6,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xlim(0.04, 1.01)
    ax.set_ylim(0.24, 1.03)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Effective SIGReg $\lambda$", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    h_b, l_b = ax.get_legend_handles_labels()
    h_b.append(Line2D([0], [0], marker="*", ls="none", mfc="none", mec=DARK, mew=0.85, ms=6.2))
    l_b.append(r"$B{\times}$ ($c_B$ clip)")
    ax.legend(
        h_b,
        l_b,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.4,
        handlelength=1.1,
        handletextpad=0.22,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (c) Nyquist audit: medians plus all 10 individual seeds across every series.
    ax = axes[1, 0]
    t5 = [r for r in nyq_rows if float(r["t_max"]) == 5.0]
    knots = [int(r["num_knots"]) for r in t5]
    xp = np.arange(len(knots))
    rng_j = np.random.default_rng(0)

    has_1x_seeds = "enc_std1x_seeds" in t5[0] and bool(t5[0]["enc_std1x_seeds"])
    lbl_1x = r"Out $1\times$ ($\lambda\!=\!0.8$)" if has_1x_seeds else r"Out $1\times$ ($\lambda\!=\!0.8$, med)"
    for col, mk, ls, k_med, k_seeds, lbl in [
        (VERM, "o", "-", "direct_cov_err_med", "direct_seeds", r"Direct $Z$ ($\sigma_0\!=\!12$)"),
        (AMBER, "s", "-", "enc_wide16x_cov_err_med", "enc_wide16x_seeds", r"Out $16\times$ ($\lambda\!=\!1$)"),
        (BLUE, "^", "--", "enc_wide8x_cov_err_med", "enc_wide8x_seeds", r"Out $8\times$ ($\lambda\!=\!0.8$)"),
        (GREEN, "D", "-.", "enc_std1x_cov_err_med", "enc_std1x_seeds", lbl_1x),
    ]:
        meds = np.array([float(r[k_med]) for r in t5])
        ax.plot(xp, meds, color=col, marker=mk, ls=ls, lw=1.35, ms=3.8, label=lbl, zorder=4)
        if k_seeds and k_seeds in t5[0] and t5[0][k_seeds]:
            for xi, r in enumerate(t5):
                pts = [float(v) for v in r[k_seeds].split(",") if v]
                jit = rng_j.uniform(-0.10, 0.10, size=len(pts))
                ax.scatter(np.full(len(pts), xi) + jit, pts, color=col, s=7, alpha=0.35, linewidths=0, zorder=3)

    ax.set_yscale("log")
    ax.set_xticks(xp, [f"{k}\n({float(r['nyquist_half_period']):.0f})" for k, r in zip(knots, t5)])
    ax.set_ylim(0.08, 10000.0)
    ax.set_yticks([0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    ax.set_xlabel(r"Knots $M$ ($\pi/\Delta t$, $t_{\max}\!=\!5$)", labelpad=2)
    ax.set_ylabel("CovErr (10 seeds)", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.45,
        handlelength=1.25,
        handletextpad=0.25,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (d) Depth-matched 2x2 normalization audit.
    ax = axes[1, 1]
    by_mode = {r["norm_mode"]: r for r in norm_rows}
    cats = ["MNIST", "KMNIST", "PatchShuf"]
    cat_keys = [("mn_auroc", "mn_auroc_sd"), ("km_auroc", "km_auroc_sd"), ("shuf_auroc", "shuf_auroc_sd")]
    xp2 = np.arange(len(cats))
    w2 = 0.19
    for off, mkey, col, base_lbl in [
        (-1.5 * w2, "plain_conv3", BLUE, "Plain-3"),
        (-0.5 * w2, "groupnorm_conv3", VERM, "GN-3"),
        (+0.5 * w2, "plain_res_conv6", SKY, "PlainRes-6"),
        (+1.5 * w2, "preln_res_conv6", AMBER, "PreLN-6"),
    ]:
        row = by_mode[mkey]
        ds_shift = round(float(row["contrast_shift_2x_vs_05x"]))
        vals = [float(row[k]) for k, _ in cat_keys]
        errs = [float(row[ek]) for _, ek in cat_keys]
        ax.bar(xp2 + off, vals, yerr=errs, width=w2 * 0.92, color=col, capsize=1.3, error_kw={"lw": 0.75}, label=f"{base_lbl} ({ds_shift:+d})")
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xticks(xp2, cats)
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel(r"FashionMNIST split ($\lambda=0.94$)", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.45,
        handlelength=1.05,
        handletextpad=0.25,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.15, top=0.85, wspace=0.38, hspace=0.88)
    fig.savefig(OUT_DIR / "fig3_confounders_and_audit.pdf")
    plt.close(fig)


def make_fig4() -> None:
    f_rows = {r["model_key"]: r for r in read_tsv(RESULTS_DIR / "foundation_jepa_vits.tsv")}
    d_rows = read_tsv(RESULTS_DIR / "vit_noise_confound.tsv")
    s14 = [r for r in d_rows if r["arch"] == "dinov2_vits14"]
    b14 = [r for r in d_rows if r["arch"] == "dinov2_vitb14"]

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.21))

    # (a) Native 224x224 foundation JEPAs on Imagenette vs Imagenette-PatchShuf.
    ax = axes[0, 0]
    m_order = [
        ("lejepa_vits16_head64", "LJ-S\nH64"),
        ("lejepa_vits16_cls384", "LJ-S\nCLS"),
        ("lejepa_vitb16_head64", "LJ-B\nH64"),
        ("lejepa_vitb16_cls768", "LJ-B\nCLS"),
        ("ijepa_vith14_patch1280", "I-JEPA\nH/14"),
    ]
    full64 = [
        f_rows[mk]["exact_spectrum"] == "True"
        and int(f_rows[mk]["emb_dim"]) == 64
        and int(f_rows[mk]["num_probes"]) == 64
        for mk, _ in m_order
    ]
    xp = np.arange(len(m_order))
    w = 0.24
    for off, key, col, is_jac in [
        (-w, "shuf_jepa", VERM, True),
        (0.0, "shuf_top1", AMBER, True),
        (+w, "shuf_maha", GREEN, False),
    ]:
        vals = [float(f_rows[mk][key]) for mk, _ in m_order]
        errs = [float(f_rows[mk][f"{key}_se"]) for mk, _ in m_order]
        bars = ax.bar(xp + off, vals, yerr=errs, width=w * 0.92, color=col, capsize=1.3, error_kw={"lw": 0.75})
        if is_jac:
            for b_patch, ex in zip(bars, full64):
                if not ex:
                    b_patch.set_hatch("///")
                    b_patch.set_edgecolor(DARK)
                    b_patch.set_linewidth(0.45)
                    b_patch.set_alpha(0.78)
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xticks(xp, [lbl for _, lbl in m_order])
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("PatchShuf AUROC", labelpad=2)
    leg_a = [
        Patch(facecolor=VERM, label="Full / VJP-16 (///)"),
        Patch(facecolor=AMBER, label="Top-1 / Sk-1 (///)"),
        Patch(facecolor=GREEN, label="Maha"),
    ]
    ax.legend(
        handles=leg_a,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.35,
        handlelength=0.95,
        handletextpad=0.22,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (b) Native 224x224 foundation JEPAs on Imagenette vs SVHN (0-Rad vs JEPA/VJP-16 vs k-NN).
    ax = axes[0, 1]
    for off, key, col, is_jac in [
        (-w, "svhn_jepa", VERM, True),
        (0.0, "svhn_gauss", BLUE, False),
        (+w, "svhn_knn", PURPLE, False),
    ]:
        vals = [float(f_rows[mk][key]) for mk, _ in m_order]
        errs = [float(f_rows[mk][f"{key}_se"]) for mk, _ in m_order]
        bars = ax.bar(xp + off, vals, yerr=errs, width=w * 0.92, color=col, capsize=1.3, error_kw={"lw": 0.75})
        if is_jac:
            for idx_bar, (b_patch, ex, val_b) in enumerate(zip(bars, full64, vals)):
                if not ex:
                    b_patch.set_hatch("///")
                    b_patch.set_edgecolor(DARK)
                    b_patch.set_linewidth(0.45)
                    b_patch.set_alpha(0.78)
                if val_b < 0.01:
                    ax.text(
                        xp[idx_bar] + off,
                        0.03,
                        "<.01",
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=7.5,
                        color=VERM,
                    )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xticks(xp, [lbl for _, lbl in m_order])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(r"SVHN AUROC ($224^2$)", labelpad=2)
    leg_b = [
        Patch(facecolor=VERM, label="Full / VJP-16 (///)"),
        Patch(facecolor=BLUE, label="0-Rad (zero-shot)"),
        Patch(facecolor=PURPLE, label="Deep k-NN"),
    ]
    ax.legend(
        handles=leg_b,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.45,
        handlelength=1.0,
        handletextpad=0.25,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (c) Additive observation noise sigma_obs sweep on DINOv2 ViT-S/14 & ViT-B/14 (showing sigma_obs=0.05 dip).
    ax = axes[1, 0]
    sigs = np.array([float(r["obs_noise"]) for r in s14])
    for sub, col_v, col_m, mk_v, mk_m, tag_m in [
        (s14, VERM, BLUE, "o", "^", "S/14"),
        (b14, AMBER, GREEN, "s", "D", "B/14"),
    ]:
        ax.errorbar(
            sigs,
            [float(r["svhn_vjp16"]) for r in sub],
            yerr=[float(r["svhn_vjp16_se"]) for r in sub],
            color=col_v,
            marker=mk_v,
            ls="-",
            lw=1.3,
            ms=3.3,
            capsize=1.3,
            label=f"{tag_m} VJP-16",
        )
        ax.errorbar(
            sigs,
            [float(r["svhn_maha"]) for r in sub],
            yerr=[float(r["svhn_maha_se"]) for r in sub],
            color=col_m,
            marker=mk_m,
            mfc="none",
            mec=col_m,
            ls="--",
            lw=1.2,
            ms=3.3,
            capsize=1.3,
            label=f"{tag_m} Maha",
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_ylim(0.38, 1.02)
    ax.set_xlabel(r"Normalized noise $\sigma_{\mathrm{obs}}$", labelpad=2)
    ax.set_ylabel("SVHN AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.5,
        handlelength=1.3,
        handletextpad=0.28,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    # (d) Noise-induced false tau_audit inversion with external top legend (zero curve overlap).
    ax = axes[1, 1]
    ax.errorbar(
        sigs,
        [float(r["unsup_corr_id"]) for r in s14],
        yerr=[float(r["unsup_corr_id_se"]) for r in s14],
        color=BLUE,
        marker="o",
        lw=1.35,
        ms=3.5,
        capsize=1.4,
        label="DINOv2-S/14",
    )
    ax.errorbar(
        sigs,
        [float(r["unsup_corr_id"]) for r in b14],
        yerr=[float(r["unsup_corr_id_se"]) for r in b14],
        color=VERM,
        marker="s",
        lw=1.35,
        ms=3.5,
        capsize=1.4,
        label="DINOv2-B/14",
    )
    ax.axhline(0.0, color=DARK, ls="--", lw=0.75)
    ax.fill_between(sigs, -0.50, 0.0, color="#eaeaea", alpha=0.6)
    ax.text(0.04, 0.08, "False flip zone", transform=ax.transAxes, fontsize=7.5, color=DARK)
    ax.set_ylim(-0.50, 0.30)
    ax.set_xlabel(r"Normalized noise $\sigma_{\mathrm{obs}}$", labelpad=2)
    ax.set_ylabel(r"Audit $\tau_{\mathrm{audit}}$", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.5,
        handlelength=1.3,
        handletextpad=0.28,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.10, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=8.6)

    fig.subplots_adjust(left=0.115, right=0.98, bottom=0.12, top=0.86, wspace=0.38, hspace=0.88)
    fig.savefig(OUT_DIR / "fig4_vit_noise_confound.pdf")
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"Generated 4 vector PDF figures in {OUT_DIR}:")
    for p in sorted(OUT_DIR.glob("*.pdf")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
