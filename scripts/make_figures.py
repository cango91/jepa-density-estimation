#!/usr/bin/env python3
"""Render native 5.5-inch vector PDF figures (`paper/figures/fig1..fig4.pdf`) from `results/*.tsv`."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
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
    rows = read_tsv(RESULTS_DIR / "phase_diagram.tsv")
    kl_rows = read_tsv(RESULTS_DIR / "kl_and_collapse.tsv")
    eq_rows = [r for r in rows if r["mode"] == "scale_equiv_wd0"]
    unsc_rows = [r for r in rows if r["mode"] == "raw_adamw"]

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.82), gridspec_kw={"width_ratios": [1.02, 1.16, 1.00]})

    s1 = [r for r in eq_rows if float(r["scale"]) == 1.0]
    lams = sorted({float(r["lam"]) for r in s1})
    augs = sorted({float(r["aug_sigma"]) for r in s1})
    grid = np.zeros((len(lams), len(augs)))
    for r in s1:
        grid[lams.index(float(r["lam"])), augs.index(float(r["aug_sigma"]))] = float(r["sp_pure"])

    ax = axes[0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=-0.95, vmax=0.95)
    if grid.min() < 0.0 < grid.max():
        ax.contour(
            np.arange(len(augs)),
            np.arange(len(lams)),
            grid,
            levels=[0.0],
            colors="white",
            linestyles="--",
            linewidths=1.05,
            zorder=2,
        )
    ax.set_xticks(range(len(augs)), [f"{a:.2f}" for a in augs], rotation=28, ha="right")
    ax.set_yticks(range(len(lams)), [f"{l:.2f}" for l in lams])
    ax.set_xlabel(r"Augmentation $\sigma_{\mathrm{aug}}$", labelpad=2)
    ax.set_ylabel(r"SIGReg weight $\lambda$", labelpad=2)
    ax.text(-0.26, 1.04, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)
    cmap_v = plt.get_cmap("viridis")
    norm_v = plt.Normalize(-0.95, 0.95)
    for i in range(len(lams)):
        for j in range(len(augs)):
            val = grid[i, j]
            fg = "black" if val > 0.25 else "white"
            bg = cmap_v(norm_v(val))
            txt = ax.text(
                j,
                i,
                f"{val:.2f}".replace("-0.", "-.").replace("0.", "."),
                ha="center",
                va="center",
                color=fg,
                fontsize=5.4,
                zorder=4,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground=bg)])
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cbar.ax.tick_params(labelsize=5.7, pad=1.2)

    ax = axes[1]
    kl_x = np.array([float(r["rho_inv"]) for r in kl_rows])
    kl_y = np.array([float(r["kl_sp_pure"]) for r in kl_rows])
    kl_sd = np.array([float(r["kl_sp_pure_sd"]) for r in kl_rows])
    sg_y = np.array([float(r["sigreg_sp_pure"]) for r in kl_rows])
    sg_sd = np.array([float(r["sigreg_sp_pure_sd"]) for r in kl_rows])

    ax.errorbar(kl_x, kl_y, yerr=kl_sd, color=GREEN, marker="D", ls="-", lw=1.25, ms=3.0, capsize=1.5, label="KL Flow (RealNVP)", zorder=5)
    ax.errorbar(kl_x, sg_y, yerr=sg_sd, color=BLUE, marker="o", ls="-", lw=1.15, ms=2.8, capsize=1.5, label=r"SIGReg ($\rho_{\mathrm{inv}}\!\leq\!999$)", zorder=4)

    sub_eq2 = [r for r in eq_rows if float(r["scale"]) == 2.0]
    ax.scatter(
        [float(r["rho_inv"]) for r in sub_eq2],
        [float(r["sp_pure"]) for r in sub_eq2],
        facecolors="none",
        edgecolors=VERM,
        marker="^",
        s=15,
        linewidths=0.75,
        label=r"Scaled init $2\times$",
        zorder=5,
    )
    sub_u2 = [r for r in unsc_rows if float(r["scale"]) == 2.0]
    ax.scatter(
        [float(r["rho_inv"]) for r in sub_u2],
        [float(r["sp_pure"]) for r in sub_u2],
        facecolors="none",
        edgecolors=GRAY,
        marker="s",
        s=12,
        linewidths=0.65,
        alpha=0.8,
        label=r"Unscaled init $2\times$",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.axhline(0.0, color=DARK, ls="--", lw=0.7)
    ax.axvline(0.55, color="#888888", ls=":", lw=0.7)
    ax.set_xlabel(r"$\rho_{\mathrm{inv}} = \frac{1-\lambda}{\lambda}(\sigma_{\mathrm{aug}}/\sigma_{\mathrm{mode}})^2$", labelpad=2)
    ax.set_ylabel(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", labelpad=1)
    ax.set_ylim(-1.05, 1.06)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", framealpha=0.92, loc="lower left", fontsize=5.7, handletextpad=0.3, borderpad=0.22, labelspacing=0.2)
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.22, 1.04, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    ax = axes[2]
    s1_eq = [r for r in eq_rows if float(r["scale"]) == 1.0]
    xs = np.array([float(r["unsup_corr"]) for r in s1_eq])
    ys = np.array([float(r["sp_pure"]) for r in s1_eq])
    rm = np.array([float(r["rankme"]) for r in s1_eq])
    sc_p = ax.scatter(xs, ys, c=rm, cmap="cividis", vmin=3.90, vmax=4.00, s=16, edgecolors="white", linewidths=0.25, alpha=0.95, zorder=4)
    ax.axvline(0.0, color=DARK, ls="--", lw=0.7)
    ax.axhline(0.0, color=DARK, ls="--", lw=0.7)
    ax.set_xlabel(r"Audit $\tau_{\mathrm{audit}}$", labelpad=2)
    ax.set_ylabel(r"True Spearman $\rho$", labelpad=1)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.05, 1.06)
    n_inv = int(np.sum(ys < 0))
    n_pos = int(np.sum(ys >= 0))
    ax.text(
        0.04,
        0.93,
        f"30/30 ($1\\times$)\n({n_inv} inv, {n_pos} pos)",
        transform=ax.transAxes,
        fontsize=5.9,
        va="top",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cccccc", alpha=0.92),
    )
    cbar2 = fig.colorbar(sc_p, ax=ax, fraction=0.044, pad=0.025)
    cbar2.ax.tick_params(labelsize=5.7, pad=1.2)
    cbar2.set_label("RankMe", fontsize=6.2, labelpad=1.5)
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.22, 1.04, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    fig.subplots_adjust(left=0.08, right=0.925, bottom=0.23, top=0.90, wspace=0.56)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_phase_diagram.pdf")
    plt.close(fig)


def make_fig2() -> None:
    sv_rows = read_tsv(RESULTS_DIR / "fmnist_per_sv.tsv")
    uni_rows = read_tsv(RESULTS_DIR / "fmnist_unified.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.98), gridspec_kw={"width_ratios": [1.06, 1.0, 1.0]})

    lams = sorted({float(r["lam"]) for r in sv_rows})
    ranks = sorted({int(r["sv_rank"]) for r in sv_rows})
    mat = np.zeros((len(ranks), len(lams)))
    for r in sv_rows:
        mat[ranks.index(int(r["sv_rank"])), lams.index(float(r["lam"]))] = float(r["mn_auroc"])

    ax = axes[0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    im = ax.imshow(mat, origin="upper", aspect="auto", cmap="viridis", vmin=0.05, vmax=0.95)
    if mat.min() < 0.50 < mat.max():
        cs = ax.contour(
            np.arange(len(lams)),
            np.arange(len(ranks)),
            mat,
            levels=[0.50],
            colors="white",
            linestyles="--",
            linewidths=1.05,
        )
        segs = cs.allsegs[0]
        if segs:
            longest = max(segs, key=len)
            mid = longest[len(longest) // 2]
            ax.clabel(cs, fmt="0.50", fontsize=5.8, inline=True, manual=[(float(mid[0]), float(mid[1]))])
    ax.set_xticks(range(len(lams)), [f"{l:.2f}" for l in lams], rotation=32, ha="right")
    ax.set_yticks([0, 7, 15, 23, 31], ["1", "8", "16", "24", "32"])
    ax.set_xlabel(r"SIGReg weight $\lambda$", labelpad=2)
    ax.set_ylabel(r"Singular rank $k$ ($\sigma_1\!\geq\!\dots\!\geq\!\sigma_{32}$)", labelpad=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cbar.ax.tick_params(labelsize=5.7, pad=1.2)
    ax.text(-0.18, 1.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    p_lams = np.array([float(r["lam"]) for r in uni_rows])

    series_spec = [
        (BLUE, "o", "-", "top1", r"Top-1 ($\log\sigma_1$)", False, 3.0),
        (SKY, "^", "--", "mstar", r"ID-eigengap ($S_{1:m_{\mathrm{ID}}^*}$)", True, 4.6),
        (GREEN, "s", "-", "top4", r"Top-4 ($S_{1:4}$)", False, 2.8),
        (DARK, "D", "-.", "maha_256", r"ID-Maha (256D)", True, 3.3),
        (AMBER, "P", ":", "vjp8", r"8-probe VJP", False, 3.2),
        (VERM, "v", "-", "top32", r"Full-32 ($S_{1:32}$)", False, 3.0),
        (PURPLE, "x", "-.", "gauss", r"$-\frac{1}{2}\|z\|_2^2$", False, 3.2),
    ]

    handles, labels_leg = [], []
    for panel_idx, (prefix_key, ood_label, p_tag) in enumerate(
        [("mn", "MNIST AUROC", "(b)"), ("shuf", "PatchShuf AUROC", "(c)")]
    ):
        ax = axes[panel_idx + 1]
        for col, mk, ls, suf, lbl, hollow, msz in series_spec:
            key = f"{prefix_key}_{suf}"
            ys = np.array([float(r[key]) for r in uni_rows])
            sd = np.array([float(r[f"{key}_sd"]) for r in uni_rows])
            ax.errorbar(
                p_lams,
                ys,
                yerr=sd,
                color=col,
                marker=mk,
                mfc=("none" if hollow else col),
                mec=col,
                mew=0.9,
                ls=ls,
                lw=1.15,
                ms=msz,
                capsize=1.4,
                label=lbl,
            )
        ax.axhline(0.5, color=GRAY, ls=":", lw=0.7)
        ax.set_xlabel(r"SIGReg weight $\lambda$", labelpad=2)
        ax.set_ylabel(ood_label, labelpad=2)
        ax.set_ylim(0.03, 1.03)
        ax.grid(alpha=0.20, lw=0.45)
        ax.text(-0.20, 1.04, p_tag, transform=ax.transAxes, fontweight="bold", fontsize=8.2)
        if panel_idx == 0:
            handles, labels_leg = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.01),
        ncol=4,
        frameon=False,
        fontsize=6.1,
        columnspacing=0.8,
        handletextpad=0.35,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.21, top=0.77, wspace=0.49)
    fig.savefig(OUT_DIR / "fig2_spectral_inversion.pdf")
    plt.close(fig)


def make_fig3() -> None:
    c10_rows = read_tsv(RESULTS_DIR / "cifar10_resnet.tsv")
    nyq_rows = read_tsv(RESULTS_DIR / "ablation_nyquist.tsv")
    norm_rows = read_tsv(RESULTS_DIR / "ablation_norm_contrast.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.96), gridspec_kw={"width_ratios": [1.06, 1.00, 1.06]})

    ax = axes[0]
    unsc = [r for r in c10_rows if r["setting"].startswith("unscaled_")]
    b_match = [r for r in c10_rows if r["setting"] == "batchB_ref_0.05_matched"][0]
    lams = np.array([float(r["lam"]) for r in unsc])

    for col, mk, ls, hollow, key, lbl in [
        (PURPLE, "D", "-.", True, "svhn_maha", "SVHN Maha"),
        (VERM, "o", "-", False, "svhn_f32", "SVHN Full"),
        (VERM, "v", "--", True, "svhn_top1", "SVHN Top-1"),
        (BLUE, "s", "-", False, "shuf_f32", "Shuf Full"),
        (SKY, "^", "--", True, "shuf_top1", "Shuf Top-1"),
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
            mew=0.85,
            ls=ls,
            lw=1.1,
            ms=2.9,
            capsize=1.3,
            label=lbl,
        )

    # Map reference weight lam_ref (with *B=256 scaling) onto effective weight lam = B*lam_ref / (1 - lam_ref + B*lam_ref).
    lam_ref = float(b_match["lam"])
    bsz = 256.0
    lam_eff = (bsz * lam_ref) / ((1.0 - lam_ref) + bsz * lam_ref)
    b_vals = [float(b_match[k]) for k in ("svhn_maha", "svhn_f32", "svhn_top1", "shuf_f32", "shuf_top1")]
    ax.scatter(
        [lam_eff] * len(b_vals),
        b_vals,
        marker="*",
        s=42,
        facecolors="none",
        edgecolors=DARK,
        linewidths=0.9,
        zorder=6,
        label=r"$B{\times}$ ($\lambda_{\mathrm{ref}}\!=\!.05$)",
    )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.7)
    ax.set_xlabel(r"Effective SIGReg $\lambda$", labelpad=2)
    ax.set_ylabel("CIFAR-10 OOD AUROC", labelpad=2)
    ax.set_xlim(0.04, 1.00)
    ax.set_ylim(0.24, 1.02)
    ax.set_yticks([0.3, 0.5, 0.7, 0.9])
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=2,
        fontsize=5.2,
        columnspacing=0.45,
        handletextpad=0.25,
        handlelength=1.4,
        labelspacing=0.15,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.22, 1.04, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    ax = axes[1]
    t5 = [r for r in nyq_rows if float(r["t_max"]) == 5.0]
    knots = [int(r["num_knots"]) for r in t5]
    xp = np.arange(len(knots))

    for col, mk, ls, k_mean, k_sd, lbl in [
        (VERM, "o", "-", "direct_cov_err", "direct_cov_err_sd", r"Direct $Z$ ($\sigma_0\!=\!12$)"),
        (AMBER, "s", "-", "enc_wide16x_cov_err", "enc_wide16x_cov_err_sd", r"Enc $\lambda\!=\!1$ ($16\times$)"),
        (BLUE, "^", "--", "enc_wide8x_cov_err", "enc_wide8x_cov_err_sd", r"Enc $\lambda\!=\!.8$ ($8\times$)"),
        (GREEN, "D", "-.", "enc_std1x_cov_err", "enc_std1x_cov_err_sd", r"Enc $\lambda\!=\!.8$ ($1\times$ std)"),
    ]:
        ys = np.array([float(r[k_mean]) for r in t5])
        sds = np.array([float(r[k_sd]) for r in t5])
        y_lo = np.minimum(sds, ys * 0.85)
        ax.errorbar(xp, ys, yerr=[y_lo, sds], color=col, marker=mk, ls=ls, lw=1.15, ms=3.1, capsize=1.5, label=lbl)

    ax.set_yscale("log")
    ax.set_xticks(xp, [f"{k}\n({float(r['nyquist_half_period']):.0f})" for k, r in zip(knots, t5)])
    ax.set_xlabel(r"Knots $M$ ($\pi/\Delta t$, $t_{\max}\!=\!5$)", labelpad=2)
    ax.set_ylabel(r"CovErr $\|\hat\Sigma-I\|_F/\sqrt{d}$", labelpad=1)
    ax.set_ylim(0.10, 260.0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", framealpha=0.90, loc="upper right", fontsize=5.3, handletextpad=0.3, borderpad=0.2)
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.24, 1.04, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    ax = axes[2]
    by_mode = {r["norm_mode"]: r for r in norm_rows}
    cats = ["MNIST", "KMNIST", "PatchShuf"]
    cat_keys = [("mn_auroc", "mn_auroc_sd"), ("km_auroc", "km_auroc_sd"), ("shuf_auroc", "shuf_auroc_sd")]
    xp2 = np.arange(len(cats))
    w2 = 0.19
    arch_specs = [
        (-1.5 * w2, "plain_conv3", BLUE, "Plain-3"),
        (-0.5 * w2, "groupnorm_conv3", VERM, "GN-3"),
        (+0.5 * w2, "plain_res_conv6", SKY, "PlainRes-6"),
        (+1.5 * w2, "preln_res_conv6", AMBER, "PreLN-6"),
    ]
    for off, mkey, col, short_lbl in arch_specs:
        row = by_mode[mkey]
        d_shift = float(row["contrast_shift_2x_vs_05x"])
        lbl = f"{short_lbl} ({d_shift:+.0f})"
        vals = [float(row[k]) for k, _ in cat_keys]
        errs = [float(row[ek]) for _, ek in cat_keys]
        ax.bar(xp2 + off, vals, yerr=errs, width=w2 * 0.94, color=col, capsize=1.3, error_kw={"lw": 0.7}, alpha=0.92, label=lbl)
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.7)
    ax.set_xticks(xp2, cats)
    ax.set_xlabel(r"OOD split ($\lambda=0.94$)", labelpad=2)
    ax.set_ylabel("Clean OOD AUROC", labelpad=2)
    ax.set_ylim(0.0, 0.88)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        framealpha=0.92,
        loc="upper right",
        fontsize=5.2,
        handlelength=1.0,
        handletextpad=0.28,
        borderpad=0.18,
        labelspacing=0.18,
        title=r"Arch ($\Delta s_{\mathrm{vol}}$, nats)",
        title_fontsize=5.2,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.22, 1.04, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.22, top=0.80, wspace=0.44)
    fig.savefig(OUT_DIR / "fig3_confounders_and_audit.pdf")
    plt.close(fig)


def make_fig4() -> None:
    rows = read_tsv(RESULTS_DIR / "vit_noise_confound.tsv")
    s14 = [r for r in rows if r["arch"] == "dinov2_vits14"]
    b14 = [r for r in rows if r["arch"] == "dinov2_vitb14"]

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.98), gridspec_kw={"width_ratios": [1.05, 1.05, 0.92]})

    vit_series = [
        (VERM, "o", "-", False, "svhn_vjp16", "SVHN (VJP-16)"),
        (AMBER, "v", ":", False, "svhn_vjp16_top1", r"SVHN (Sketch $\log\sigma_1$)"),
        (PURPLE, "D", "--", True, "svhn_maha", "SVHN (ID-Maha)"),
        (BLUE, "s", "-", False, "c100_vjp16", "C100 (VJP-16)"),
        (SKY, "^", "--", True, "c100_maha", "C100 (ID-Maha)"),
        (GREEN, "P", "-", False, "mn_vjp16", "MNIST (VJP-16)"),
        (DARK, "x", "-.", False, "mn_maha", "MNIST (ID-Maha)"),
    ]

    h4, l4 = [], []
    for idx, (sub, tag, arch_lbl) in enumerate([(s14, "(a)", "ViT-S/14 ($d=384$)"), (b14, "(b)", "ViT-B/14 ($d=768$)")]):
        ax = axes[idx]
        sigs = np.array([float(r["obs_noise"]) for r in sub])
        for col, mk, ls, hollow, key, lbl in vit_series:
            ys = [float(r[key]) for r in sub]
            se = [float(r[f"{key}_se"]) for r in sub]
            ax.errorbar(
                sigs,
                ys,
                yerr=se,
                color=col,
                marker=mk,
                mfc=("none" if hollow else col),
                mec=col,
                mew=0.85,
                ls=ls,
                lw=1.1,
                ms=2.9,
                capsize=1.3,
                label=lbl,
            )
        ax.axhline(0.5, color=GRAY, ls=":", lw=0.7)
        ax.set_xlabel(r"Noise $\sigma_{\mathrm{obs}}$ ($\approx .225\sigma_{\mathrm{obs}}$ px)", labelpad=2)
        if idx == 0:
            ax.set_ylabel("OOD AUROC ($n=500$, boot SE)", labelpad=2)
        ax.set_ylim(0.16, 1.03)
        ax.text(
            0.96,
            0.05,
            arch_lbl,
            transform=ax.transAxes,
            ha="right",
            fontsize=6.1,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax.grid(alpha=0.20, lw=0.45)
        ax.text(-0.20, 1.04, tag, transform=ax.transAxes, fontweight="bold", fontsize=8.2)
        if idx == 0:
            h4, l4 = ax.get_legend_handles_labels()

    ax = axes[2]
    sigs = np.array([float(r["obs_noise"]) for r in s14])
    ax.errorbar(
        sigs,
        [float(r["unsup_corr_id"]) for r in s14],
        yerr=[float(r["unsup_corr_id_se"]) for r in s14],
        color=BLUE,
        marker="o",
        lw=1.2,
        ms=3.0,
        capsize=1.4,
        label="ViT-S/14",
    )
    ax.errorbar(
        sigs,
        [float(r["unsup_corr_id"]) for r in b14],
        yerr=[float(r["unsup_corr_id_se"]) for r in b14],
        color=VERM,
        marker="s",
        lw=1.2,
        ms=3.0,
        capsize=1.4,
        label="ViT-B/14",
    )
    ax.axhline(0.0, color=DARK, ls="--", lw=0.7)
    ax.fill_between(sigs, -0.50, 0.0, color="#eaeaea", alpha=0.55)
    ax.text(0.05, 0.07, "False flip\nzone", transform=ax.transAxes, fontsize=6.0, color="#333333")
    ax.set_xlabel(r"Noise $\sigma_{\mathrm{obs}}$", labelpad=2)
    ax.set_ylabel(r"Audit $\tau_{\mathrm{audit}}$", labelpad=1)
    ax.set_ylim(-0.50, 0.24)
    ax.legend(frameon=False, loc="upper right", fontsize=6.1, handletextpad=0.3)
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.24, 1.04, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.2)

    fig.legend(
        h4,
        l4,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=4,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.75,
        handletextpad=0.35,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.20, top=0.78, wspace=0.38)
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
