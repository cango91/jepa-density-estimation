#!/usr/bin/env python3
"""Synthetic benchmarks for phase transition, KL contrast, manifold embedding, and Nyquist aliasing."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from jepa_score.datasets import AnisotropicGMM, DensityDataset, NoisySpiralManifold, ScaledDataset
from jepa_score.jacobian import evaluate_exact_jacobians
from jepa_score.metrics import covariance_error, rankme, sample_sd
from jepa_score.models import RealNVP4D, SmoothResidualEncoder
from jepa_score.sigreg import lejepa_loss, sigreg_epps_pulley

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def train_resmlp(
    ds: DensityDataset,
    lam: float,
    aug_sigma: float,
    emb_dim: int = 4,
    steps: int = 1000,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    num_knots: int = 33,
    input_scale_init: float = 1.0,
    seed: int = 42,
) -> SmoothResidualEncoder:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_tr = ds.sample(10000, rng)
    model = SmoothResidualEncoder(in_dim=ds.ambient_dim, emb_dim=emb_dim, hidden_dim=128, num_layers=3)
    if input_scale_init != 1.0:
        with torch.no_grad():
            model.input_proj.weight.div_(input_scale_init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    model.train()
    for _ in range(steps):
        idx = rng.integers(0, len(x_tr), size=256)
        views = ds.sample_views(x_tr[idx], num_views=2, aug_sigma=aug_sigma, rng=rng)
        vt = torch.from_numpy(views)
        zv = model(vt.reshape(512, ds.ambient_dim)).reshape(2, 256, emb_dim)
        loss, _ = lejepa_loss(zv, lam=lam, num_slices=96, num_knots=num_knots, pred_reduce="mean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


def eval_resmlp(model: SmoothResidualEncoder, x_test: np.ndarray, lp_test: np.ndarray) -> dict[str, float]:
    ev = evaluate_exact_jacobians(model, x_test, device=torch.device("cpu"))
    z = ev.z
    s_pure = ev.jepa_score
    s_cov = ev.cov_score
    s_gauss = -0.5 * np.sum(z**2, axis=-1)
    cov = np.cov(z, rowvar=False)
    return {
        "sp_pure": float(spearmanr(s_pure, lp_test).statistic),
        "sp_cov": float(spearmanr(s_cov, lp_test).statistic),
        "sp_gauss": float(spearmanr(s_gauss, lp_test).statistic),
        "unsup_corr": float(spearmanr(s_pure, s_gauss).statistic),
        "rankme": rankme(z),
        "tr_cov_z": float(np.trace(cov)),
        "cov_err": covariance_error(z),
        "logdet_std": float(np.std(s_pure, ddof=1)),
    }


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def run_phase_diagram() -> None:
    print("\n=== [1/4] 2x2 Scale-Invariance Ablation on 4D AnisotropicGMM ===")
    base_ds = AnisotropicGMM(dim=4, seed=0)
    base_mode = 0.22
    lams = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85]
    augs_s1 = [0.02, 0.05, 0.09, 0.14, 0.22]
    seeds = [42, 43, 44]

    modes = [
        ("raw_adamw", 1e-4, False),
        ("wd0_unscaled", 0.0, False),
        ("wd1e4_scaled", 1e-4, True),
        ("scale_equiv_wd0", 0.0, True),
    ]

    rows: list[dict[str, object]] = []
    for mode_tag, wd, scale_init in modes:
        for sc in [1.0, 2.0]:
            ds = ScaledDataset(base_ds, scale=sc)
            x_te = ds.sample(1000, np.random.default_rng(777))
            lp_te = ds.log_prob(x_te)
            for lam in lams:
                for a1 in augs_s1:
                    aug = round(a1 * sc, 4)
                    mets = [
                        eval_resmlp(
                            train_resmlp(
                                ds,
                                lam=lam,
                                aug_sigma=aug,
                                weight_decay=wd,
                                input_scale_init=(sc if scale_init else 1.0),
                                seed=sd,
                            ),
                            x_te,
                            lp_te,
                        )
                        for sd in seeds
                    ]
                    rho_inv = ((1.0 - lam) / lam) * ((a1 / base_mode) ** 2)
                    rows.append(
                        {
                            "mode": mode_tag,
                            "weight_decay": wd,
                            "scale_input_init": scale_init,
                            "scale": sc,
                            "lam": lam,
                            "aug_sigma": aug,
                            "rho_inv": round(rho_inv, 6),
                            "sp_pure": round(float(np.mean([m["sp_pure"] for m in mets])), 4),
                            "sp_pure_sd": round(sample_sd([m["sp_pure"] for m in mets]), 4),
                            "sp_cov": round(float(np.mean([m["sp_cov"] for m in mets])), 4),
                            "sp_cov_sd": round(sample_sd([m["sp_cov"] for m in mets]), 4),
                            "sp_gauss": round(float(np.mean([m["sp_gauss"] for m in mets])), 4),
                            "sp_gauss_sd": round(sample_sd([m["sp_gauss"] for m in mets]), 4),
                            "unsup_corr": round(float(np.mean([m["unsup_corr"] for m in mets])), 4),
                            "unsup_corr_sd": round(sample_sd([m["unsup_corr"] for m in mets]), 4),
                            "rankme": round(float(np.mean([m["rankme"] for m in mets])), 3),
                            "rankme_sd": round(sample_sd([m["rankme"] for m in mets]), 3),
                            "tr_cov_z": round(float(np.mean([m["tr_cov_z"] for m in mets])), 3),
                            "cov_err": round(float(np.mean([m["cov_err"] for m in mets])), 4),
                        }
                    )

        sub1 = {(r["lam"], round(float(r["aug_sigma"]), 4)): r for r in rows if r["mode"] == mode_tag and r["scale"] == 1.0}
        sub2 = {(r["lam"], round(float(r["aug_sigma"]) / 2.0, 4)): r for r in rows if r["mode"] == mode_tag and r["scale"] == 2.0}
        diffs = [abs(float(sub1[k]["sp_pure"]) - float(sub2[k]["sp_pure"])) for k in sub1]
        n_inv1 = sum(1 for r in sub1.values() if float(r["sp_pure"]) < 0)
        det1 = sum(1 for r in sub1.values() if (float(r["sp_pure"]) < 0) == (float(r["unsup_corr"]) < 0))
        det2 = sum(1 for r in sub2.values() if (float(r["sp_pure"]) < 0) == (float(r["unsup_corr"]) < 0))
        print(
            f"  {mode_tag:16s} | mean|Δρ(1x,2x)|={np.mean(diffs):.4f} (max {np.max(diffs):.4f}) | "
            f"1x sign-acc={det1}/30 ({n_inv1} inv), 2x={det2}/30"
        )

    out = RESULTS_DIR / "phase_diagram.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def run_kl_and_collapse() -> None:
    print("\n=== [2/4] 4D RealNVP KL vs SIGReg Across rho_inv in [1e-3, 999] ===")
    ds = AnisotropicGMM(dim=4, seed=0)
    base_mode = 0.22
    x_te = ds.sample(1000, np.random.default_rng(777))
    lp_te = ds.log_prob(x_te)
    seeds = [42, 43, 44]

    grid = [
        (0.85, 0.02),
        (0.85, 0.05),
        (0.70, 0.09),
        (0.50, 0.09),
        (0.30, 0.09),
        (0.30, 0.14),
        (0.15, 0.14),
        (0.05, 0.14),
        (0.05, 0.22),
        (0.015, 0.22),
        (0.004, 0.22),
        (0.001, 0.22),
    ]

    rows: list[dict[str, object]] = []
    for lam, aug in grid:
        rho_inv = ((1.0 - lam) / lam) * ((aug / base_mode) ** 2)
        kl_sp, kl_cov, kl_std, kl_rm, kl_tr = [], [], [], [], []
        sg_sp, sg_cov, sg_std, sg_rm, sg_tr = [], [], [], [], []

        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            x_tr = ds.sample(10000, rng)
            flow = RealNVP4D()
            opt = torch.optim.AdamW(flow.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000, eta_min=1e-5)
            for _ in range(1000):
                idx = rng.integers(0, len(x_tr), size=256)
                xb = torch.from_numpy(x_tr[idx])
                v1 = xb + torch.randn_like(xb) * aug
                v2 = xb + torch.randn_like(xb) * aug
                z1, ld1 = flow.forward_with_logdet(v1)
                z2, ld2 = flow.forward_with_logdet(v2)
                zm = 0.5 * (z1 + z2)
                pred = 0.5 * ((z1 - zm).pow(2).mean() + (z2 - zm).pow(2).mean())
                kl = (0.25 * (z1.pow(2).sum(-1) + z2.pow(2).sum(-1)) - 0.5 * (ld1 + ld2)).mean() / 4.0
                loss = (1.0 - lam) * pred + lam * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
                opt.step()
                sched.step()
            with torch.no_grad():
                zt, ldt = flow.forward_with_logdet(torch.from_numpy(x_te))
                zn = zt.numpy()
                ldn = ldt.numpy()
                covn = ldn - 0.5 * np.sum(zn**2, axis=-1)
            kl_sp.append(float(spearmanr(ldn, lp_te).statistic))
            kl_cov.append(float(spearmanr(covn, lp_te).statistic))
            kl_std.append(float(np.std(ldn, ddof=1)))
            kl_rm.append(rankme(zn))
            kl_tr.append(float(np.trace(np.cov(zn, rowvar=False))))

            enc = train_resmlp(ds, lam=lam, aug_sigma=aug, weight_decay=0.0, seed=sd)
            ev_m = eval_resmlp(enc, x_te, lp_te)
            sg_sp.append(ev_m["sp_pure"])
            sg_cov.append(ev_m["sp_cov"])
            sg_std.append(ev_m["logdet_std"])
            sg_rm.append(ev_m["rankme"])
            sg_tr.append(ev_m["tr_cov_z"])

        r: dict[str, object] = {
            "lam": lam,
            "aug_sigma": aug,
            "rho_inv": round(rho_inv, 6),
            "kl_sp_pure": round(float(np.mean(kl_sp)), 4),
            "kl_sp_pure_sd": round(sample_sd(kl_sp), 4),
            "kl_sp_cov": round(float(np.mean(kl_cov)), 4),
            "kl_logdet_std": round(float(np.mean(kl_std)), 4),
            "kl_logdet_std_sd": round(sample_sd(kl_std), 4),
            "kl_rankme": round(float(np.mean(kl_rm)), 3),
            "kl_tr_cov_z": round(float(np.mean(kl_tr)), 4),
            "sigreg_sp_pure": round(float(np.mean(sg_sp)), 4),
            "sigreg_sp_pure_sd": round(sample_sd(sg_sp), 4),
            "sigreg_sp_cov": round(float(np.mean(sg_cov)), 4),
            "sigreg_logdet_std": round(float(np.mean(sg_std)), 4),
            "sigreg_rankme": round(float(np.mean(sg_rm)), 3),
            "sigreg_rankme_sd": round(sample_sd(sg_rm), 3),
            "sigreg_tr_cov_z": round(float(np.mean(sg_tr)), 5),
            "sigreg_tr_cov_z_sd": round(sample_sd(sg_tr), 5),
        }
        rows.append(r)
        print(
            f"  rho={rho_inv:8.3f} | KL={r['kl_sp_pure']:+.4f}±{r['kl_sp_pure_sd']:.3f} | "
            f"SIGReg={r['sigreg_sp_pure']:+.4f}±{r['sigreg_sp_pure_sd']:.3f} (RankMe={r['sigreg_rankme']:.2f}, trCov={r['sigreg_tr_cov_z']:.5f})"
        )

    out = RESULTS_DIR / "kl_and_collapse.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def run_spiral8() -> None:
    print("\n=== [3/4] Non-Invertible Manifold Sweep: spiral8 (D=8, d=4) ===")
    ds = NoisySpiralManifold(ambient_dim=8, noise_std=0.18, seed=0)
    x_te = ds.sample(1000, np.random.default_rng(777))
    lp_te = ds.log_prob(x_te)
    lams = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85]
    seeds = [42, 43, 44]
    rows: list[dict[str, object]] = []
    for lam in lams:
        ms = [eval_resmlp(train_resmlp(ds, lam=lam, aug_sigma=0.10, emb_dim=4, steps=1200, seed=sd), x_te, lp_te) for sd in seeds]
        r: dict[str, object] = {
            "lam": lam,
            "sp_pure": round(float(np.mean([m["sp_pure"] for m in ms])), 4),
            "sp_pure_sd": round(sample_sd([m["sp_pure"] for m in ms]), 4),
            "sp_cov": round(float(np.mean([m["sp_cov"] for m in ms])), 4),
            "sp_cov_sd": round(sample_sd([m["sp_cov"] for m in ms]), 4),
            "sp_gauss": round(float(np.mean([m["sp_gauss"] for m in ms])), 4),
            "sp_gauss_sd": round(sample_sd([m["sp_gauss"] for m in ms]), 4),
            "unsup_corr": round(float(np.mean([m["unsup_corr"] for m in ms])), 4),
            "unsup_corr_sd": round(sample_sd([m["unsup_corr"] for m in ms]), 4),
            "rankme": round(float(np.mean([m["rankme"] for m in ms])), 3),
            "tr_cov_z": round(float(np.mean([m["tr_cov_z"] for m in ms])), 3),
        }
        rows.append(r)
        print(f"  lam={lam:.2f} | pure={r['sp_pure']:+.4f}±{r['sp_pure_sd']:.3f} cov={r['sp_cov']:+.4f} gauss={r['sp_gauss']:+.4f}")
    out = RESULTS_DIR / "spiral8.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def run_nyquist() -> None:
    print("\n=== [4/4] Epps-Pulley Nyquist Quadrature Ablation ===")
    ds = AnisotropicGMM(dim=4, seed=0)
    x_te = ds.sample(1000, np.random.default_rng(777))
    knots_list = [9, 17, 33, 65]
    seeds = [42, 43, 44]
    rows: list[dict[str, object]] = []

    for t_max in [3.0, 5.0]:
        for m_knots in knots_list:
            dt = t_max / (m_knots - 1)
            nyq_half = math.pi / dt
            alias_per = 2.0 * math.pi / dt

            e1x_ce, e1x_max = [], []
            e8x_ce, e8x_max = [], []
            e16x_ce, e16x_esc = [], []
            dz_ce, dz_esc = [], []

            for sd in seeds:
                torch.manual_seed(sd)
                rng0 = np.random.default_rng(sd)
                x_tr0 = ds.sample(4000, rng0)
                m1x = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=128, num_layers=3)
                opt0 = torch.optim.AdamW(m1x.parameters(), lr=3e-3, weight_decay=0.0)
                for _ in range(500):
                    idx = rng0.integers(0, len(x_tr0), size=256)
                    views = ds.sample_views(x_tr0[idx], 2, 0.05, rng0)
                    zv = m1x(torch.from_numpy(views).reshape(512, 4)).reshape(2, 256, 4)
                    loss0, _ = lejepa_loss(zv, lam=0.80, num_slices=96, num_knots=m_knots, t_max=t_max, pred_reduce="mean")
                    opt0.zero_grad()
                    loss0.backward()
                    opt0.step()
                with torch.no_grad():
                    zt0 = m1x(torch.from_numpy(x_te)).numpy()
                e1x_max.append(float(np.max(np.abs(zt0))))
                e1x_ce.append(covariance_error(zt0))

                torch.manual_seed(sd)
                rng = np.random.default_rng(sd)
                x_tr = ds.sample(4000, rng)
                m80 = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=128, num_layers=3)
                with torch.no_grad():
                    m80.out_proj.weight.mul_(8.0)
                opt80 = torch.optim.AdamW(m80.parameters(), lr=3e-3, weight_decay=0.0)
                for _ in range(500):
                    idx = rng.integers(0, len(x_tr), size=256)
                    views = ds.sample_views(x_tr[idx], 2, 0.05, rng)
                    zv = m80(torch.from_numpy(views).reshape(512, 4)).reshape(2, 256, 4)
                    loss80, _ = lejepa_loss(zv, lam=0.80, num_slices=96, num_knots=m_knots, t_max=t_max, pred_reduce="mean")
                    opt80.zero_grad()
                    loss80.backward()
                    opt80.step()
                with torch.no_grad():
                    zt80 = m80(torch.from_numpy(x_te)).numpy()
                e8x_max.append(float(np.max(np.abs(zt80))))
                e8x_ce.append(covariance_error(zt80))

                torch.manual_seed(sd)
                rng1 = np.random.default_rng(sd)
                x_tr1 = ds.sample(4000, rng1)
                m100 = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=128, num_layers=3)
                with torch.no_grad():
                    m100.out_proj.weight.mul_(16.0)
                opt100 = torch.optim.AdamW(m100.parameters(), lr=3e-3, weight_decay=0.0)
                for _ in range(500):
                    idx = rng1.integers(0, len(x_tr1), size=256)
                    zb = m100(torch.from_numpy(x_tr1[idx]))
                    loss100 = sigreg_epps_pulley(zb, num_slices=96, num_knots=m_knots, t_max=t_max)
                    opt100.zero_grad()
                    loss100.backward()
                    opt100.step()
                with torch.no_grad():
                    zt100 = m100(torch.from_numpy(x_te)).numpy()
                e16x_esc.append(float(np.mean(np.max(np.abs(zt100), axis=1) > 6.0) * 100.0))
                e16x_ce.append(covariance_error(zt100))

                torch.manual_seed(sd)
                z = (torch.randn(512, 4) * 12.0).requires_grad_(True)
                optz = torch.optim.Adam([z], lr=0.2)
                for _ in range(400):
                    lossz = sigreg_epps_pulley(z, num_slices=128, num_knots=m_knots, t_max=t_max)
                    optz.zero_grad()
                    lossz.backward()
                    optz.step()
                zn = z.detach().numpy()
                dz_esc.append(float(np.mean(np.max(np.abs(zn), axis=1) > 6.0) * 100.0))
                dz_ce.append(covariance_error(zn))

            r: dict[str, object] = {
                "t_max": t_max,
                "num_knots": m_knots,
                "nyquist_half_period": round(nyq_half, 2),
                "alias_period": round(alias_per, 2),
                "enc_std1x_max_z": round(float(np.mean(e1x_max)), 2),
                "enc_std1x_cov_err": round(float(np.mean(e1x_ce)), 4),
                "enc_std1x_cov_err_sd": round(sample_sd(e1x_ce), 4),
                "enc_wide8x_max_z": round(float(np.mean(e8x_max)), 2),
                "enc_wide8x_cov_err": round(float(np.mean(e8x_ce)), 4),
                "enc_wide8x_cov_err_sd": round(sample_sd(e8x_ce), 4),
                "enc_wide16x_escaped_pct": round(float(np.mean(e16x_esc)), 2),
                "enc_wide16x_cov_err": round(float(np.mean(e16x_ce)), 4),
                "enc_wide16x_cov_err_sd": round(sample_sd(e16x_ce), 4),
                "direct_escaped_pct": round(float(np.mean(dz_esc)), 2),
                "direct_cov_err": round(float(np.mean(dz_ce)), 4),
                "direct_cov_err_sd": round(sample_sd(dz_ce), 4),
            }
            rows.append(r)
            print(
                f"  t_max={t_max:3.1f} M={m_knots:2d} | 1x={r['enc_std1x_cov_err']:.3f} | "
                f"8x={r['enc_wide8x_cov_err']:.3f} | 16x={r['enc_wide16x_cov_err']:.3f} | DirectZ={r['direct_cov_err']:.3f}"
            )

    out = RESULTS_DIR / "ablation_nyquist.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["all", "phase", "kl", "spiral", "nyquist"], default="all")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.part in ("all", "phase"):
        run_phase_diagram()
    if args.part in ("all", "kl"):
        run_kl_and_collapse()
    if args.part in ("all", "spiral"):
        run_spiral8()
    if args.part in ("all", "nyquist"):
        run_nyquist()
    print(f"\nSynthetic suite ({args.part}) finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
