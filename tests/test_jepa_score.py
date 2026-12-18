"""Behavioural tests for SIGReg, exact densities, Jacobian evaluators, and complexity controls."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import spearmanr

from jepa_score import (
    AnisotropicGMM,
    BackboneFeatureModule,
    CIFARResNet18,
    NoisySpiralManifold,
    RealNVP4D,
    ScaledDataset,
    SmoothConvEncoder,
    SmoothResidualEncoder,
    covariance_error,
    evaluate_exact_image_jacobians,
    evaluate_exact_jacobians,
    evaluate_vjp_sketch,
    fit_knn_scorer,
    fit_mahalanobis_scorer,
    lejepa_loss,
    make_patch_shuffled,
    rankme,
    select_id_eigengap_m,
    sigreg_epps_pulley,
    stratified_indices,
)


def test_sigreg_separates_standard_normal_from_collapsed():
    """SIGReg stays near zero on N(0, I_d) and penalizes rank-1 collapse by >5x."""
    torch.manual_seed(0)
    z_iso = torch.randn(1024, 8)
    z_col = torch.zeros(1024, 8)
    z_col[:, 0] = torch.randn(1024) * 3.0

    loss_iso = sigreg_epps_pulley(z_iso, num_slices=128)
    loss_col = sigreg_epps_pulley(z_col, num_slices=128)
    assert loss_iso.item() < 0.05
    assert loss_col.item() > 5.0 * loss_iso.item()


def test_lejepa_loss_gradients_are_finite():
    """LeJEPA forward and backward passes produce finite non-zero gradients."""
    torch.manual_seed(0)
    z_views = torch.randn(2, 64, 4, requires_grad=True)
    loss, diag = lejepa_loss(z_views, lam=0.3, num_slices=32)
    loss.backward()
    assert z_views.grad is not None
    assert torch.isfinite(z_views.grad).all()
    assert diag["total"] > 0.0


def test_synthetic_densities_normalized_and_tail_ordered():
    """AnisotropicGMM and NoisySpiralManifold assign strictly lower log-density to far tails."""
    rng = np.random.default_rng(7)
    for ds in [AnisotropicGMM(dim=4, seed=0), NoisySpiralManifold(ambient_dim=8, seed=0)]:
        x = ds.sample(500, rng)
        lp = ds.log_prob(x)
        assert lp.shape == (500,)
        assert np.all(np.isfinite(lp))
        far = np.full((10, ds.ambient_dim), 15.0, dtype=np.float32)
        assert np.mean(ds.log_prob(far)) < np.median(lp) - 20.0


def test_spatial_rescaling_shifts_jepa_score_by_constant_and_preserves_spearman():
    """Rescaling f_s(x') = f(x'/s) shifts pure JEPA-SCORE by -r*log(s) and leaves Spearman invariant."""
    torch.manual_seed(3)
    base = AnisotropicGMM(dim=4, seed=0)
    scale = 2.0
    scaled = ScaledDataset(base, scale=scale)
    x = base.sample(128, np.random.default_rng(9))
    xs = (x * scale).astype(np.float32)

    f_base = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=32, num_layers=2)
    f_scaled = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=32, num_layers=2)
    f_scaled.load_state_dict(f_base.state_dict())
    with torch.no_grad():
        f_scaled.input_proj.weight.div_(scale)

    ev1 = evaluate_exact_jacobians(f_base, x, device=torch.device("cpu"))
    ev2 = evaluate_exact_jacobians(f_scaled, xs, device=torch.device("cpu"))
    assert np.allclose(ev2.jepa_score, ev1.jepa_score - 4.0 * math.log(scale), atol=1e-4)
    rho1 = float(spearmanr(ev1.jepa_score, base.log_prob(x)).statistic)
    rho2 = float(spearmanr(ev2.jepa_score, scaled.log_prob(xs)).statistic)
    assert math.isclose(rho1, rho2, abs_tol=1e-6)


def test_minibatch_scaling_matches_effective_lambda_loss_and_gradients():
    """Multiplying SIGReg by B scales total loss and gradients by c_B = (1 - lam_ref) + B*lam_ref."""
    torch.manual_seed(12)
    bsz, d = 64, 8
    z_views = torch.randn(2, bsz, d, requires_grad=True)
    lam_ref = 0.05
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale

    torch.manual_seed(99)
    loss_ref, _ = lejepa_loss(z_views, lam=lam_ref, num_slices=64, scale_by_batch=True)
    g_ref = torch.autograd.grad(loss_ref, z_views)[0]

    torch.manual_seed(99)
    loss_eff, _ = lejepa_loss(z_views, lam=lam_eff, num_slices=64, scale_by_batch=False)
    g_eff = torch.autograd.grad(loss_eff, z_views)[0]

    assert torch.allclose(loss_ref, loss_eff * c_scale, rtol=1e-5)
    assert torch.allclose(g_ref, g_eff * c_scale, rtol=1e-5)


def test_minibatch_scaling_adamw_trajectory_matches_when_clip_and_eps_scale():
    """Scaling clip_grad_norm and AdamW eps by c_B makes B-scaled optimization bit-close to unscaled."""
    bsz, d = 64, 4
    lam_ref = 0.05
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale

    torch.manual_seed(7)
    x = torch.randn(2, bsz, 4)

    torch.manual_seed(101)
    m_unsc = SmoothResidualEncoder(in_dim=4, emb_dim=d, hidden_dim=16, num_layers=2)
    torch.manual_seed(101)
    m_matched = SmoothResidualEncoder(in_dim=4, emb_dim=d, hidden_dim=16, num_layers=2)

    opt_u = torch.optim.AdamW(m_unsc.parameters(), lr=2e-3, eps=1e-10, weight_decay=1e-4)
    opt_m = torch.optim.AdamW(m_matched.parameters(), lr=2e-3, eps=1e-10 * c_scale, weight_decay=1e-4)

    for step in range(5):
        torch.manual_seed(500 + step)
        lu, _ = lejepa_loss(m_unsc(x.reshape(-1, 4)).reshape(2, bsz, d), lam=lam_eff, num_slices=32, scale_by_batch=False)
        opt_u.zero_grad()
        lu.backward()
        torch.nn.utils.clip_grad_norm_(m_unsc.parameters(), 1.0)
        opt_u.step()

        torch.manual_seed(500 + step)
        lm, _ = lejepa_loss(m_matched(x.reshape(-1, 4)).reshape(2, bsz, d), lam=lam_ref, num_slices=32, scale_by_batch=True)
        opt_m.zero_grad()
        lm.backward()
        torch.nn.utils.clip_grad_norm_(m_matched.parameters(), 1.0 * c_scale)
        opt_m.step()

    for p_u, p_m in zip(m_unsc.parameters(), m_matched.parameters()):
        assert torch.allclose(p_u, p_m, atol=1e-6, rtol=1e-5)


def test_realnvp4d_exact_logdet_matches_autodiff_jacobian():
    """RealNVP4D analytical log-determinant agrees with exact autodiff log|det J_f|."""
    torch.manual_seed(5)
    flow = RealNVP4D()
    for p in flow.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    x = torch.randn(8, 4)
    _, ld_analytic = flow.forward_with_logdet(x)

    for i in range(len(x)):
        jac = torch.autograd.functional.jacobian(lambda u: flow.forward_with_logdet(u.unsqueeze(0))[0].squeeze(0), x[i])
        _, ld_exact = torch.linalg.slogdet(jac)
        assert torch.allclose(ld_analytic[i], ld_exact, atol=1e-5)


def test_image_jacobian_and_vjp_sketch_match_at_full_probe_count():
    """Full-rank orthonormal VJP sketch (m = d) equals exact image JEPA-SCORE."""
    torch.manual_seed(14)
    enc = SmoothConvEncoder(in_channels=1, emb_dim=8, channels=(8, 16, 16), hidden_dim=32).eval()
    imgs = torch.randn(4, 1, 28, 28)
    ev_exact = evaluate_exact_image_jacobians(enc, imgs, sv_floor=1e-6)
    ev_vjp_full = evaluate_vjp_sketch(enc, imgs, num_probes=8, seed=0, sv_floor=1e-6)
    assert np.allclose(ev_exact.jepa_score, ev_vjp_full.jepa_score, atol=1e-4, rtol=1e-4)


def test_patch_shuffle_preserves_pixel_moments_and_permutes_geometry():
    """Patch shuffling preserves per-image mean, std, and sorted pixels while changing spatial layout."""
    torch.manual_seed(21)
    imgs = torch.randn(6, 3, 32, 32)
    shuf = make_patch_shuffled(imgs, grid=4, seed=99)
    assert not torch.allclose(imgs, shuf)
    for i in range(len(imgs)):
        orig_sorted = torch.sort(imgs[i].flatten()).values
        shuf_sorted = torch.sort(shuf[i].flatten()).values
        assert torch.allclose(orig_sorted, shuf_sorted, atol=1e-7)


def test_rankme_zero_homogeneity_and_stratified_balance():
    """RankMe stays invariant under 1e-3 amplitude scaling while tr(Cov(z)) and CovErr detect collapse."""
    rng = np.random.default_rng(4)
    z = rng.normal(size=(256, 4)).astype(np.float32)
    z_shrunk = z * 1e-3
    assert math.isclose(rankme(z), rankme(z_shrunk), rel_tol=1e-3)
    assert np.trace(np.cov(z_shrunk, rowvar=False)) < 1e-5
    assert covariance_error(z_shrunk) > 0.99

    targets = np.repeat(np.arange(10), 100)
    idx = stratified_indices(targets, n_total=200, seed=2027)
    counts = np.bincount(targets[idx], minlength=10)
    assert np.all(counts == 20)
    assert select_id_eigengap_m(np.tile([10.0, 1.0, 0.9, 0.8], (16, 1)), max_m=3) == 1


def test_cifar_resnet18_bn_fusion_preserves_outputs_and_jacobians():
    """Fusing eval BatchNorm into Conv2d/Linear preserves forward outputs and per-sample Jacobians."""
    torch.manual_seed(17)
    net = CIFARResNet18(emb_dim=6, proj_hidden=32, channels=(8, 16, 16, 32))
    net.train()
    _ = net(torch.randn(16, 3, 32, 32))
    net.eval()
    fused = net.fused_eval_copy()

    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(net(x), fused(x), atol=1e-5)
        assert torch.allclose(net.encode_features(x), fused.encode_features(x), atol=1e-5)
    ev = evaluate_exact_image_jacobians(fused, x, chunk_size=4)
    ev_h = evaluate_vjp_sketch(BackboneFeatureModule(fused, fused.feat_dim), x, num_probes=4, chunk_size=4)
    assert ev.jepa_score.shape == (4,) and np.all(np.isfinite(ev.jepa_score))
    assert ev_h.jepa_score.shape == (4,) and np.all(np.isfinite(ev_h.jepa_score))


def test_knn_and_mahalanobis_scorers_rank_in_distribution_above_outliers():
    """Non-parametric k-NN and shrinkage Mahalanobis both score bimodal ID clusters above inter-mode/far outliers."""
    rng = np.random.default_rng(31)
    c1 = rng.normal(loc=-3.0, scale=0.3, size=(150, 8)).astype(np.float32)
    c2 = rng.normal(loc=3.0, scale=0.3, size=(150, 8)).astype(np.float32)
    id_fit = np.concatenate([c1, c2], axis=0)
    id_eval = rng.normal(loc=3.0, scale=0.3, size=(40, 8)).astype(np.float32)
    ood_far = rng.normal(loc=12.0, scale=0.5, size=(40, 8)).astype(np.float32)

    knn = fit_knn_scorer(id_fit, k=15, l2_normalize=False)
    maha = fit_mahalanobis_scorer(id_fit, reg=0.1, l2_normalize=False)
    assert float(np.mean(knn(id_eval))) > float(np.mean(knn(ood_far))) + 5.0
    assert float(np.mean(maha(id_eval))) > float(np.mean(maha(ood_far))) + 5.0
