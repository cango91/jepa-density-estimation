"""Jacobian density estimation and LeJEPA + SIGReg diagnostics."""

from jepa_score.datasets import AnisotropicGMM, DensityDataset, NoisySpiralManifold, ScaledDataset
from jepa_score.jacobian import (
    ImageScoreEval,
    PointwiseJacobianEval,
    eval_vit_vjp_spectrum,
    evaluate_exact_image_jacobians,
    evaluate_exact_jacobians,
    evaluate_vjp_sketch,
    exact_sv_and_z,
    select_id_eigengap_m,
)
from jepa_score.metrics import (
    bootstrap_auroc_se,
    bootstrap_spearman_se,
    covariance_error,
    fit_mahalanobis_scorer,
    make_patch_shuffled,
    rankme,
    sample_sd,
    stratified_indices,
)
from jepa_score.models import (
    AffineCoupling4D,
    RealNVP4D,
    ResidualConv6Encoder,
    SmoothCIFARResNet,
    SmoothConvEncoder,
    SmoothResBlock,
    SmoothResidualEncoder,
)
from jepa_score.sigreg import lejepa_loss, sigreg_epps_pulley

__all__ = [
    "AffineCoupling4D",
    "AnisotropicGMM",
    "DensityDataset",
    "ImageScoreEval",
    "NoisySpiralManifold",
    "PointwiseJacobianEval",
    "RealNVP4D",
    "ResidualConv6Encoder",
    "ScaledDataset",
    "SmoothCIFARResNet",
    "SmoothConvEncoder",
    "SmoothResBlock",
    "SmoothResidualEncoder",
    "bootstrap_auroc_se",
    "bootstrap_spearman_se",
    "covariance_error",
    "eval_vit_vjp_spectrum",
    "evaluate_exact_image_jacobians",
    "evaluate_exact_jacobians",
    "evaluate_vjp_sketch",
    "exact_sv_and_z",
    "fit_mahalanobis_scorer",
    "lejepa_loss",
    "make_patch_shuffled",
    "rankme",
    "sample_sd",
    "select_id_eigengap_m",
    "sigreg_epps_pulley",
    "stratified_indices",
]
