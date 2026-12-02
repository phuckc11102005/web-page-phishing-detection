"""Public API cho module giảm chiều dữ liệu (Mục 2.2 & Mục 2.4c)."""

from src.features.dimensionality_reduction import (
    DimRedArtifacts,
    ReducedSplit,
    build_reducer,
    compute_one_third_dim,
    fit_transform_split,
    run_dimred_stage,
)

__all__ = [
    "DimRedArtifacts",
    "ReducedSplit",
    "build_reducer",
    "compute_one_third_dim",
    "fit_transform_split",
    "run_dimred_stage",
]
