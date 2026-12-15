"""Spatial CTF PSF grid + field models (used by ``SpatialCtfMatchTemplateManager``)."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import AfterValidator, Field, model_validator

from leopard_em.pydantic_models.custom_types import BaseModel2DTM


def _kernel_must_be_odd(v: int | None) -> int | None:
    if v is not None and v % 2 == 0:
        raise ValueError("kernel_size must be odd.")
    return v


class SpatialPsfConfig(BaseModel2DTM):
    """2D vertex grid for the spatial CTF (``nx * ny`` CTF evaluations per plane).

    ``method``:

    * ``"fft"`` (default): each distinct vertex CTF filters the whole image by FFT and
      the filtered copies are blended per pixel (``apply_spatial_ctf_grid_fft``). Exact
      (no PSF truncation); one inverse FFT per distinct vertex CTF. ``kernel_size`` is
      not used.
    * ``"realspace"``: per-pixel convolution with ``kernel_size`` crops of the PSF
      (``apply_spatial_psf_grid``). The crop keeps only detail coarser than about
      ``lambda * defocus / (kernel_size / 2 * pixel_size)``; kept for comparison.
    """

    method: Literal["fft", "realspace"] = "fft"
    kernel_size: Annotated[
        int | None,
        Field(ge=101, description="Side length of PSF kernel (realspace only)."),
        AfterValidator(_kernel_must_be_odd),
    ] = None
    grid_nx: Annotated[int, Field(ge=4, description="Vertices along normalized x.")]
    grid_ny: Annotated[int, Field(ge=4, description="Vertices along normalized y.")]

    @model_validator(mode="after")
    def _realspace_needs_kernel(self) -> SpatialPsfConfig:
        if self.method == "realspace" and self.kernel_size is None:
            raise ValueError("method 'realspace' needs kernel_size.")
        return self


class LinearDefocusSpatialConfig(BaseModel2DTM):
    """Spatial defocus via linear gradient in normalized image coordinates."""

    kind: Literal["linear_defocus"] = "linear_defocus"
    grad_mag_angstrom: float
    grad_angle_deg: float = 0.0


class QuadraticPhaseSpatialConfig(BaseModel2DTM):
    """Spatial phase shift (degrees): c + g*s + k*s**2 along alpha, clamped[0, 180]."""

    kind: Literal["quadratic_phase"] = "quadratic_phase"
    phase_c: float
    phase_g: float = 0.0
    phase_k: float = 0.0
    phase_alpha_deg: float = 0.0


SpatialModelConfig = Annotated[
    Union[LinearDefocusSpatialConfig, QuadraticPhaseSpatialConfig],
    Field(discriminator="kind"),
]
