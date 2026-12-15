"""Tests for spatial CTF config models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from leopard_em.pydantic_models.config.spatial_ctf_premultiply import SpatialPsfConfig


def test_spatial_psf_kernel_must_be_odd():
    # Even sizes >= 101 hit the odd validator (smaller values fail Field(ge=101) first).
    with pytest.raises(ValidationError, match="odd"):
        SpatialPsfConfig(kernel_size=102, grid_nx=4, grid_ny=4)


def test_spatial_psf_construct_valid():
    p = SpatialPsfConfig(kernel_size=129, grid_nx=8, grid_ny=8)
    assert p.kernel_size == 129 and p.grid_nx == 8 and p.grid_ny == 8


def test_spatial_psf_fft_default_needs_no_kernel():
    p = SpatialPsfConfig(grid_nx=8, grid_ny=8)
    assert p.method == "fft" and p.kernel_size is None


def test_spatial_psf_realspace_needs_kernel():
    with pytest.raises(ValidationError, match="kernel_size"):
        SpatialPsfConfig(method="realspace", grid_nx=4, grid_ny=4)
    p = SpatialPsfConfig(method="realspace", kernel_size=129, grid_nx=4, grid_ny=4)
    assert p.kernel_size == 129
