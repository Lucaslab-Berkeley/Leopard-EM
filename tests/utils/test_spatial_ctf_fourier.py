"""The FFT spatial CTF equals the real-space PSF grid with untruncated kernels."""

import math

import pytest
import torch

from leopard_em.pydantic_models.data_structures import OpticsGroup
from leopard_em.utils.spatial_ctf_fields import defocus_linear_increment_vertex_grid
from leopard_em.utils.spatial_ctf_fourier import (
    apply_spatial_ctf_grid_fft,
    axis_weights_linear,
    axis_weights_quadratic,
    electron_wavelength_angstrom,
    linear_blend_attenuation,
    max_linear_blend_spacing,
)
from leopard_em.utils.spatial_ctf_realspace import (
    _ctf_rfft_single,
    apply_circular_ctf_multiply,
    apply_spatial_psf_grid,
    build_psf_kernel_grid_defocus,
    build_psf_kernel_grid_phase,
    ctf_to_psf_crop,
)

DEV = torch.device("cpu")
# Odd square image with a full-size odd kernel: every real-space window covers the
# whole (circular) image once, so the real-space path is untruncated.
SIZE = 65


def _optics(**kw) -> OpticsGroup:
    base = {
        "label": "t",
        "pixel_size": 1.0,
        "voltage": 300.0,
        "defocus_u": 5200.0,
        "defocus_v": 4800.0,
        "astigmatism_angle": 30.0,
    }
    base.update(kw)
    return OpticsGroup(**base)


def _image(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(SIZE, SIZE, generator=g)


@pytest.mark.parametrize("grid", [(1, 1), (1, 3), (3, 1), (2, 2), (4, 3)])
def test_fft_matches_realspace_defocus_bilinear(grid):
    nx, ny = grid
    optics = _optics()
    img = _image()
    inc = defocus_linear_increment_vertex_grid(nx, ny, 3000.0, 25.0, device=DEV)
    vertex_d = 5000.0 + inc
    kg = build_psf_kernel_grid_defocus(optics, vertex_d, 0.0, (SIZE, SIZE), SIZE, DEV)
    ref = apply_spatial_psf_grid(
        img, kg, grid_nx=nx, grid_ny=ny, blend="bilinear", kernel_size=SIZE
    )
    out = apply_spatial_ctf_grid_fft(
        img,
        vertex_d,
        lambda v: _ctf_rfft_single(optics, v, 0.0, (SIZE, SIZE), DEV),
        blend="bilinear",
    )
    scale = ref.abs().max()
    assert torch.allclose(out, ref, atol=1e-4 * float(scale), rtol=0)


@pytest.mark.parametrize("grid", [(3, 3), (4, 5), (2, 4)])
def test_fft_matches_realspace_phase_biquadratic(grid):
    nx, ny = grid
    optics = _optics()
    img = _image(1)
    gx = torch.linspace(0, 1, nx)[:, None]
    gy = torch.linspace(0, 1, ny)[None, :]
    phase = 20.0 + 60.0 * gx + 40.0 * gy**2  # (nx, ny) degrees
    kg = build_psf_kernel_grid_phase(optics, 5000.0, phase, (SIZE, SIZE), SIZE, DEV)
    ref = apply_spatial_psf_grid(
        img, kg, grid_nx=nx, grid_ny=ny, blend="biquadratic", kernel_size=SIZE
    )
    out = apply_spatial_ctf_grid_fft(
        img,
        phase,
        lambda v: _ctf_rfft_single(optics, 5000.0, v, (SIZE, SIZE), DEV),
        blend="biquadratic",
    )
    scale = ref.abs().max()
    assert torch.allclose(out, ref, atol=1e-4 * float(scale), rtol=0)


@pytest.mark.parametrize("grid", [(1, 1), (2, 3)])
def test_fft_matches_realspace_complex_ctf(grid):
    """Odd aberrations make the CTF complex: both paths apply conj(CTF)."""
    nx, ny = grid
    img = _image(2)
    g = torch.Generator().manual_seed(7)
    # valid rfft layouts of asymmetric real kernels -> complex, non-even CTFs
    kernels = torch.randn(nx, ny, SIZE, SIZE, generator=g)
    ctfs = torch.fft.rfft2(kernels)
    values = torch.arange(nx * ny, dtype=torch.float32).reshape(nx, ny)
    kg = torch.stack(
        [
            torch.stack(
                [ctf_to_psf_crop(ctfs[i, j], (SIZE, SIZE), SIZE) for j in range(ny)]
            )
            for i in range(nx)
        ]
    )
    ref = apply_spatial_psf_grid(
        img, kg, grid_nx=nx, grid_ny=ny, blend="bilinear", kernel_size=SIZE
    )
    out = apply_spatial_ctf_grid_fft(
        img,
        values,
        lambda v: ctfs[int(round(v)) // ny, int(round(v)) % ny],
        blend="bilinear",
    )
    scale = ref.abs().max()
    assert torch.allclose(out, ref, atol=1e-4 * float(scale), rtol=0)


def test_uniform_field_equals_fourier_multiply():
    optics = _optics()
    img = _image(3)
    shape = (64, 80)
    img = torch.randn(*shape, generator=torch.Generator().manual_seed(3))
    vertex_d = torch.full((4, 4), 5000.0)
    out = apply_spatial_ctf_grid_fft(
        img,
        vertex_d,
        lambda v: _ctf_rfft_single(optics, v, 0.0, shape, DEV),
        blend="bilinear",
    )
    ref = apply_circular_ctf_multiply(img, optics, 5000.0, 0.0)
    assert torch.allclose(out, ref, atol=1e-5 * float(ref.abs().max()), rtol=0)


def test_axis_weights_partition_of_unity():
    for n_v in (1, 2, 5):
        w = axis_weights_linear(37, n_v, DEV)
        assert torch.allclose(w.sum(0), torch.ones(37), atol=1e-6)
    for n_v in (3, 6):
        w = axis_weights_quadratic(37, n_v, DEV)
        assert torch.allclose(w.sum(0), torch.ones(37), atol=1e-5)


def test_linear_blend_attenuation_formula():
    """Mean of CTFs at d -+ delta/2 = CTF(d) * cos(pi lambda delta k^2 / 2)."""
    optics = _optics(defocus_u=5000.0, defocus_v=5000.0)
    shape = (64, 64)
    d, delta = 5000.0, 150.0
    lo = _ctf_rfft_single(optics, d - delta / 2, 0.0, shape, DEV)
    hi = _ctf_rfft_single(optics, d + delta / 2, 0.0, shape, DEV)
    mid = _ctf_rfft_single(optics, d, 0.0, shape, DEV)
    ky = torch.fft.fftfreq(shape[0], d=optics.pixel_size)[:, None]
    kx = torch.fft.rfftfreq(shape[1], d=optics.pixel_size)[None, :]
    k2 = ky**2 + kx**2
    lam = electron_wavelength_angstrom(optics.voltage)
    pred = mid * torch.cos(math.pi * lam * delta * k2 / 2)
    assert torch.allclose(0.5 * (lo + hi), pred, atol=1e-4)


def test_blend_spacing_helpers():
    limit = max_linear_blend_spacing(300.0, 1.307, attenuation=0.9)
    assert 95.0 < limit < 105.0
    assert abs(linear_blend_attenuation(limit, 0.0, 300.0, 1.307) - 0.9) < 1e-6
    assert linear_blend_attenuation(0.0, 0.0, 300.0, 1.307) == 1.0
