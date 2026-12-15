r"""Spatially varying CTF on the image side, exactly and by FFT.

:func:`~leopard_em.utils.spatial_ctf_realspace.apply_spatial_psf_grid` convolves every
pixel ``p`` with a PSF blended from a vertex grid,

.. math:: \mathrm{out}(p) = \sum_q I(p + q) \sum_{ij} w_{ij}(p) K_{ij}(q),

with ``K_ij`` a ``kernel_size`` crop of ``irfft(CTF_ij)``. The blend weights depend on
the output pixel only, so the sum can be taken outside the convolution:

.. math:: \mathrm{out}(p) = \sum_{ij} w_{ij}(p) \, (K_{ij} \star I)(p).

Each ``K_ij \star I`` (circular correlation over the whole image) is one inverse FFT,
``irfft(rfft(I) * conj(CTF_ij))``. Without the crop this is the real-space result with
an untruncated PSF, at a cost of one inverse FFT per distinct vertex CTF instead of
``kernel_size**2`` multiply-adds per pixel. The crop is what limits the real-space path
at high defocus: a kernel of radius ``R`` keeps only detail coarser than about
``lambda * defocus / R`` (``kernel_size = 129`` at 1.307 A and 4.5 um: ~10 A).

``conj(CTF)`` is the image-side matched filter (Fourier 2DTM correlates the image with
``conj(CTF * W * P)``); it equals the real-space correlation for any CTF, complex ones
(odd aberrations) included, and ``CTF`` itself when the CTF is real.

The blend has its own error: between two vertices ``delta`` apart in defocus a linear
blend of their CTFs is the CTF at the midpoint times ``cos(pi lambda delta k^2 / 2)``.
:func:`linear_blend_attenuation` gives that factor at Nyquist so the vertex grid can be
made fine enough (a vertex costs one inverse FFT here, not a kernel per pixel).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch

from leopard_em.utils.spatial_ctf_realspace import _lagrange_quadratic_weights_1d

if TYPE_CHECKING:
    from collections.abc import Callable


def _axis_positions(
    n_pixels: int, n_vertices: int, device: torch.device
) -> torch.Tensor:
    """Pixel positions in vertex units, as ``apply_spatial_psf_grid`` places them."""
    if n_pixels == 1:
        u = torch.tensor([0.5], device=device, dtype=torch.float32)
    else:
        u = torch.linspace(0.0, 1.0, n_pixels, device=device, dtype=torch.float32)
    return u * max(n_vertices - 1, 1)


def axis_weights_linear(
    n_pixels: int, n_vertices: int, device: torch.device
) -> torch.Tensor:
    """``(n_vertices, n_pixels)`` linear interpolation weights along one axis."""
    if n_vertices == 1:
        return torch.ones(1, n_pixels, device=device, dtype=torch.float32)
    f = _axis_positions(n_pixels, n_vertices, device)
    i = torch.floor(f).long().clamp(0, n_vertices - 2)
    u = f - i.float()
    cols = torch.arange(n_pixels, device=device)
    w = torch.zeros(n_vertices, n_pixels, device=device, dtype=torch.float32)
    w.index_put_((i, cols), 1.0 - u, accumulate=True)
    w.index_put_((i + 1, cols), u, accumulate=True)
    return w


def axis_weights_quadratic(
    n_pixels: int, n_vertices: int, device: torch.device
) -> torch.Tensor:
    """``(n_vertices, n_pixels)`` quadratic Lagrange weights (``n_vertices >= 3``)."""
    if n_vertices < 3:
        raise ValueError("quadratic weights need at least 3 vertices")
    f = _axis_positions(n_pixels, n_vertices, device)
    i0 = torch.floor(f).long().clamp(0, n_vertices - 3)
    s = (f - i0.float()).clamp(0.0, 2.0)
    lw = _lagrange_quadratic_weights_1d(s)  # (n_pixels, 3)
    cols = torch.arange(n_pixels, device=device)
    w = torch.zeros(n_vertices, n_pixels, device=device, dtype=torch.float32)
    for a in range(3):
        w.index_put_((i0 + a, cols), lw[:, a], accumulate=True)
    return w


def blend_axis_weights(
    image_shape: tuple[int, int],
    grid_nx: int,
    grid_ny: int,
    blend: Literal["bilinear", "biquadratic"],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-axis weights ``(wx (nx, W), wy (ny, H))`` of ``apply_spatial_psf_grid``.

    The weight of vertex ``(i, j)`` at pixel ``(r, c)`` is ``wx[i, c] * wy[j, r]``.
    ``biquadratic`` falls back to bilinear on both axes when either has fewer than 3
    vertices, as the real-space path does.
    """
    h, w = image_shape
    if blend == "biquadratic" and grid_nx >= 3 and grid_ny >= 3:
        return (
            axis_weights_quadratic(w, grid_nx, device),
            axis_weights_quadratic(h, grid_ny, device),
        )
    if blend not in ("bilinear", "biquadratic"):
        raise ValueError(f"unknown blend {blend!r}")
    return (
        axis_weights_linear(w, grid_nx, device),
        axis_weights_linear(h, grid_ny, device),
    )


def apply_spatial_ctf_grid_fft(  # pylint: disable=too-many-locals
    image: torch.Tensor,
    vertex_values: torch.Tensor,
    ctf_for_value: Callable[[float], torch.Tensor],
    *,
    blend: Literal["bilinear", "biquadratic"],
    tolerance: float = 1e-3,
) -> torch.Tensor:
    """Image-side spatial CTF: per-pixel blend of full-image CTF-filtered copies.

    Equals ``apply_spatial_psf_grid`` with untruncated PSFs (same vertex placement and
    blend weights, circular boundary).

    Parameters
    ----------
    image : torch.Tensor
        ``(H, W)`` real image.
    vertex_values : torch.Tensor
        ``(nx, ny)`` value that sets each vertex's CTF (defocus in A or phase in
        deg); index ``[i, j]`` is vertex ``i`` along x (columns), ``j`` along y
        (rows).
    ctf_for_value : callable
        ``value -> (H, W // 2 + 1)`` rfft-layout CTF (real or complex) on the
        image grid.
    blend : {"bilinear", "biquadratic"}
        Vertex interpolation, as in ``apply_spatial_psf_grid``.
    tolerance : float
        Vertices whose values differ by less than this share one CTF (and one FFT).

    Returns
    -------
    torch.Tensor
        ``(H, W)`` real image.
    """
    if image.ndim != 2:
        raise ValueError("image must be 2D")
    if vertex_values.ndim != 2:
        raise ValueError("vertex_values must be 2D (nx, ny)")
    h, w = int(image.shape[0]), int(image.shape[1])
    nx, ny = int(vertex_values.shape[0]), int(vertex_values.shape[1])
    device = image.device
    wx, wy = blend_axis_weights((h, w), nx, ny, blend, device)

    # vertices with the same CTF share one inverse FFT: their weights add
    values = vertex_values.detach().to("cpu", torch.float64)
    groups: dict[float, list[tuple[int, int]]] = {}
    keys: list[float] = []
    for i in range(nx):
        for j in range(ny):
            v = float(values[i, j])
            key = next((k for k in keys if abs(k - v) < tolerance), None)
            if key is None:
                keys.append(v)
                key = v
            groups.setdefault(key, []).append((i, j))

    # pylint: disable-next=not-callable
    image_dft = torch.fft.rfft2(image.to(torch.float32))
    out = torch.zeros(h, w, device=device, dtype=torch.float32)
    for value, members in groups.items():
        weight = torch.zeros(h, w, device=device, dtype=torch.float32)
        for i, j in members:
            weight.add_(torch.outer(wy[j], wx[i]))
        if not bool(weight.any()):
            continue
        ctf = ctf_for_value(value).to(device=device)
        filt = ctf.conj() if ctf.is_complex() else ctf
        # pylint: disable-next=not-callable
        filtered = torch.fft.irfft2(image_dft * filt, s=(h, w))
        out.add_(weight * filtered)
    return out


def electron_wavelength_angstrom(voltage_kv: float) -> float:
    """Relativistic electron wavelength (A) at ``voltage_kv``."""
    v = voltage_kv * 1e3
    return 12.2643 / math.sqrt(v * (1.0 + 0.978466e-6 * v))


def linear_blend_attenuation(
    delta_x_angstrom: float,
    delta_y_angstrom: float,
    voltage_kv: float,
    pixel_size_angstrom: float,
) -> float:
    """Worst-case Nyquist transfer kept by a bilinear blend of a linear defocus field.

    Vertices ``delta_x`` / ``delta_y`` apart in defocus along x / y: at the centre of
    a cell the blend is the true CTF times ``cos(a_x) cos(a_y)``, ``a = pi lambda
    delta k^2 / 2``, ``k`` the Nyquist frequency. Values near 1 keep the
    high-resolution signal; 0 means the vertex grid cancels it.
    """
    lam = electron_wavelength_angstrom(voltage_kv)
    k2 = (0.5 / pixel_size_angstrom) ** 2
    return math.cos(math.pi * lam * abs(delta_x_angstrom) * k2 / 2.0) * math.cos(
        math.pi * lam * abs(delta_y_angstrom) * k2 / 2.0
    )


def max_linear_blend_spacing(
    voltage_kv: float, pixel_size_angstrom: float, attenuation: float = 0.9
) -> float:
    """Largest vertex spacing in defocus (A, one axis) for a given blend attenuation.

    The bilinear blend then keeps ``attenuation`` of the CTF transfer at Nyquist
    (e.g. ~100 A at 1.307 A / 300 kV for 0.9).
    """
    lam = electron_wavelength_angstrom(voltage_kv)
    k2 = (0.5 / pixel_size_angstrom) ** 2
    return 2.0 * math.acos(attenuation) / (math.pi * lam * k2)
