"""Ring profiles of a template's central slices: null moments for any 2D filter.

Over uniform orientations, the mean central slice and the slices' mean power depend
only on |k|. Kept per half-sample ring before any 2D filter (:class:`SliceRings`),
they give the :class:`.moments.TemplateMoments` for any filters (a CTF per defocus
plane, or each particle's own) with no new projections.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

from .moments import (
    RadialBins,
    TemplateMoments,
    _rfft_frequency,
    hermitian_weight,
    rotational_average,
)

# pylint: disable=not-callable


def central_slices(
    template_dft: torch.Tensor,
    rotations: torch.Tensor,
    mag_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """The template's central slices, (n, t, t // 2 + 1), in the plain rfft layout.

    As the search takes them (with the magnification matrix, if any), before the DC
    removal, contrast flip and filters of :func:`filtered_projections`.
    """
    # pylint: disable=import-outside-toplevel
    from torch_fourier_slice import extract_central_slices_rfft_3d, transform_slice_2d

    fs = extract_central_slices_rfft_3d(
        volume_rfft=template_dft, rotation_matrices=rotations
    )
    if mag_matrix is not None:
        fs = transform_slice_2d(
            projection_image_dfts=fs,
            rfft_shape=(template_dft.shape[1], template_dft.shape[2]),
            stack_shape=(rotations.shape[0],),
            transform_matrix=mag_matrix,
        )
    return torch.fft.ifftshift(fs, dim=(-2,))


def filtered_projections(slices: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """Central slices to the search's real-space projections, before normalisation.

    DC removed, contrast inverted, times the filters (CTF x whitening, broadcast);
    real space, centred, with the mean of the edge pixels subtracted.
    """
    fs = slices.clone()
    fs[..., 0, 0] = 0
    proj = torch.fft.ifftshift(
        torch.fft.irfftn(-fs * filters, dim=(-2, -1)), dim=(-2, -1)
    )
    top, bottom = proj[..., 0, :], proj[..., -1, :]
    left, right = proj[..., 1:-1, 0], proj[..., 1:-1, -1]
    edge_mean = torch.cat([top, bottom, left, right], -1).mean(-1)
    return proj - edge_mean[..., None, None]


def _half_sample_rings(t: int, device: Any) -> torch.Tensor:
    """Half-sample ring index of every sample of a (t, t // 2 + 1) rfft grid."""
    return torch.round(_rfft_frequency((t, t), device) * t * 2).long()


@dataclass
class SliceRings:
    """Ring profiles of the template's central slices over uniform orientations.

    Over uniform orientations, the mean central slice and the slices' mean power
    depend only on |k|, so they are kept per half-sample ring, before any 2D filter.
    :meth:`moments` then gives the :class:`TemplateMoments` for any filters (CTF x
    whitening per defocus plane) with no new projections, as long as the filters are
    applied to the slices (not to the volume).

    Attributes
    ----------
    box_size : int
        Size t of the (square) projections.
    ring_mean : torch.Tensor
        Mean slice (real part) per ring, (n_rings,).
    ring_power : torch.Tensor
        Mean |slice|^2 per ring, (n_rings,).
    energy : torch.Tensor
        Rotationally averaged energy profile of the projections for a representative
        filter, (t, t), summing to 1.
    energy_correction : float
        The projections' mean real-space energy over its Fourier estimate, for the
        representative filter (the edge-mean removal adds energy the slice power
        does not see).
    n_orientations : int
        Orientations averaged.
    """

    box_size: int
    ring_mean: torch.Tensor
    ring_power: torch.Tensor
    energy: torch.Tensor
    energy_correction: float
    n_orientations: int

    def moments(
        self,
        filters: torch.Tensor,
        bins: RadialBins | None = None,
        norm: float = 1.0,
    ) -> TemplateMoments:
        """The template's per-bin null pieces under 2D filters.

        Parameters
        ----------
        filters : torch.Tensor
            (planes, t, t // 2 + 1) or (t, t // 2 + 1) filters on the slices.
        bins : RadialBins | None
            Radial bins. Default :meth:`RadialBins.uniform_sqrt` (48 bins).
        norm : float
            Energy (sum of squares) each projection is normalised to. 1 by default;
            H * W for a Leopard-EM search on an H x W image.

        Returns
        -------
        TemplateMoments
        """
        bins = RadialBins.uniform_sqrt() if bins is None else bins
        filt = filters if filters.ndim == 3 else filters[None]
        dev = filt.device
        t = self.box_size
        shape = (t, t)
        ring = _half_sample_rings(t, dev)
        power_grid = self.ring_power.to(dev).double()[ring] * filt.abs().double() ** 2
        fourier_energy = (power_grid * hermitian_weight(shape, dev)).sum(
            (-2, -1)
        ) / t**2
        scale2 = norm / (fourier_energy * self.energy_correction).clamp_min(1e-300)
        counts = bins.counts(shape, dev)
        safe = counts.clamp_min(1.0)
        mean_slice = self.ring_mean.to(dev).double()[ring].to(torch.complex128)
        mean_projection = filtered_projections(mean_slice, filt.to(torch.complex128))
        mean_projection = mean_projection * scale2.sqrt()[:, None, None]
        mean_dft = torch.fft.rfftn(mean_projection, dim=(-2, -1))
        return TemplateMoments(
            bins=bins,
            box_shape=shape,
            power=bins.sum(power_grid, shape) * scale2[:, None] / safe,
            mean_power=bins.sum(mean_dft.abs() ** 2, shape) / safe,
            mean_projection=mean_projection.float(),
            energy=self.energy.to(dev).float(),
            counts=counts,
            n_orientations=self.n_orientations,
        )


def slice_rings(
    slices: Callable[[torch.Tensor], torch.Tensor],
    rotation_batches: Iterable[torch.Tensor],
    energy_filter: torch.Tensor | None = None,
) -> SliceRings:
    """Ring profiles of the central slices, from batches of sampled orientations.

    Parameters
    ----------
    slices : Callable[[torch.Tensor], torch.Tensor]
        Maps rotation matrices (n, 3, 3) to central slices (n, t, t // 2 + 1) in the
        plain rfft layout (:func:`central_slices`).
    rotation_batches : Iterable[torch.Tensor]
        Batches of uniformly random rotation matrices.
    energy_filter : torch.Tensor | None
        A representative 2D filter (t, t // 2 + 1) for the energy profile and the
        energy correction; None for a uniform profile and no correction.

    Returns
    -------
    SliceRings
    """
    mean = power = energy = None
    n = 0
    t = 0
    ring = ring_flat = None
    for rotations in rotation_batches:
        fs = slices(rotations)
        if ring is None:
            t = int(fs.shape[-2])
            ring = _half_sample_rings(t, fs.device)
            ring_flat = ring.reshape(-1)
            n_rings = int(ring.max()) + 1
            mean = torch.zeros(n_rings, dtype=torch.float64, device=fs.device)
            power = torch.zeros_like(mean)
            energy = torch.zeros(t, t, dtype=torch.float64, device=fs.device)
        assert ring_flat is not None and mean is not None and power is not None
        assert energy is not None
        mean.index_add_(0, ring_flat, fs.real.double().sum(0).reshape(-1))
        power.index_add_(0, ring_flat, (fs.abs().double() ** 2).sum(0).reshape(-1))
        if energy_filter is not None:
            energy += (filtered_projections(fs, energy_filter).double() ** 2).sum(0)
        n += int(fs.shape[0])
    if ring is None or mean is None or power is None or energy is None or n < 2:
        raise ValueError("Need at least two sampled orientations.")
    count = torch.bincount(ring.reshape(-1), minlength=mean.numel()).double()
    count = count.clamp_min(1.0)
    mean = mean / (count * n)
    power = power / (count * n)
    correction = 1.0
    if energy_filter is None:
        profile = torch.ones(t, t, dtype=torch.float64, device=mean.device)
    else:
        grid = power[ring] * energy_filter.abs().double() ** 2
        fourier = float((grid * hermitian_weight((t, t), mean.device)).sum()) / t**2
        correction = float(energy.sum()) / n / max(fourier, 1e-300)
        profile = rotational_average(energy)
    return SliceRings(
        box_size=t,
        ring_mean=mean,
        ring_power=power,
        energy=(profile / profile.sum()).float(),
        energy_correction=correction,
        n_orientations=n,
    )


def random_slice_rings(
    template_dft: torch.Tensor,
    n_orientations: int = 256,
    mag_matrix: torch.Tensor | None = None,
    energy_filter: torch.Tensor | None = None,
    seed: int = 0,
    batch_size: int = 16,
) -> SliceRings:
    """:func:`slice_rings` of a template over uniformly random orientations.

    Parameters
    ----------
    template_dft : torch.Tensor
        The search's template RFFT (as in Leopard-EM's backend kwargs), on the device
        to compute on.
    n_orientations : int
        Random orientations. Default 256.
    mag_matrix : torch.Tensor | None
        Anisotropic magnification matrix (2, 2), if any.
    energy_filter : torch.Tensor | None
        A representative 2D filter for the energy profile (see :func:`slice_rings`).
    seed : int
        Seed of the orientations. Default 0.
    batch_size : int
        Orientations per batch. Default 16.

    Returns
    -------
    SliceRings
    """
    # pylint: disable=import-outside-toplevel
    import roma

    device = template_dft.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    quaternions = torch.randn(n_orientations, 4, generator=gen, dtype=torch.float64)
    quaternions = quaternions / quaternions.norm(dim=-1, keepdim=True)  # uniform
    rotations = roma.unitquat_to_rotmat(quaternions).float()
    mag = None if mag_matrix is None else mag_matrix.to(device)

    def batches() -> Iterable[torch.Tensor]:
        for i in range(0, n_orientations, batch_size):
            yield rotations[i : i + batch_size].to(device)

    return slice_rings(
        lambda r: central_slices(template_dft, r, mag), batches(), energy_filter
    )
