"""Per-pixel null mean and variance of a search, for any radial template filter.

A search normalises the correlation at each pixel by its mean and standard deviation
over the hypotheses (orientations x defocus planes). For an image whose phases are
random relative to the template, both follow from pieces per radial frequency bin b:

* **Mean.** The correlation is linear in the template, so the mean over hypotheses is
  the image correlated with the mean projection: mu(x) = mean_d <I(x + .), M_d>, with
  M_d the mean of the normalised projections of defocus plane d.
* **Variance.** For the part of each projection that is not the mean,
  E[CC(x)^2] = sum_b (p_{d,b} - m_{d,b}) L_b(x), where p_{d,b} is the projections'
  mean power per Fourier sample in bin b, m_{d,b} the mean projection's, and
  L_b(x) = sum_y e(y) I_b(x + y)^2 the image's bin-b power around x, weighted by the
  projections' mean energy profile e (which sums to 1). The planes' spread of means
  adds Var_d mu_d(x).

A radial filter h on the template, applied before the search normalises each
projection to unit variance, only rescales these pieces: p_{d,b} -> s_d^2 h_b^2 p_{d,b}
and M_d -> s_d (h * M_d), with s_d(h)^2 = sum_b n_b p_{d,b} / sum_b n_b h_b^2 p_{d,b}.
So they are computed once and recombined for any h, with no new projections.

Two layouts use the same pieces:

* maps over the whole micrograph (:func:`statistics_maps`), in the layout of the
  search's own ``correlation_average`` and ``correlation_variance`` maps;
* single positions, from boxes around them (:func:`local_bin_power`,
  :func:`bin_correlations`, :func:`null_moments`), for scoring known particles. A box
  is multiplied by :meth:`TemplateMoments.window` first, so its power is weighted as
  the search's variance weights the image.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

# pylint: disable=not-callable

KMAX_CORNER = 0.5 * math.sqrt(2.0)  # the corner of a 2D spectrum, cycles / px

ProjectRotationsFn = Callable[[torch.Tensor], torch.Tensor]


def _rfft_frequency(shape: tuple[int, int], device: Any = None) -> torch.Tensor:
    """|k| in cycles / px on an rfft grid of real shape ``shape``."""
    ky = torch.fft.fftfreq(shape[0], device=device, dtype=torch.float64)
    kx = torch.fft.rfftfreq(shape[1], device=device, dtype=torch.float64)
    return torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)


def hermitian_weight(shape: tuple[int, int], device: Any = None) -> torch.Tensor:
    """Weight of each rfft sample in a sum over the full spectrum.

    2 for columns that stand for a +-k pair, 1 for the first column and, for an even
    width, the last; 0 at the origin (the DC term never enters a correlation here).
    """
    weight = torch.full(
        (shape[0], shape[1] // 2 + 1), 2.0, dtype=torch.float64, device=device
    )
    weight[:, 0] = 1.0
    if shape[1] % 2 == 0:
        weight[:, -1] = 1.0
    weight[0, 0] = 0.0
    return weight


@dataclass(frozen=True)
class RadialBins:
    """Radial frequency bins, by their edges in cycles / px.

    Frequencies past the last edge fall in the last bin.

    Attributes
    ----------
    edges : np.ndarray
        Increasing bin edges, cycles / px, shape (n_bins + 1,), starting at 0.
    """

    edges: np.ndarray

    @classmethod
    def uniform_sqrt(cls, n_bins: int = 48, kmax: float = KMAX_CORNER) -> "RadialBins":
        """Bins uniform in sqrt(|k|), out to ``kmax`` (default the corner)."""
        return cls(np.asarray(kmax * np.linspace(0.0, 1.0, n_bins + 1) ** 2))

    @classmethod
    def linear(cls, n_bins: int = 96, kmax: float = KMAX_CORNER) -> "RadialBins":
        """Bins of equal width, out to ``kmax`` (default the corner)."""
        return cls(np.linspace(0.0, kmax, n_bins + 1))

    @property
    def n_bins(self) -> int:
        """Number of bins."""
        return len(self.edges) - 1

    @property
    def centres(self) -> np.ndarray:
        """Bin centres, cycles / px."""
        e = np.asarray(self.edges, float)
        return 0.5 * (e[:-1] + e[1:])

    def index(self, shape: tuple[int, int], device: Any = None) -> torch.Tensor:
        """Bin of each sample of an rfft grid of real shape ``shape``."""
        k = _rfft_frequency(shape, device)
        inner = torch.as_tensor(
            np.asarray(self.edges, float)[1:-1], device=device, dtype=k.dtype
        )
        return torch.bucketize(k.contiguous(), inner, right=True)

    def sum(self, values: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        """Hermitian-weighted sums per bin of real rfft-grid values.

        ``values`` (..., H, W // 2 + 1) for real shape ``shape`` = (H, W); returns
        (..., n_bins) in float64.
        """
        index = self.index(shape, values.device).reshape(-1)
        weighted = (values.double() * hermitian_weight(shape, values.device)).flatten(
            -2
        )
        out = torch.zeros(
            (*weighted.shape[:-1], self.n_bins),
            dtype=torch.float64,
            device=values.device,
        )
        return out.index_add_(-1, index, weighted)

    def counts(self, shape: tuple[int, int], device: Any = None) -> torch.Tensor:
        """Hermitian-weighted number of Fourier samples per bin, shape (n_bins,)."""
        return self.sum(torch.ones(shape[0], shape[1] // 2 + 1, device=device), shape)

    def expand(
        self, values: torch.Tensor | np.ndarray, shape: tuple[int, int]
    ) -> torch.Tensor:
        """Per-bin values (..., n_bins) on an rfft grid, interpolated in |k|.

        Linear between bin centres, constant outside them. Returns
        (..., H, W // 2 + 1) in float64, on the device of ``values``.
        """
        v = torch.as_tensor(values, dtype=torch.float64)
        k = _rfft_frequency(shape, v.device).reshape(-1)
        c = torch.as_tensor(self.centres, dtype=torch.float64, device=v.device)
        hi = torch.searchsorted(c, k).clamp(1, len(c) - 1)
        lo = hi - 1
        t = ((k - c[lo]) / (c[hi] - c[lo])).clamp(0.0, 1.0)
        out = v[..., lo] * (1 - t) + v[..., hi] * t
        return out.reshape(*v.shape[:-1], shape[0], shape[1] // 2 + 1)

    def evaluate(
        self,
        function: Callable[[np.ndarray], np.ndarray],
        pixel_size: float | None = None,
    ) -> np.ndarray:
        """``function`` at the bin centres (in 1/A when ``pixel_size`` is given)."""
        k = self.centres if pixel_size is None else self.centres / pixel_size
        return np.asarray(function(k), float)


def rotational_average(images: torch.Tensor) -> torch.Tensor:
    """Average over half-pixel rings about the centre (h // 2, w // 2).

    ``images`` (..., h, w); returns the same shape. A search over every in-plane angle
    has a rotationally symmetric mean projection, so averaging a sampled mean over
    angle removes most of its sampling noise.
    """
    h, w = images.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=images.device),
        torch.arange(w, device=images.device),
        indexing="ij",
    )
    ring = torch.round(
        2 * torch.sqrt((yy - h // 2).double() ** 2 + (xx - w // 2).double() ** 2)
    ).long()
    ring = ring.reshape(-1)
    n_rings = int(ring.max()) + 1
    flat = images.reshape(-1, h * w).double()
    sums = torch.zeros(
        flat.shape[0], n_rings, dtype=torch.float64, device=images.device
    )
    sums.index_add_(1, ring, flat)
    counts = torch.bincount(ring, minlength=n_rings).clamp_min(1)
    return (sums / counts)[:, ring].reshape(images.shape).to(images.dtype)


def place_centred(images: torch.Tensor, box_shape: tuple[int, int]) -> torch.Tensor:
    """Place centred (h, w) images (centre (h // 2, w // 2)) in a larger box.

    The centre lands on (N // 2, M // 2) of the (N, M) box, zeros elsewhere.
    """
    h, w = images.shape[-2:]
    n, m = box_shape
    if h > n or w > m:
        raise ValueError(f"images {h}x{w} do not fit a {n}x{m} box")
    out = images.new_zeros((*images.shape[:-2], n, m))
    y0, x0 = n // 2 - h // 2, m // 2 - w // 2
    out[..., y0 : y0 + h, x0 : x0 + w] = images
    return out


@dataclass
class TemplateMoments:  # pylint: disable=too-many-instance-attributes
    """The template's per-bin pieces of a search's null moments.

    Attributes
    ----------
    bins : RadialBins
        The radial bins.
    box_shape : tuple[int, int]
        Real-space shape (h, w) of the projections.
    power : torch.Tensor
        Mean power per Fourier sample of the (normalised) projections, per plane and
        bin, shape (planes, n_bins), float64.
    mean_power : torch.Tensor
        The mean projection's power per Fourier sample, shape (planes, n_bins).
    mean_projection : torch.Tensor
        Mean projection per plane, real space, centred, shape (planes, h, w).
    energy : torch.Tensor
        Mean energy profile of the projections over orientations and planes, shape
        (h, w), summing to 1.
    counts : torch.Tensor
        Hermitian-weighted Fourier samples per bin of the (h, w) grid, (n_bins,).
    n_orientations : int
        Orientations averaged.
    """

    bins: RadialBins
    box_shape: tuple[int, int]
    power: torch.Tensor
    mean_power: torch.Tensor
    mean_projection: torch.Tensor
    energy: torch.Tensor
    counts: torch.Tensor
    n_orientations: int

    @property
    def n_planes(self) -> int:
        """Number of defocus planes."""
        return int(self.power.shape[0])

    def _filter(self, h: torch.Tensor | np.ndarray | None) -> torch.Tensor:
        if h is None:
            return torch.ones(
                self.bins.n_bins, dtype=torch.float64, device=self.power.device
            )
        hb = torch.as_tensor(h, dtype=torch.float64, device=self.power.device)
        if hb.shape[-1] != self.bins.n_bins:
            raise ValueError(f"h has {hb.shape[-1]} bins, expected {self.bins.n_bins}")
        return hb

    def scale(self, h: torch.Tensor | np.ndarray | None = None) -> torch.Tensor:
        """Per plane, the factor s_d(h) keeping filtered projections at unit variance.

        Relative to the unfiltered projections; shape (planes,). Differentiable in h.
        """
        hb = self._filter(h)
        weight = self.counts * self.power
        return torch.sqrt(weight.sum(-1) / (weight * hb**2).sum(-1))

    def variance_weights(
        self, h: torch.Tensor | np.ndarray | None = None
    ) -> torch.Tensor:
        """s_d^2 h_b^2 (p_{d,b} - m_{d,b}): the weight of L_b in the variance.

        Shape (planes, n_bins). Differentiable in h.
        """
        hb = self._filter(h)
        s2 = self.scale(hb) ** 2
        return s2[:, None] * hb**2 * (self.power - self.mean_power)

    def window(self, box_shape: tuple[int, int]) -> torch.Tensor:
        """The square root of the energy profile, centred in a box, mean square 1.

        Multiply a box around a position by this before :func:`local_bin_power`, so
        its power is weighted where the projections have energy, as the search's
        per-pixel variance weights the image.
        """
        placed = place_centred(self.energy.double(), box_shape)
        return torch.sqrt(placed / placed.mean())

    def mean_projection_dft(
        self,
        box_shape: tuple[int, int],
        h: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        """RFFT of the (filtered, rescaled) mean projections centred in a box.

        Shape (planes, N, M // 2 + 1), DC removed. Without ``h`` the unfiltered mean.
        """
        dft = torch.fft.rfftn(
            place_centred(self.mean_projection.double(), box_shape), dim=(-2, -1)
        )
        dft[..., 0, 0] = 0
        if h is not None:
            hb = self._filter(h)
            dft = dft * self.bins.expand(hb, box_shape) * self.scale(hb)[:, None, None]
        return dft

    def to(self, device: torch.device | str) -> "TemplateMoments":
        """A copy on ``device``."""
        return TemplateMoments(
            bins=self.bins,
            box_shape=self.box_shape,
            power=self.power.to(device),
            mean_power=self.mean_power.to(device),
            mean_projection=self.mean_projection.to(device),
            energy=self.energy.to(device),
            counts=self.counts.to(device),
            n_orientations=self.n_orientations,
        )


def template_moments(
    project: ProjectRotationsFn,
    rotation_batches: Iterable[torch.Tensor],
    bins: RadialBins | None = None,
    rotational_mean: bool = True,
) -> TemplateMoments:
    """The template's per-bin pieces, from batches of sampled orientations.

    Parameters
    ----------
    project : ProjectRotationsFn
        Maps rotation matrices (n, 3, 3) to the search's normalised, filtered real-space
        projections (planes, n, h, w), centred (as
        :func:`~leopard_em.backend.cross_correlation.project_filtered_templates` then
        :func:`~leopard_em.backend.utils.normalize_template_projection`).
    rotation_batches : Iterable[torch.Tensor]
        Batches of rotation matrices sampled from the search's orientations. Tens to
        hundreds suffice: the mean projection is averaged over rings, and the powers
        are smooth in |k|.
    bins : RadialBins | None
        Radial bins. Default :meth:`RadialBins.uniform_sqrt` (48 bins).
    rotational_mean : bool
        Average the mean projection over rings (for a search over every in-plane
        angle). Default True.

    Returns
    -------
    TemplateMoments
    """
    bins = RadialBins.uniform_sqrt() if bins is None else bins
    mean_sum = energy_sum = power_sum = None
    n = 0
    box: tuple[int, int] = (0, 0)
    for rotations in rotation_batches:
        p = project(rotations).double()  # (planes, n, h, w)
        box = (int(p.shape[-2]), int(p.shape[-1]))
        dft = torch.fft.rfftn(p, dim=(-2, -1))
        power = bins.sum(dft.abs() ** 2, box).sum(1)  # (planes, n_bins)
        mean_sum = p.sum(1) if mean_sum is None else mean_sum + p.sum(1)
        energy = (p**2).sum((0, 1))
        energy_sum = energy if energy_sum is None else energy_sum + energy
        power_sum = power if power_sum is None else power_sum + power
        n += int(p.shape[1])
    if mean_sum is None or energy_sum is None or power_sum is None or n < 2:
        raise ValueError("Need at least two sampled orientations.")
    counts = bins.counts(box, mean_sum.device)
    mean_projection = mean_sum / n
    if rotational_mean:
        mean_projection = rotational_average(mean_projection)
    mean_dft = torch.fft.rfftn(mean_projection, dim=(-2, -1))
    safe = counts.clamp_min(1.0)
    return TemplateMoments(
        bins=bins,
        box_shape=box,
        power=power_sum / n / safe,
        mean_power=bins.sum(mean_dft.abs() ** 2, box) / safe,
        mean_projection=mean_projection.float(),
        energy=(energy_sum / energy_sum.sum()).float(),
        counts=counts,
        n_orientations=n,
    )


# --------------------------------------------------------------------------- #
# Ring profiles of the central slices: moments for any 2D filter
# --------------------------------------------------------------------------- #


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


# --------------------------------------------------------------------------- #
# Maps over a micrograph
# --------------------------------------------------------------------------- #


def _valid(
    map_: torch.Tensor, image_shape: tuple[int, int], box: tuple[int, int]
) -> torch.Tensor:
    """The positions where the whole box lies inside the image (the search's maps)."""
    return map_[..., : image_shape[0] - box[0] + 1, : image_shape[1] - box[1] + 1]


def bin_power_maps(
    image_dft: torch.Tensor, image_shape: tuple[int, int], moments: TemplateMoments
) -> torch.Tensor:
    """L_b(x): the image's bin-b power around each position, weighted by the energy.

    Parameters
    ----------
    image_dft : torch.Tensor
        RFFT of the searched (preprocessed) image, shape (H, W // 2 + 1).
    image_shape : tuple[int, int]
        Real-space shape (H, W).
    moments : TemplateMoments
        The template's pieces (for the energy profile and the bins).

    Returns
    -------
    torch.Tensor
        (n_bins, H - h + 1, W - w + 1), float32, on the device of ``image_dft``, in the
        layout of the search's maps (position = the projection box's corner).
    """
    device = image_dft.device
    index = moments.bins.index(image_shape, device)
    energy = torch.fft.rfftn(moments.energy.to(device).double(), s=image_shape).conj()
    out = []
    for b in range(moments.bins.n_bins):
        mask = index == b
        if not bool(mask.any()):
            out.append(
                torch.zeros(
                    image_shape[0] - moments.box_shape[0] + 1,
                    image_shape[1] - moments.box_shape[1] + 1,
                    device=device,
                )
            )
            continue
        band = torch.fft.irfftn(image_dft * mask, s=image_shape).double()
        local = torch.fft.irfftn(torch.fft.rfftn(band * band) * energy, s=image_shape)
        out.append(_valid(local, image_shape, moments.box_shape).float())
    return torch.stack(out)


def mean_maps(
    image_dft: torch.Tensor,
    image_shape: tuple[int, int],
    moments: TemplateMoments,
    h: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """Per plane, the image correlated with the (filtered) mean projection.

    Returns (planes, H - h + 1, W - w + 1) float64 on the device of ``image_dft``.
    """
    device = image_dft.device
    m = torch.fft.rfftn(moments.mean_projection.to(device).double(), s=image_shape)
    m[..., 0, 0] = 0
    if h is not None:
        hb = torch.as_tensor(h, dtype=torch.float64, device=device)
        m = (
            m
            * moments.bins.expand(hb, image_shape)
            * moments.to(device).scale(hb)[:, None, None]
        )
    corr = torch.fft.irfftn(image_dft.to(torch.complex128) * m.conj(), s=image_shape)
    return _valid(corr, image_shape, moments.box_shape)


def statistics_maps(
    image_dft: torch.Tensor,
    image_shape: tuple[int, int],
    moments: TemplateMoments,
    h: torch.Tensor | np.ndarray | None = None,
    power_maps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted per-pixel mean and standard deviation of a search's correlations.

    In the layout of the search's ``correlation_average`` and ``correlation_variance``
    maps (the latter is a standard deviation in Leopard-EM).

    Parameters
    ----------
    image_dft : torch.Tensor
        RFFT of the searched (preprocessed) image, shape (H, W // 2 + 1).
    image_shape : tuple[int, int]
        Real-space shape (H, W).
    moments : TemplateMoments
        The template's pieces.
    h : torch.Tensor | np.ndarray | None
        A radial filter on the template, per bin; None for the template as projected.
    power_maps : torch.Tensor | None
        :func:`bin_power_maps`, to reuse for several filters. Computed one bin at a
        time if not given.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Mean and standard deviation maps, float32, on the device of ``image_dft``.
    """
    device = image_dft.device
    tm = moments.to(device)
    per_plane = mean_maps(image_dft, image_shape, tm, h)
    mean = per_plane.mean(0)
    variance = (per_plane**2).mean(0) - mean**2
    coefficient = tm.variance_weights(h).mean(0)  # (n_bins,)
    if power_maps is None:
        index = tm.bins.index(image_shape, device)
        energy = torch.fft.rfftn(tm.energy.double(), s=image_shape).conj()
        for b in range(tm.bins.n_bins):
            mask = index == b
            if float(coefficient[b]) == 0.0 or not bool(mask.any()):
                continue
            band = torch.fft.irfftn(image_dft * mask, s=image_shape).double()
            local = torch.fft.irfftn(
                torch.fft.rfftn(band * band) * energy, s=image_shape
            )
            variance = variance + coefficient[b] * _valid(
                local, image_shape, tm.box_shape
            )
    else:
        variance = variance + torch.einsum(
            "b,bhw->hw", coefficient, power_maps.to(device).double()
        )
    return mean.float(), variance.clamp_min(0).sqrt().float()


# --------------------------------------------------------------------------- #
# Single positions, from boxes around them
# --------------------------------------------------------------------------- #


def local_bin_power(
    boxes_dft: torch.Tensor, box_shape: tuple[int, int], bins: RadialBins
) -> torch.Tensor:
    """L_b at the centre of each box: its bin-b power per pixel.

    ``boxes_dft`` (..., N, M // 2 + 1) is the RFFT of boxes already multiplied by
    :meth:`TemplateMoments.window` (or by 1, to weight the box evenly). Returns
    (..., n_bins) float64: sum_{k in b} |F(k)|^2 / (N M)^2.
    """
    norm = float(box_shape[0] * box_shape[1]) ** 2
    return bins.sum(boxes_dft.abs() ** 2, box_shape) / norm


class _SortedSamples:  # pylint: disable=too-few-public-methods
    """The rfft samples of a grid, ordered by bin, with their weights."""

    def __init__(self, bins: RadialBins, shape: tuple[int, int], device: Any) -> None:
        index = bins.index(shape, device).reshape(-1)
        self.order = torch.argsort(index, stable=True)
        counts = torch.bincount(index, minlength=bins.n_bins)[: bins.n_bins].cpu()
        bounds = [0, *torch.cumsum(counts, 0).tolist()]
        self.segments = [
            (b, bounds[b], bounds[b + 1])
            for b in range(bins.n_bins)
            if bounds[b + 1] > bounds[b]
        ]
        self.weight = hermitian_weight(shape, device).reshape(-1)[self.order]
        ky = torch.fft.fftfreq(shape[0], device=device, dtype=torch.float64)
        kx = torch.fft.rfftfreq(shape[1], device=device, dtype=torch.float64)
        self.ky = ky[:, None].expand(shape[0], kx.numel()).reshape(-1)[self.order]
        self.kx = kx[None, :].expand(shape[0], kx.numel()).reshape(-1)[self.order]
        self.n_bins = bins.n_bins
        self._phases: dict[tuple[tuple[int, int], ...], torch.Tensor] = {}

    def take(self, dft: torch.Tensor) -> torch.Tensor:
        """The samples of (..., H, W // 2 + 1) grids, in bin order: (..., samples)."""
        return dft.flatten(-2)[..., self.order]

    def phase(self, shifts: torch.Tensor) -> torch.Tensor:
        """exp(2 pi i k.s) for shifts (S, 2) in pixels: (samples, S), cached."""
        key = tuple(
            (round(float(a), 6), round(float(b), 6)) for a, b in shifts.tolist()
        )
        if key not in self._phases:
            if len(self._phases) >= 4:
                self._phases.clear()
            s = shifts.to(device=self.ky.device, dtype=torch.float64)
            self._phases[key] = torch.exp(
                2j
                * math.pi
                * (self.ky[:, None] * s[None, :, 0] + self.kx[:, None] * s[None, :, 1])
            )
        return self._phases[key]


_SORTED_CACHE: dict[tuple[Any, ...], _SortedSamples] = {}


def _sorted_samples(
    bins: RadialBins, shape: tuple[int, int], device: Any
) -> _SortedSamples:
    """A cached :class:`_SortedSamples` (per bins, grid shape and device)."""
    key = (tuple(np.asarray(bins.edges, float).tolist()), tuple(shape), str(device))
    if key not in _SORTED_CACHE:
        if len(_SORTED_CACHE) >= 8:
            _SORTED_CACHE.clear()
        _SORTED_CACHE[key] = _SortedSamples(bins, shape, device)
    return _SORTED_CACHE[key]


def local_bin_cross_power(
    boxes_dft: torch.Tensor, box_shape: tuple[int, int], bins: RadialBins
) -> torch.Tensor:
    """Cross-power per bin between frames of the same box: S_b(f, g) / (N M)^2.

    ``boxes_dft`` (..., frames, N, M // 2 + 1); returns (..., n_bins, frames, frames)
    float64. Its diagonal is :func:`local_bin_power` of each frame.
    """
    sorted_ = _sorted_samples(bins, box_shape, boxes_dft.device)
    x = sorted_.take(boxes_dft) * torch.sqrt(sorted_.weight)
    nf = boxes_dft.shape[-3]
    out = torch.zeros(
        (*boxes_dft.shape[:-3], bins.n_bins, nf, nf),
        dtype=torch.float64,
        device=boxes_dft.device,
    )
    for b, lo, hi in sorted_.segments:
        seg = x[..., lo:hi].to(torch.complex128)
        out[..., b, :, :] = (seg @ seg.conj().transpose(-2, -1)).real
    return out / float(box_shape[0] * box_shape[1]) ** 2


def shift_offsets(radius: int) -> torch.Tensor:
    """Integer (dy, dx) shifts within ``radius`` pixels, row-major, shape (S, 2)."""
    r = torch.arange(-radius, radius + 1)
    dy, dx = torch.meshgrid(r, r, indexing="ij")
    return torch.stack([dy.reshape(-1), dx.reshape(-1)], -1)


def bin_correlations(
    boxes_dft: torch.Tensor,
    templates_dft: torch.Tensor,
    box_shape: tuple[int, int],
    bins: RadialBins,
    shifts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Correlation of each box with each template, split by bin, at small shifts.

    c_b(s) = sum_{k in b} Re(X(k) conj(T(k)) exp(2 pi i k.s)) / (N M), so that
    sum_b c_b(s) = sum_y T(y) X(y + s) (circular). Box and template are both laid out
    with the position of interest at the same pixel (for example both centred).

    Parameters
    ----------
    boxes_dft : torch.Tensor
        RFFT of the boxes, (..., N, M // 2 + 1).
    templates_dft : torch.Tensor
        RFFT of the templates, broadcastable against ``boxes_dft``.
    box_shape : tuple[int, int]
        Real-space shape (N, M).
    bins : RadialBins
        Radial bins.
    shifts : torch.Tensor | None
        (S, 2) (dy, dx) shifts in pixels, default only (0, 0). Non-integer shifts
        are Fourier (band-limited) interpolations.

    Returns
    -------
    torch.Tensor
        (..., n_bins, S) float64.
    """
    device = boxes_dft.device
    sorted_ = _sorted_samples(bins, box_shape, device)
    product = sorted_.take(boxes_dft * templates_dft.conj()).to(torch.complex128)
    product = product * sorted_.weight
    if shifts is None:
        shifts = torch.zeros(1, 2, dtype=torch.long)
    phase = sorted_.phase(shifts)  # (samples, S)
    out = torch.zeros(
        (*product.shape[:-1], bins.n_bins, phase.shape[1]),
        dtype=torch.float64,
        device=device,
    )
    for b, lo, hi in sorted_.segments:
        out[..., b, :] = (product[..., lo:hi] @ phase[lo:hi]).real
    return out / float(box_shape[0] * box_shape[1])


@dataclass
class NullMoments:
    """Null mean and variance of the correlation at given positions.

    Attributes
    ----------
    mean : torch.Tensor
        Mean over the search's hypotheses.
    variance : torch.Tensor
        Variance over the search's hypotheses.
    """

    mean: torch.Tensor
    variance: torch.Tensor

    @property
    def std(self) -> torch.Tensor:
        """Standard deviation."""
        return self.variance.clamp_min(0).sqrt()


def mean_pieces(
    boxes_dft: torch.Tensor, moments: TemplateMoments, box_shape: tuple[int, int]
) -> torch.Tensor:
    """Per plane and bin, each box's correlation with the mean projection at its centre.

    ``boxes_dft`` (..., N, M // 2 + 1) is the RFFT of the plain (unwindowed) boxes,
    centred on the positions. Returns (..., planes, n_bins) float64.
    """
    m = moments.to(boxes_dft.device).mean_projection_dft(box_shape)  # (planes, ...)
    return bin_correlations(
        boxes_dft[..., None, :, :], m, box_shape, moments.bins
    ).squeeze(-1)


def null_moments(
    moments: TemplateMoments,
    local_power: torch.Tensor,
    mean_bins: torch.Tensor,
    h: torch.Tensor | np.ndarray | None = None,
) -> NullMoments:
    """Null mean and variance at positions, for a radial template filter h.

    Parameters
    ----------
    moments : TemplateMoments
        The template's pieces.
    local_power : torch.Tensor
        :func:`local_bin_power` of the windowed boxes, (..., n_bins).
    mean_bins : torch.Tensor
        :func:`mean_pieces` of the plain boxes, (..., planes, n_bins).
    h : torch.Tensor | np.ndarray | None
        Radial filter per bin; None for the template as projected. Differentiable.

    Returns
    -------
    NullMoments
        On the scale of unit-variance projections, as the search's.
    """
    tm = moments.to(local_power.device)
    hb = tm._filter(h)  # pylint: disable=protected-access
    per_plane = tm.scale(hb) * (mean_bins * hb).sum(-1)  # (..., planes)
    mean = per_plane.mean(-1)
    variance = (local_power * tm.variance_weights(hb).mean(0)).sum(-1)
    variance = variance + (per_plane**2).mean(-1) - mean**2
    return NullMoments(mean=mean, variance=variance)


def projection_scale(
    projection_bin_power: torch.Tensor, h: torch.Tensor | np.ndarray | None = None
) -> torch.Tensor:
    """The factor that keeps one projection at unit variance under a filter h.

    ``projection_bin_power`` (..., n_bins): :func:`local_bin_power` (or any per-bin
    power) of the projection as normalised by the search. Differentiable in h.
    """
    if h is None:
        return torch.ones(
            projection_bin_power.shape[:-1],
            dtype=torch.float64,
            device=projection_bin_power.device,
        )
    hb = torch.as_tensor(h, dtype=torch.float64, device=projection_bin_power.device)
    return torch.sqrt(
        projection_bin_power.sum(-1) / (projection_bin_power * hb**2).sum(-1)
    )
