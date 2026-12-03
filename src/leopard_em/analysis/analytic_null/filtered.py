"""The analytic null threshold, re-evaluated for a radial template filter.

Every field quantity the lattice model (:mod:`.lattice`) uses is a ratio of
power-weighted inner products of mean-removed projections,
<a, b> = sum_k W(k) Re(a(k) conj b(k)) (:class:`.field.PowerWeighting`). A radial
filter h on the template multiplies every projection, and the mean projection, by
h(|k|), so per radial bin b each inner product scales by h_b^2:
<h a, h b> = sum_b h_b^2 <a, b>_b. Rescaling each projection back to unit variance
cancels in the correlations. Keeping the inner products per bin
(:func:`estimate_mean_template_bins`, :func:`estimate_kappa_bins`,
:func:`sample_lattice_bins`) therefore lets the prediction be re-evaluated for any h
(:class:`FilteredNull`) without new projections, in milliseconds.

Without a filter, :meth:`FilteredNull.predict` gives what
:func:`.match_template.predict_match_template_null` gives from the same samples.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .field import LatticeSamples, NeighbourFn, PowerWeighting, ProjectFn
from .lattice import AnalyticNullPrediction, predict_null_rate
from .moments import RadialBins


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().double().numpy()


@dataclass
class MeanTemplateBins:
    """Per-bin pieces of :class:`.field.MeanTemplate`.

    Attributes
    ----------
    mean : torch.Tensor
        Mean projection M on the lag grid (unfiltered).
    power : np.ndarray
        Summed squared norms of the projections per bin, (n_bins,).
    mean_power : np.ndarray
        ||M||^2 per bin, (n_bins,).
    group_power : np.ndarray
        Summed squared norms of the per-orientation plane means, per bin, (n_bins,).
    n_samples : int
        Projections (orientations x planes) averaged.
    n_orientations : int
        Orientations averaged.
    """

    mean: torch.Tensor
    power: np.ndarray
    mean_power: np.ndarray
    group_power: np.ndarray
    n_samples: int
    n_orientations: int

    def rho_bar(self, weight: np.ndarray) -> float:
        """Mean-template share of the projections' power, for bin weights h_b^2."""
        o = self.n_orientations
        m2 = float(self.mean_power @ weight)
        group = float(self.group_power @ weight)
        unbiased = (o * m2 - group / o) / (o - 1)
        return unbiased / (float(self.power @ weight) / self.n_samples)


def estimate_mean_template_bins(  # pylint: disable=duplicate-code
    project: ProjectFn,
    weighting: PowerWeighting,
    batches: Iterable[Any],
    index: torch.Tensor,
    n_bins: int,
) -> MeanTemplateBins:
    """:func:`.field.estimate_mean_template`, keeping the norms per bin.

    ``index`` is the bin of each lag-grid sample (:meth:`PowerWeighting.bin_index`).
    """
    total = None
    power = torch.zeros(n_bins, dtype=torch.float64)
    group_power = torch.zeros(n_bins, dtype=torch.float64)
    n = 0
    n_planes = 1
    for batch in batches:
        q = project(batch)
        n_planes = int(q.shape[0])
        s = q.sum(dim=(0, 1))
        total = s if total is None else total + s
        power += weighting.inner_bins(q, q, index, n_bins).sum(dim=(0, 1)).cpu()
        group = q.mean(dim=0)
        group_power += weighting.inner_bins(group, group, index, n_bins).sum(0).cpu()
        n += int(q.shape[0] * q.shape[1])
    if total is None or n == 0:
        raise ValueError("No samples for the mean template.")
    orientations = n // n_planes
    if orientations < 2:
        raise ValueError("Need at least two sampled orientations.")
    mean = total / n
    return MeanTemplateBins(
        mean=mean,
        power=_np(power),
        mean_power=_np(weighting.inner_bins(mean, mean, index, n_bins)),
        group_power=_np(group_power),
        n_samples=n,
        n_orientations=orientations,
    )


@dataclass
class KappaBins:
    """Per-bin inner products of random pairs of search points (:func:`estimate_kappa`).

    Attributes
    ----------
    cov : np.ndarray
        (pairs, n_a, n_b, n_bins) cross inner products.
    var_a, var_b : np.ndarray
        (pairs, n_a, n_bins) and (pairs, n_b, n_bins) squared norms.
    """

    cov: np.ndarray
    var_a: np.ndarray
    var_b: np.ndarray

    def kappa(self, weight: np.ndarray) -> tuple[float, float]:
        """The kappa and its standard error over the pairs, for bin weights h_b^2."""
        cov = self.cov @ weight
        va = self.var_a @ weight
        vb = self.var_b @ weight
        corr = cov / np.sqrt(va[:, :, None] * vb[:, None, :])
        values = (corr**2).mean(axis=(1, 2))
        if values.size < 2:
            raise ValueError("Need at least two pairs of batches for kappa.")
        return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))


def estimate_kappa_bins(
    project: ProjectFn,
    weighting: PowerWeighting,
    mean: torch.Tensor,
    pairs: Iterable[tuple[Any, Any]],
    index: torch.Tensor,
    n_bins: int,
) -> KappaBins:
    """:func:`.field.estimate_kappa`, keeping the inner products per bin."""
    covs, vas, vbs = [], [], []
    for first, second in pairs:
        qa = (project(first) - mean).reshape(-1, *mean.shape)
        qb = (project(second) - mean).reshape(-1, *mean.shape)
        vas.append(_np(weighting.inner_bins(qa, qa, index, n_bins)).astype(np.float32))
        vbs.append(_np(weighting.inner_bins(qb, qb, index, n_bins)).astype(np.float32))
        cov = torch.stack(
            [
                weighting.inner_bins(qa[i : i + 1], qb, index, n_bins)
                for i in range(len(qa))
            ]
        )  # (n_a, n_b, n_bins)
        covs.append(_np(cov).astype(np.float32))
    return KappaBins(cov=np.stack(covs), var_a=np.stack(vas), var_b=np.stack(vbs))


@dataclass
class _AxisBins:
    cov: list[np.ndarray] = field(default_factory=list)  # (n, planes, 4, n_bins)
    var: list[np.ndarray] = field(default_factory=list)  # (n, planes, 4, n_bins)
    valid_plus: list[np.ndarray] = field(default_factory=list)  # (n,)
    valid_minus: list[np.ndarray] = field(default_factory=list)  # (n,)


@dataclass
class LatticeBins:
    """Per-bin pieces of :class:`.field.LatticeSamples`.

    Attributes
    ----------
    variance : np.ndarray
        Field variance per sampled point, plane and bin, (k, planes, n_bins).
    shifts : dict[str, np.ndarray]
        "x", "y": covariance with the field one and two pixels away, per bin,
        (k, planes, 2, n_bins).
    axes : dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        Per orientation axis: covariance with the +1, -1, +2, -2 step neighbours and
        those neighbours' variances, (k, planes, 4, n_bins) each, and whether the +1
        and -1 neighbours are in range, (k,) each.
    planes : np.ndarray | None
        Covariance between the planes of each point, (k, planes, planes, n_bins).
    """

    variance: np.ndarray
    shifts: dict[str, np.ndarray]
    axes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    planes: np.ndarray | None

    def samples(self, weight: np.ndarray) -> LatticeSamples:
        """The lattice correlations for bin weights h_b^2."""
        v0 = self.variance @ weight  # (k, planes)
        axes: dict[str, np.ndarray] = {}
        for name, cov in self.shifts.items():
            r = (cov @ weight) / v0[..., None]  # (k, planes, 2)
            axes[name] = np.stack([r[..., 0], r[..., 1], np.full_like(v0, 2.0)], -1)
        for name, (cov, var, valid_plus, valid_minus) in self.axes.items():
            cs = (cov @ weight) / np.sqrt(v0[..., None] * (var @ weight))  # (k, pl, 4)
            vp = valid_plus[:, None]
            vm = valid_minus[:, None]
            r1 = np.where(
                vp & vm,
                0.5 * (cs[..., 0] + cs[..., 1]),
                np.where(vp, cs[..., 0], cs[..., 1]),
            )
            r2 = 0.5 * (cs[..., 2] + cs[..., 3])
            sided = np.broadcast_to(vp.astype(float) + vm.astype(float), r1.shape)
            axes[name] = np.stack([r1, r2, sided], -1)
        plane_correlation = None
        if self.planes is not None:
            norm = np.sqrt(v0)
            plane_correlation = (self.planes @ weight) / (
                norm[:, :, None] * norm[:, None, :]
            )
        return LatticeSamples(
            variance=v0, axes=axes, plane_correlation=plane_correlation
        )


def sample_lattice_bins(  # pylint: disable=too-many-locals,too-many-arguments
    project: ProjectFn,
    weighting: PowerWeighting,
    mean: torch.Tensor,
    batches: Iterable[Any],
    neighbours: NeighbourFn,
    index: torch.Tensor,
    n_bins: int,
) -> LatticeBins:
    """:func:`.field.sample_lattice`, keeping the inner products per bin."""
    variances: list[np.ndarray] = []
    shifts: dict[str, list[np.ndarray]] = {"x": [], "y": []}
    axes: dict[str, _AxisBins] = {}
    planes: list[np.ndarray] = []
    for batch in batches:
        q0 = project(batch) - mean  # (planes, n, ...)
        v0 = weighting.inner_bins(q0, q0, index, n_bins)  # (planes, n, n_bins)
        variances.append(_np(v0).transpose(1, 0, 2))
        for name, (dy, dx) in (("x", (0, 1)), ("y", (1, 0))):
            cov = [
                weighting.shift_correlation_bins(q0, m * dy, m * dx, index, n_bins)
                for m in (1, 2)
            ]
            shifts[name].append(_np(torch.stack(cov, -2)).transpose(1, 0, 2, 3))
        for axis in neighbours(batch):
            covs, vars_ = [], []
            for step in axis.steps:
                q1 = project(step) - mean
                covs.append(weighting.inner_bins(q0, q1, index, n_bins))
                vars_.append(weighting.inner_bins(q1, q1, index, n_bins))
            n = int(q0.shape[1])
            entry = axes.setdefault(axis.name, _AxisBins())
            entry.cov.append(_np(torch.stack(covs, -2)).transpose(1, 0, 2, 3))
            entry.var.append(_np(torch.stack(vars_, -2)).transpose(1, 0, 2, 3))
            entry.valid_plus.append(
                np.ones(n, bool) if axis.valid_plus is None else axis.valid_plus
            )
            entry.valid_minus.append(
                np.ones(n, bool) if axis.valid_minus is None else axis.valid_minus
            )
        n_planes = int(q0.shape[0])
        if n_planes > 1:
            cov = torch.stack(
                [
                    weighting.inner_bins(q0[j : j + 1], q0, index, n_bins)
                    for j in range(n_planes)
                ]
            )  # (planes, planes, n, n_bins)
            planes.append(_np(cov).transpose(2, 0, 1, 3))
    if not variances:
        raise ValueError("No lattice samples.")
    return LatticeBins(
        variance=np.concatenate(variances),
        shifts={name: np.concatenate(arrs) for name, arrs in shifts.items()},
        axes={
            name: (
                np.concatenate(entry.cov),
                np.concatenate(entry.var),
                np.concatenate(entry.valid_plus),
                np.concatenate(entry.valid_minus),
            )
            for name, entry in axes.items()
        },
        planes=np.concatenate(planes) if planes else None,
    )


@dataclass
class FilteredNull:  # pylint: disable=too-many-instance-attributes
    """A search's analytic null, re-evaluated for any radial template filter.

    Attributes
    ----------
    bins : RadialBins
        The radial bins the filter is given on.
    mean_template : MeanTemplateBins
        Per-bin mean-template pieces.
    kappa_bins : KappaBins
        Per-bin pair inner products.
    lattice : LatticeBins
        Per-bin lattice inner products.
    n_points : float
        Search points: valid pixels x orientations x planes.
    valid_area : float
        Valid pixels the peaks are counted in.
    mask_radius : float
        Peak suppression radius, pixels.
    thresholds : np.ndarray
        Thresholds to evaluate.
    details : dict
        Engine-specific extras.
    z_grid : np.ndarray | None
        Integration grid of the lattice rate (None: the default, 2 to 11 in steps of
        0.002). :meth:`fast` sets a shorter, coarser one.
    """

    bins: RadialBins
    mean_template: MeanTemplateBins
    kappa_bins: KappaBins
    lattice: LatticeBins
    n_points: float
    valid_area: float
    mask_radius: float
    thresholds: np.ndarray
    details: dict = field(default_factory=dict)
    z_grid: np.ndarray | None = None

    def _weight(self, h: np.ndarray | torch.Tensor | None) -> np.ndarray:
        if h is None:
            return np.ones(self.bins.n_bins)
        hb = np.asarray(
            h.detach().cpu().numpy() if isinstance(h, torch.Tensor) else h, float
        )
        if hb.shape != (self.bins.n_bins,):
            raise ValueError(f"h has shape {hb.shape}, expected ({self.bins.n_bins},)")
        return hb**2

    def predict(
        self, h: np.ndarray | torch.Tensor | None = None
    ) -> AnalyticNullPrediction:
        """The null prediction for the template filtered by h (per bin)."""
        weight = self._weight(h)
        details = dict(self.details)
        details["filtered"] = h is not None
        return predict_null_rate(
            self.lattice.samples(weight),
            self.kappa_bins.kappa(weight),
            self.mean_template.rho_bar(weight),
            self.n_points,
            self.valid_area,
            self.mask_radius,
            self.thresholds,
            details=details,
            z_grid=self.z_grid,
        )

    def zscore_cutoff(
        self, h: np.ndarray | torch.Tensor | None = None, false_positives: float = 1.0
    ) -> float:
        """Predicted threshold for ``false_positives`` null peaks, for filter h."""
        return self.predict(h).zscore_cutoff(false_positives)

    def fast(
        self,
        false_positives: float = 1.0,
        window: float = 0.8,
        threshold_step: float = 0.005,
        z_step: float = 0.01,
    ) -> "FilteredNull":
        """A copy that evaluates only thresholds near the unfiltered one.

        For many evaluations (fitting a filter): thresholds within ``window`` of the
        unfiltered threshold for ``false_positives``, and the lattice rate integrated
        from a little below them on a coarser grid. Thresholds of filters that move
        the threshold by less than ``window`` agree with :meth:`predict`'s to about
        1e-3.
        """
        centre = self.zscore_cutoff(None, false_positives)
        low = max(2.0, centre - window)
        v = self.lattice.variance.sum(-1)
        spread = float(np.sqrt((v / v.mean()).max()))
        z_low = max(0.5, low / spread - 0.5)
        return FilteredNull(
            bins=self.bins,
            mean_template=self.mean_template,
            kappa_bins=self.kappa_bins,
            lattice=self.lattice,
            n_points=self.n_points,
            valid_area=self.valid_area,
            mask_radius=self.mask_radius,
            thresholds=np.arange(low, centre + window, threshold_step),
            details=dict(self.details),
            z_grid=np.arange(z_low, 11.0 + z_step / 2, z_step),
        )
