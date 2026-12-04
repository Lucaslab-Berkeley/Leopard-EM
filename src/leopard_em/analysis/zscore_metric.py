"""Locates peaks in the scaled mip from a match template result."""

import warnings

import numpy as np
import torch
from scipy.special import erfcinv  # pylint: disable=no-name-in-module

from .match_template_peaks import MatchTemplatePeaks
from .utils import filter_peaks_by_distance


def gaussian_noise_zscore_cutoff(num_ccg: int, false_positives: float = 1.0) -> float:
    """Determines the z-score cutoff based on Gaussian noise model and number of pixels.

    NOTE: This procedure assumes that the z-scores (normalized maximum intensity
    projections) are distributed according to a standard normal distribution. Here,
    this model is used to find the cutoff value such that there is at most
    'false_positives' number of false positives in all of the pixels.

    Parameters
    ----------
    num_ccg : int
        Total number of cross-correlograms calculated during template matching. Product
        of the number of pixels, number of defocus values, and number of orientations.
    false_positives : float, optional
        Number of false positives to allow in the image (over all pixels). Default is
        1.0 which corresponds to a single false-positive.

    Returns
    -------
    float
        Z-score cutoff.
    """
    tmp = erfcinv(2.0 * false_positives / num_ccg)
    tmp *= np.sqrt(2.0)

    return float(tmp)


def find_peaks_from_zscore(
    zscore_map: torch.Tensor,
    zscore_cutoff: float,
    mask_radius: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Find peaks in a z-score map above a cutoff threshold using torch.

    The function returns a tensor of peak indices sorted in descending order by their
    z-score values. Peaks closer than mask_radius to already picked peaks are excluded.

    Parameters
    ----------
    zscore_map : torch.Tensor
        Input tensor containing z-score values.
    zscore_cutoff : float
        Minimum z-score value to consider as a peak.
    mask_radius : float, optional
        Minimum allowed distance between peaks, default is 10.0.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Two tensors containing the y and x coordinates of the peaks.
    """
    # Find indices where zscore_map is above the cutoff
    peaks = torch.nonzero(zscore_map > zscore_cutoff, as_tuple=False)

    if peaks.shape[0] == 0:
        return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)

    # Retrieve the zscore values for these indices and sort descending
    peak_values = zscore_map[tuple(peaks.t())]

    picked_peaks = filter_peaks_by_distance(
        peak_values=peak_values,
        peak_locations=peaks,
        distance_threshold=mask_radius,
    )

    return picked_peaks[:, 0], picked_peaks[:, 1]


# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
# pylint: disable=duplicate-code
def extract_peaks_and_statistics_zscore(
    mip: torch.Tensor,
    scaled_mip: torch.Tensor,
    best_psi: torch.Tensor,
    best_theta: torch.Tensor,
    best_phi: torch.Tensor,
    best_defocus: torch.Tensor,
    correlation_average: torch.Tensor,
    correlation_variance: torch.Tensor,
    total_correlation_positions: int,
    false_positives: float = 1.0,
    z_score_cutoff: float | None = None,
    mask_radius: float = 10.0,
    search_mask: torch.Tensor | None = None,
) -> MatchTemplatePeaks:
    """Returns peak locations, heights, and pose stats from match template results.

    Parameters
    ----------
    mip : torch.Tensor
        Maximum intensity projection of the match template results.
    scaled_mip : torch.Tensor
        Scaled maximum intensity projection of the match template results.
    best_psi : torch.Tensor
        Best psi angles for each pixel.
    best_theta : torch.Tensor
        Best theta angles for each pixel.
    best_phi : torch.Tensor
        Best phi angles for each pixel.
    best_defocus : torch.Tensor
        Best relative defocus values for each pixel.
    correlation_average : torch.Tensor
        Average correlation value for each pixel.
    correlation_variance : torch.Tensor
        Variance of the correlation values for each pixel.
    total_correlation_positions : int
        Total number of correlation positions calculated during template matching. Must
        be provided if `z_score_cutoff` is not provided (needed for the noise model).
    false_positives : float, optional
        Number of false positives to allow in the image (over all pixels). Default is
        1.0 which corresponds to a single false-positive.
    z_score_cutoff : float, optional
        Z-score cutoff value for peak detection. If not provided, it is calculated using
        the Gaussian noise model. Default is None.
    mask_radius : float, optional
        Radius of the mask to apply around the peak, in units of pixels.
        Default is 10.0.
    search_mask : torch.Tensor, optional
        Boolean mask of the result maps' shape: peaks are only taken where it is True
        (e.g. inside a DeCo-LACE beam, away from its edge), and the noise-model cutoff
        counts only those positions. See
        :func:`leopard_em.analysis.utils.search_mask_to_result_frame` to build it from
        a micrograph-frame mask. Default is None (every position).

    Returns
    -------
    MatchTemplatePeaks
        Named tuple containing the peak locations, heights, and pose statistics.
    """
    num_positions = mip.numel()
    if search_mask is not None:
        if tuple(search_mask.shape) != tuple(scaled_mip.shape):
            raise ValueError(
                f"search_mask shape {tuple(search_mask.shape)} does not match the "
                f"result maps' shape {tuple(scaled_mip.shape)}"
            )
        search_mask = search_mask.to(device=scaled_mip.device, dtype=torch.bool)
        num_positions = int(search_mask.sum())
        if num_positions == 0:
            raise ValueError("search_mask allows no position")

    if z_score_cutoff is None:
        z_score_cutoff = gaussian_noise_zscore_cutoff(
            num_ccg=num_positions * total_correlation_positions,
            false_positives=false_positives,
        )

    # Find the peak locations only in the scaled MIP (and only where allowed)
    searched = (
        scaled_mip
        if search_mask is None
        else scaled_mip.masked_fill(~search_mask, float("-inf"))
    )
    pos_y, pos_x = find_peaks_from_zscore(searched, z_score_cutoff, mask_radius)

    # Raise warning if no peaks are found
    if len(pos_y) == 0:
        warnings.warn("No peaks found using z-score metric.", stacklevel=2)

    # Extract peak heights, orientations, etc. from other maps
    return MatchTemplatePeaks(
        pos_y=pos_y,
        pos_x=pos_x,
        mip=mip[pos_y, pos_x],
        scaled_mip=scaled_mip[pos_y, pos_x],
        psi=best_psi[pos_y, pos_x],
        theta=best_theta[pos_y, pos_x],
        phi=best_phi[pos_y, pos_x],
        relative_defocus=best_defocus[pos_y, pos_x],
        correlation_mean=correlation_average[pos_y, pos_x],
        correlation_variance=correlation_variance[pos_y, pos_x],
        total_correlations=total_correlation_positions,
    )
