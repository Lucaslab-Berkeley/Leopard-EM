"""Analytic null: predict a search's null peak rate without a null search.

The null correlation field of a 2DTM search on a phase-randomised image is Gaussian,
with a covariance fixed by the template projections and the image power spectrum.
From that covariance, the expected number of distinct null peaks at or above each
z-score per micrograph follows (lattice local maxima, crowding, per-pixel
normalisation), and so does the threshold for a target number of false positives.

* :mod:`.field` and :mod:`.lattice` are engine-agnostic: another search engine can
  supply its own projections and grid neighbours.
* :func:`predict_match_template_null` is the Leopard-EM match_template predictor.
* :mod:`.moments` gives the per-pixel null mean and variance (maps, or at single
  positions) from per-radial-bin pieces, for any radial template filter;
  :func:`predict_statistics_maps` is the Leopard-EM match_template version.
* :mod:`.filtered` keeps the analytic null's inner products per radial bin, so the
  threshold can be re-evaluated for any radial template filter
  (:func:`prepare_filtered_match_template_null`).
* :mod:`.refine` is the engine-agnostic refined null: the null rate after local
  refinement of a search's candidates, from the refinement gain of a null candidate
  conditioned on what the search established about it.
  :func:`predict_refine_template_null` is the Leopard-EM refine_template predictor.
"""

from .field import (
    AxisNeighbours,
    LatticeSamples,
    MeanTemplate,
    PowerWeighting,
    estimate_kappa,
    estimate_mean_template,
    sample_lattice,
)
from .filtered import (
    FilteredNull,
    KappaBins,
    LatticeBins,
    MeanTemplateBins,
    estimate_kappa_bins,
    estimate_mean_template_bins,
    sample_lattice_bins,
)
from .lattice import (
    AnalyticNullPrediction,
    crossing,
    crowding_correction,
    lattice_maxima_rate,
    nominal_rate,
    normalization_factor,
    predict_null_rate,
)
from .match_template import (
    leopard_template_moments,
    predict_match_template_null,
    predict_statistics_maps,
    prepare_filtered_match_template_null,
)
from .moments import (
    NullMoments,
    RadialBins,
    TemplateMoments,
    bin_correlations,
    bin_power_maps,
    local_bin_cross_power,
    local_bin_power,
    mean_maps,
    mean_pieces,
    null_moments,
    place_centred,
    projection_scale,
    rotational_average,
    shift_offsets,
    statistics_maps,
    template_moments,
)
from .refine import (
    RefinedNullPrediction,
    RefinementGain,
    RefinementWindow,
    ScoreLayout,
    predict_refined_null_rate,
    sample_refinement_gain,
    score_layout,
    window_covariance,
)
from .refine_template import predict_refine_template_null, refine_window
from .slices import (
    SliceRings,
    central_slices,
    filtered_projections,
    random_slice_rings,
    slice_rings,
)

__all__ = [
    "AnalyticNullPrediction",
    "AxisNeighbours",
    "FilteredNull",
    "KappaBins",
    "LatticeBins",
    "LatticeSamples",
    "MeanTemplate",
    "MeanTemplateBins",
    "NullMoments",
    "PowerWeighting",
    "RadialBins",
    "RefinedNullPrediction",
    "RefinementGain",
    "RefinementWindow",
    "ScoreLayout",
    "SliceRings",
    "TemplateMoments",
    "bin_correlations",
    "bin_power_maps",
    "central_slices",
    "crossing",
    "crowding_correction",
    "estimate_kappa",
    "estimate_kappa_bins",
    "estimate_mean_template",
    "estimate_mean_template_bins",
    "filtered_projections",
    "lattice_maxima_rate",
    "leopard_template_moments",
    "local_bin_cross_power",
    "local_bin_power",
    "mean_maps",
    "mean_pieces",
    "nominal_rate",
    "normalization_factor",
    "null_moments",
    "place_centred",
    "predict_match_template_null",
    "predict_null_rate",
    "predict_refine_template_null",
    "predict_refined_null_rate",
    "predict_statistics_maps",
    "prepare_filtered_match_template_null",
    "projection_scale",
    "random_slice_rings",
    "refine_window",
    "rotational_average",
    "sample_lattice",
    "sample_lattice_bins",
    "sample_refinement_gain",
    "score_layout",
    "shift_offsets",
    "slice_rings",
    "statistics_maps",
    "template_moments",
    "window_covariance",
]
