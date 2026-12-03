"""Tests for the per-bin null moments and the analytic null under a template filter."""

import numpy as np
import pytest
import roma
import torch
from scipy.ndimage import gaussian_filter

from leopard_em.analysis.analytic_null import (
    RadialBins,
    bin_correlations,
    leopard_template_moments,
    local_bin_cross_power,
    local_bin_power,
    mean_pieces,
    null_moments,
    predict_match_template_null,
    predict_statistics_maps,
    prepare_filtered_match_template_null,
    random_slice_rings,
    rotational_average,
    shift_offsets,
)
from leopard_em.backend.cross_correlation import (
    do_batched_orientation_cross_correlate_cpu,
)
from leopard_em.pydantic_models.config import (
    ComputationalConfigMatch,
    DefocusSearchConfig,
    FastFFTPaddingConfig,
    OrientationSearchConfig,
    PreprocessingFilters,
)
from leopard_em.pydantic_models.data_structures import OpticsGroup
from leopard_em.pydantic_models.managers import MatchTemplateManager

# --------------------------------------------------------------------------- #
# Bins and per-bin sums: exact identities
# --------------------------------------------------------------------------- #


def test_bins_partition_the_spectrum():
    bins = RadialBins.uniform_sqrt(20)
    shape = (24, 30)
    assert float(bins.counts(shape).sum()) == pytest.approx(24 * 30 - 1)
    values = torch.linspace(1.0, 2.0, bins.n_bins, dtype=torch.float64)
    grid = bins.expand(values, shape)
    k = np.sqrt(np.fft.fftfreq(24)[:, None] ** 2 + np.fft.rfftfreq(30)[None, :] ** 2)
    expected = np.interp(k, bins.centres, values.numpy())
    np.testing.assert_allclose(grid.numpy(), expected, rtol=1e-10)
    np.testing.assert_allclose(bins.evaluate(lambda k: 2 * k), 2 * bins.centres)
    np.testing.assert_allclose(bins.evaluate(lambda k: k, 2.0), bins.centres / 2)


def _zero_mean(x):
    return x - x.mean(dim=(-2, -1), keepdim=True)


def test_bin_correlations_sum_to_the_real_space_correlation():
    gen = torch.Generator().manual_seed(0)
    shape = (24, 20)
    box = _zero_mean(torch.randn(3, *shape, generator=gen, dtype=torch.float64))
    template = _zero_mean(torch.randn(*shape, generator=gen, dtype=torch.float64))
    shifts = shift_offsets(2)
    c = bin_correlations(
        torch.fft.rfftn(box, dim=(-2, -1)),
        torch.fft.rfftn(template),
        shape,
        RadialBins.linear(12),
        shifts,
    )  # (3, bins, S)
    direct = torch.stack(
        [
            (template * torch.roll(box, (-dy, -dx), dims=(-2, -1))).sum(dim=(-2, -1))
            for dy, dx in shifts.tolist()
        ],
        -1,
    )
    np.testing.assert_allclose(c.sum(-2).numpy(), direct.numpy(), atol=1e-9)


def test_local_power_is_parseval_and_the_cross_power_diagonal():
    gen = torch.Generator().manual_seed(1)
    shape = (16, 18)
    frames = torch.randn(2, 4, *shape, generator=gen, dtype=torch.float64)
    dft = torch.fft.rfftn(frames, dim=(-2, -1))
    bins = RadialBins.uniform_sqrt(10)
    power = local_bin_power(dft, shape, bins)  # (2, 4, bins)
    np.testing.assert_allclose(
        power.sum(-1).numpy(),
        frames.var(dim=(-2, -1), correction=0).numpy(),
        rtol=1e-10,
    )
    cross = local_bin_cross_power(dft, shape, bins)  # (2, bins, 4, 4)
    np.testing.assert_allclose(
        torch.diagonal(cross, dim1=-2, dim2=-1).numpy(),
        power.transpose(-1, -2).numpy(),
        rtol=1e-10,
    )


def test_rotational_average_keeps_ring_functions():
    h, w = 15, 16
    yy, xx = np.indices((h, w))
    ring = np.round(2 * np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2))
    image = torch.from_numpy(np.cos(ring / 3.0))
    np.testing.assert_allclose(rotational_average(image).numpy(), image.numpy())


# --------------------------------------------------------------------------- #
# Leopard-EM match_template: predictions against an actual search
# --------------------------------------------------------------------------- #

IMAGE = 192
TEMPLATE = 48
PIXEL = 1.5


def _image(seed):
    gen = torch.Generator().manual_seed(seed)
    ky = torch.fft.fftfreq(IMAGE)[:, None]
    kx = torch.fft.rfftfreq(IMAGE)[None, :]
    power = 300.0 * torch.exp(-torch.sqrt(ky**2 + kx**2) / 0.05) + 1.0
    white = torch.fft.rfftn(torch.randn(IMAGE, IMAGE, generator=gen))
    return torch.fft.irfftn(white * power.sqrt(), s=(IMAGE, IMAGE)).float()


def _backend_kwargs(image, defocus_enabled=False):
    rng = np.random.default_rng(0)
    volume = gaussian_filter(rng.standard_normal((TEMPLATE,) * 3), sigma=1.0)
    radius = np.sqrt(((np.indices(volume.shape) - TEMPLATE // 2) ** 2).sum(0))
    volume = volume * (radius < 0.4 * TEMPLATE)  # a compact particle
    manager = MatchTemplateManager.model_construct(
        optics_group=OpticsGroup(
            label="test",
            voltage=300.0,
            pixel_size=PIXEL,
            defocus_u=8000.0,
            defocus_v=8000.0,
            astigmatism_angle=0.0,
            spherical_aberration=2.7,
            amplitude_contrast_ratio=0.07,
        ),
        preprocessing_filters=PreprocessingFilters(),
        computational_config=ComputationalConfigMatch(),
        defocus_search_config=DefocusSearchConfig(
            enabled=defocus_enabled, defocus_min=-400, defocus_max=400, defocus_step=400
        ),
        orientation_search_config=OrientationSearchConfig(psi_step=12, theta_step=12),
    )
    manager.micrograph = image
    manager.template_volume = torch.tensor(volume, dtype=torch.float32)
    manager.fast_fft_padding = FastFFTPaddingConfig(enabled=False)
    return manager.make_backend_core_function_kwargs()


def _b_filter(b_factor):
    return lambda k: np.exp(-b_factor * (np.asarray(k) / PIXEL) ** 2 / 4)


def _filtered(kwargs, function):
    """The same search with the template projections filtered by function(|k|)."""
    out = dict(kwargs)
    whitening = kwargs["whitening_filter_template"]
    h, w2 = whitening.shape
    k = torch.sqrt(
        torch.fft.fftfreq(h)[:, None] ** 2
        + torch.fft.rfftfreq(2 * (w2 - 1))[None, :] ** 2
    )
    out["whitening_filter_template"] = whitening * torch.as_tensor(
        function(k.numpy()), dtype=whitening.dtype
    )
    return out


def _search_maps(kwargs):
    rot = roma.euler_to_rotmat("ZYZ", kwargs["euler_angles"].float(), degrees=True)
    filters = kwargs["ctf_filters"] * kwargs["whitening_filter_template"][None, None]
    valid = IMAGE - TEMPLATE + 1
    parts = [
        do_batched_orientation_cross_correlate_cpu(
            image_dft=kwargs["image_dft"],
            template_dft=kwargs["template_dft"],
            rotation_matrices=rot[i : i + 512],
            projective_filters=filters,
        )[..., :valid, :valid].reshape(-1, valid, valid)
        for i in range(0, len(rot), 512)
    ]
    c = torch.cat(parts)
    return c.mean(0), c.std(0, correction=0)


@pytest.fixture(scope="module")
def search():
    kwargs = _backend_kwargs(_image(0))
    bins = RadialBins.uniform_sqrt(48)
    moments = leopard_template_moments(kwargs, bins=bins)
    mean, std = _search_maps(kwargs)
    return kwargs, bins, moments, mean, std


def test_statistics_maps_match_the_search(search):
    kwargs, _, moments, mean, std = search
    pred_mean, pred_std = predict_statistics_maps(kwargs, moments=moments)
    # the image is stationary, so the std map is nearly flat: compare its level. The
    # search's mean map carries sampling noise from its finite orientation grid, so
    # it regresses on the prediction with slope 1 but only moderate correlation.
    assert float(pred_std.mean() / std.mean()) == pytest.approx(1.0, abs=0.01)
    predicted, searched = pred_mean.numpy().ravel(), mean.numpy().ravel()
    assert np.polyfit(predicted, searched, 1)[0] == pytest.approx(1.0, abs=0.1)
    assert np.corrcoef(predicted, searched)[0, 1] > 0.75


@pytest.mark.parametrize("b_factor", [20.0, -20.0])
def test_filter_changes_the_std_as_a_filtered_search(search, b_factor):
    kwargs, bins, moments, _, std = search
    function = _b_filter(b_factor)
    _, std_filtered = _search_maps(_filtered(kwargs, function))
    _, pred = predict_statistics_maps(kwargs, moments=moments)
    _, pred_filtered = predict_statistics_maps(
        kwargs, bins.evaluate(function), moments=moments
    )
    searched = float(std_filtered.mean() / std.mean())
    predicted = float(pred_filtered.mean() / pred.mean())
    assert predicted == pytest.approx(searched, abs=0.005)


def test_slice_rings_give_the_sampled_moments(search):
    """Ring profiles of the slices, filtered afterwards, against sampled projections."""
    kwargs, bins, moments, _, std = search
    filters = kwargs["ctf_filters"][0] * kwargs["whitening_filter_template"][None]
    rings = random_slice_rings(kwargs["template_dft"], 512, energy_filter=filters[0])
    from_rings = rings.moments(filters, bins, norm=IMAGE * IMAGE)
    ratio = (
        from_rings.power[0][moments.counts > 0] / moments.power[0][moments.counts > 0]
    )
    assert float(ratio.median()) == pytest.approx(1.0, abs=0.03)
    _, pred = predict_statistics_maps(kwargs, moments=from_rings)
    assert float(pred.mean() / std.mean()) == pytest.approx(1.0, abs=0.01)


def test_null_moments_at_positions_match_the_maps(search):
    kwargs, bins, moments, _, _ = search
    pred_mean, pred_std = predict_statistics_maps(kwargs, moments=moments)
    image = torch.fft.irfftn(kwargs["image_dft"], s=(IMAGE, IMAGE)).double()
    n = 2 * TEMPLATE
    corners = [(10, 20), (40, 100), (120, 60), (90, 130)]
    boxes = []
    for y, x in corners:
        rows = (torch.arange(n) - n // 2 + y + TEMPLATE // 2) % IMAGE
        cols = (torch.arange(n) - n // 2 + x + TEMPLATE // 2) % IMAGE
        boxes.append(image[rows][:, cols])
    boxes = torch.stack(boxes)
    windowed = torch.fft.rfftn(boxes * moments.window((n, n)), dim=(-2, -1))
    power = local_bin_power(windowed, (n, n), bins)
    means = mean_pieces(torch.fft.rfftn(boxes, dim=(-2, -1)), moments, (n, n))
    null = null_moments(moments, power, means)
    ys, xs = zip(*corners, strict=True)
    np.testing.assert_allclose(
        null.mean.numpy(), pred_mean[list(ys), list(xs)].numpy(), atol=0.02
    )
    np.testing.assert_allclose(
        null.std.numpy(), pred_std[list(ys), list(xs)].numpy(), rtol=0.05
    )
    # an overall factor on the filter changes nothing
    scaled = null_moments(moments, power, means, 3.0 * np.ones(bins.n_bins))
    np.testing.assert_allclose(scaled.mean.numpy(), null.mean.numpy(), rtol=1e-10)
    np.testing.assert_allclose(scaled.std.numpy(), null.std.numpy(), rtol=1e-10)


# gradcheck probes the devices; on macOS runners PyTorch warns about the virtual GPU
@pytest.mark.filterwarnings("ignore:Skipping device:UserWarning")
def test_null_moments_are_differentiable_in_the_filter(search):
    _, bins, moments, _, _ = search
    gen = torch.Generator().manual_seed(2)
    power = torch.rand(3, bins.n_bins, generator=gen, dtype=torch.float64)
    means = torch.randn(3, moments.n_planes, bins.n_bins, generator=gen) * 1e-2
    means = means.double()

    def f(h):
        null = null_moments(moments, power, means, h)
        return null.mean, null.variance

    h = 1 + 0.1 * torch.rand(bins.n_bins, generator=gen, dtype=torch.float64)
    # importing Leopard-EM's backend switches autograd off globally
    with torch.enable_grad():
        assert torch.autograd.gradcheck(f, (h.requires_grad_(),))


# --------------------------------------------------------------------------- #
# The analytic null threshold under a filter
# --------------------------------------------------------------------------- #

NULL_ARGS = {
    "mask_radius": 6.0,
    "n_mean_samples": 400,
    "n_kappa_pairs": 16,
    "n_lattice_samples": 32,
    "thresholds": np.round(np.arange(2.0, 7.5, 0.01), 3),
}


@pytest.fixture(scope="module")
def filtered_null(search):
    kwargs, bins, _, _, _ = search
    valid_area = (IMAGE - TEMPLATE + 1) ** 2
    return prepare_filtered_match_template_null(kwargs, valid_area, bins, **NULL_ARGS)


def test_filtered_null_without_a_filter_is_the_prediction(search, filtered_null):
    kwargs, bins, _, _, _ = search
    valid_area = (IMAGE - TEMPLATE + 1) ** 2
    direct = predict_match_template_null(kwargs, valid_area, **NULL_ARGS)
    binned = filtered_null.predict()
    np.testing.assert_allclose(binned.rate, direct.rate, rtol=1e-5)
    assert binned.kappa == pytest.approx(direct.kappa, rel=1e-5)
    assert binned.rho_bar == pytest.approx(direct.rho_bar, rel=1e-4)
    flat = filtered_null.predict(2.0 * np.ones(bins.n_bins))
    np.testing.assert_allclose(flat.rate, binned.rate, rtol=1e-6)


@pytest.mark.parametrize("b_factor", [20.0, -20.0])
def test_filtered_null_tracks_a_filtered_prediction(search, filtered_null, b_factor):
    kwargs, bins, _, _, _ = search
    function = _b_filter(b_factor)
    valid_area = (IMAGE - TEMPLATE + 1) ** 2
    direct = predict_match_template_null(
        _filtered(kwargs, function), valid_area, **NULL_ARGS
    )
    binned = filtered_null.zscore_cutoff(bins.evaluate(function))
    unfiltered = filtered_null.zscore_cutoff()
    assert binned == pytest.approx(direct.zscore_cutoff(), abs=0.01)
    # blurring lowers the threshold, sharpening raises it
    assert np.sign(binned - unfiltered) == -np.sign(b_factor)


def test_fast_filtered_null_matches_the_full_one(search, filtered_null):
    _, bins, _, _, _ = search
    fast = filtered_null.fast()
    for b_factor in (0.0, 20.0, -20.0):
        h = bins.evaluate(_b_filter(b_factor))
        assert fast.zscore_cutoff(h) == pytest.approx(
            filtered_null.zscore_cutoff(h), abs=2e-3
        )
