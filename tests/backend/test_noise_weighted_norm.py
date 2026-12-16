"""Noise-weighted projection normalization (refine template).

With a non-flat whitened image spectrum the sum-of-squares normalization leaves the
correlation's noise variance off 1; normalizing by the noise-weighted power
``sum_k W_k |P_k|^2 S_k / (h w)`` makes it 1. Both refine backends, the FFT centering,
the local statistics and the differentiable re-score must use the same norm.
"""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import roma
import torch

from leopard_em.backend.core_refine_template import (
    calibrate_noise_spectra,
    core_refine_template,
    cross_correlate_particle_stack,
    estimate_noise_spectra,
    null_orientation_euler_angles,
)
from leopard_em.backend.cross_correlation import (
    _filtered_template_slices,
    do_batched_orientation_cross_correlate_cpu,
)
from leopard_em.backend.refine_gemm import (
    build_filter_operands,
    build_shift_operands,
    normalize_gemm_correlation,
    reference_slice_operands,
    score_hypotheses,
)
from leopard_em.backend.utils import EULER_ANGLE_FMT, noise_weighted_power
from leopard_em.utils.ctf_utils import calculate_ctf_filter_stack_full_args
from leopard_em.utils.fourier_slice import volume_to_rfft_fourier_slice


def _load_refine_gemm_tests():
    """The sibling test module's helpers, by path (works in any pytest import mode)."""
    path = Path(__file__).with_name("test_refine_gemm.py")
    spec = importlib.util.spec_from_file_location("_refine_gemm_test_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GEMM_TESTS = _load_refine_gemm_tests()
INDEX_KEYS = _GEMM_TESTS.INDEX_KEYS
NUM_FILTERS = _GEMM_TESTS.NUM_FILTERS
NUM_ORIENT = _GEMM_TESTS.NUM_ORIENT
SCORE_KEYS = _GEMM_TESTS.SCORE_KEYS
SIZE = _GEMM_TESTS.SIZE
_all_shifts = _GEMM_TESTS._all_shifts
_problem = _GEMM_TESTS._problem
_radial_filters = _GEMM_TESTS._radial_filters
_smooth_volume = _GEMM_TESTS._smooth_volume
_workspace_kwargs = _GEMM_TESTS._workspace_kwargs
_workspace_manager = _GEMM_TESTS._workspace_manager


def _ring_spectrum(size: int = SIZE, period: float = 5.0) -> torch.Tensor:
    """A non-flat, centrosymmetric RFFT noise spectrum: radial slope plus rings."""
    radius = (
        torch.fft.fftfreq(size)[:, None] ** 2 + torch.fft.rfftfreq(size)[None] ** 2
    ).sqrt()
    return 0.6 + 1.5 * radius + 0.4 * torch.cos(2 * torch.pi * period * radius)


def _gemm_cc(problem: dict, noise_spectrum: torch.Tensor | None) -> torch.Tensor:
    box = problem["image"].shape[-1]
    filter_ops = build_filter_operands(problem["filters"], (SIZE, SIZE), noise_spectrum)
    shift_ops = build_shift_operands(
        problem["image"], _all_shifts(box - SIZE + 1), filter_ops, (SIZE, SIZE)
    )
    x_cat, x_pow = reference_slice_operands(problem["template_dft"], (SIZE, SIZE))(
        problem["rotations"]
    )
    raw = (x_cat @ shift_ops.b_raw).reshape(NUM_ORIENT, NUM_FILTERS, -1)
    return normalize_gemm_correlation(
        raw,
        x_cat @ filter_ops.b_edge,
        x_pow @ filter_ops.b_pow,
        shift_ops.patch_sums,
        problem["image_dft"][0, 0].real,
        (SIZE, SIZE),
        (box, box),
    )


def _fft_cc(problem: dict, noise_spectrum: torch.Tensor | None) -> torch.Tensor:
    box = problem["image"].shape[-1]
    crop = box - SIZE + 1
    cc = do_batched_orientation_cross_correlate_cpu(
        image_dft=problem["image_dft"],
        template_dft=problem["template_dft"],
        rotation_matrices=problem["rotations"],
        projective_filters=problem["filters"].reshape(2, 3, SIZE, SIZE // 2 + 1),
        image_shape_real=(box, box),
        noise_spectrum=noise_spectrum,
    )[..., :crop, :crop]
    return cc.permute(2, 0, 1, 3, 4).reshape(NUM_ORIENT, NUM_FILTERS, -1)


def test_noise_weighted_power_of_white_noise_is_the_sum_of_squares():
    torch.manual_seed(0)
    problem = _problem(1.0)
    filters = problem["filters"].reshape(2, 3, SIZE, SIZE // 2 + 1)
    projections = torch.fft.irfftn(
        _filtered_template_slices(
            problem["template_dft"], problem["rotations"], filters
        ),
        dim=(-2, -1),
    )
    slices = torch.fft.rfftn(projections, dim=(-2, -1))  # Hermitian by construction
    power = noise_weighted_power(slices, torch.ones(()), (SIZE, SIZE))
    torch.testing.assert_close(
        power[..., 0, 0], projections.square().sum(dim=(-2, -1)), rtol=1e-5, atol=0
    )


@pytest.mark.parametrize("pad_factor", [1.0, 2.0])
def test_flat_spectrum_reproduces_the_sum_of_squares_norm(pad_factor):
    torch.manual_seed(0)
    problem = _problem(pad_factor)
    flat = torch.ones(SIZE, SIZE // 2 + 1)
    reference = _fft_cc(problem, None)
    scale = reference.abs().max()
    # The flat-spectrum power is taken on the slice (Fourier side), the sum of squares
    # on the real projection; unpadded slices are not exactly Hermitian in their zero
    # and Nyquist columns (see refine_gemm), worth ~3e-5 of the maximum here
    torch.testing.assert_close(
        _fft_cc(problem, flat), reference, atol=5e-5 * scale, rtol=0
    )
    torch.testing.assert_close(
        _gemm_cc(problem, flat), _gemm_cc(problem, None), atol=1e-6 * scale, rtol=0
    )


@pytest.mark.parametrize("box", [24, 25])
@pytest.mark.parametrize("pad_factor", [1.0, 2.0])
def test_gemm_noise_weighted_matches_fft_engine(pad_factor, box):
    torch.manual_seed(0)
    problem = _problem(pad_factor, box=box)
    spectrum = _ring_spectrum()
    reference = _fft_cc(problem, spectrum)
    torch.testing.assert_close(
        _gemm_cc(problem, spectrum),
        reference,
        atol=2e-5 * reference.abs().max(),
        rtol=0,
    )
    # and it is a different normalization from the sum of squares
    assert not torch.allclose(reference, _fft_cc(problem, None), atol=1e-3)


def _coloured_noise(num: int, box: int, spectrum_fn, seed: int = 0) -> torch.Tensor:
    """RFFTs of Gaussian noise boxes whose power spectrum is ``spectrum_fn(k)``."""
    gen = torch.Generator().manual_seed(seed)
    radius = (
        torch.fft.fftfreq(box)[:, None] ** 2 + torch.fft.rfftfreq(box)[None] ** 2
    ).sqrt()
    white = torch.fft.rfftn(torch.randn((num, box, box), generator=gen), dim=(-2, -1))
    dft = white * spectrum_fn(radius).sqrt() / box  # pixel variance ~ mean(S) / box^2
    dft[..., 0, 0] = 0  # as Leopard-EM's particle images
    return dft


def test_noise_weighted_correlation_is_unit_variance():
    """The point of the norm: unit variance on coloured noise, unlike the old one."""
    size, box, num, draws = 32, 40, 256, 8
    volume = _smooth_volume(size, seed=3)
    template_dft = volume_to_rfft_fourier_slice(volume, pad_factor=2.0)
    # a CTF-like filter, with rings the noise spectrum shares
    radius = (
        torch.fft.fftfreq(size)[:, None] ** 2 + torch.fft.rfftfreq(size)[None] ** 2
    ).sqrt()
    ctf_like = torch.sin(2 * torch.pi * 40 * radius**2) * torch.exp(-8 * radius**2)
    filters = ctf_like.expand(num, -1, -1).contiguous()

    def spectrum_fn(k):
        return 0.7 + 2.0 * k + 0.5 * torch.sin(2 * torch.pi * 40 * k**2) ** 2

    images = _coloured_noise(num, box, spectrum_fn)
    spectra = estimate_noise_spectra(images, (size, size))

    def variance(noise_spectra):
        total = 0.0
        for draw in range(draws):
            rotations = roma.euler_to_rotmat(
                "ZYZ", null_orientation_euler_angles(num, seed=draw), degrees=True
            )
            cc = cross_correlate_particle_stack(
                images,
                template_dft,
                rotations,
                filters,
                batch_size=64,
                noise_spectra=noise_spectra,
            )
            total += float(cc.square().mean())
        return total / draws

    euclidean = variance(None)
    weighted = variance(spectra)
    # 256 boxes x 8 orientations: ~1-2 % of sampling error
    assert weighted == pytest.approx(1.0, abs=0.05)
    assert euclidean > 1.1  # the spectrum is far from flat where the filter is


def test_estimate_noise_spectra_level_and_pooling():
    size, box = 16, 24
    white = _coloured_noise(400, box, lambda k: torch.ones_like(k))
    spectra = estimate_noise_spectra(
        torch.cat([white[:200], 4 * white[200:]]),
        (size, size),
        groups=torch.tensor([7] * 200 + [3] * 200),
    )
    assert spectra.shape == (400, size, size // 2 + 1)
    # white noise at pixel variance 1 / box^2 is the unit level (the DC of the
    # patch is reduced by the box-mean subtraction, skip it)
    level = spectra[0].flatten()[1:].mean()
    assert float(level) == pytest.approx(1.0, rel=0.03)
    torch.testing.assert_close(spectra[1], spectra[0])  # pooled within a group
    torch.testing.assert_close(spectra[300], spectra[200])
    ratio = spectra[300].flatten()[1:].mean() / level
    assert float(ratio) == pytest.approx(16.0, rel=0.05)
    # no groups: one pool
    one = estimate_noise_spectra(white[:10], (size, size))
    torch.testing.assert_close(one[0], one[9])

    # weights put every box on one reference level; weight 0 leaves a box out
    mixed = torch.cat([white[:200], 2 * white[200:]])
    weights = torch.tensor([1.0] * 200 + [0.25] * 200)
    weighted = estimate_noise_spectra(mixed, (size, size), weights=weights)
    assert float(weighted[0].flatten()[1:].mean()) == pytest.approx(1.0, rel=0.03)
    excluded = estimate_noise_spectra(
        mixed, (size, size), weights=torch.tensor([1.0] * 200 + [0.0] * 200)
    )
    torch.testing.assert_close(
        excluded[0], estimate_noise_spectra(white[:200], (size, size))[0]
    )
    # a group with no weight left keeps its plain mean
    alone = estimate_noise_spectra(
        mixed,
        (size, size),
        groups=torch.tensor([0] * 200 + [1] * 200),
        weights=torch.tensor([1.0] * 200 + [0.0] * 200),
    )
    torch.testing.assert_close(
        alone[399], estimate_noise_spectra(2 * white[200:], (size, size))[0]
    )
    with pytest.raises(ValueError, match="weights"):
        estimate_noise_spectra(mixed, (size, size), weights=-weights)


@pytest.mark.parametrize("box", [None, 21])
def test_backends_agree_with_noise_spectra(workspace, box):
    kwargs = _workspace_kwargs(workspace, box)
    template_shape = tuple(int(v) for v in kwargs["projective_filters"].shape[-2:])
    template_shape = (template_shape[0], 2 * (template_shape[1] - 1))
    spectra = estimate_noise_spectra(kwargs["particle_stack_dft"], template_shape)
    # exaggerate the shape so the test sees the norm
    spectra = spectra * _ring_spectrum(template_shape[0])
    crop = kwargs["corr_mean"].shape[-1]

    fft = core_refine_template(**kwargs, backend="fft", noise_spectra=spectra)
    gemm = {
        "gemm_full": core_refine_template(
            **kwargs,
            backend="gemm",
            shift_search_radius=None,
            fft_centering=False,
            noise_spectra=spectra,
        ),
        "gemm_covering_window": core_refine_template(
            **kwargs,
            backend="gemm",
            shift_search_radius=crop // 2,
            noise_spectra=spectra,
        ),
    }
    for name, result in gemm.items():
        for key in INDEX_KEYS:
            torch.testing.assert_close(result[key], fft[key], msg=f"{name} {key}")
        for key in SCORE_KEYS:
            torch.testing.assert_close(
                result[key], fft[key], rtol=1e-4, atol=1e-4, msg=f"{name} {key}"
            )
    plain = core_refine_template(**kwargs, backend="fft")
    assert not torch.allclose(
        plain["refined_cross_correlation"], fft["refined_cross_correlation"]
    )


def test_noise_spectra_with_local_statistics(workspace):
    """Per-particle statistics are measured on the noise-weighted correlation too."""
    kwargs = _workspace_kwargs(workspace, 21, apply_global_filtering=False)
    spectra = estimate_noise_spectra(kwargs["particle_stack_dft"], (16, 16)) * (
        _ring_spectrum(16)
    )
    if kwargs["projective_filters"].shape[-2] != 16:
        pytest.skip("workspace template size changed")
    null_angles = null_orientation_euler_angles(16)
    common = {"null_euler_angles": null_angles, "noise_spectra": spectra}
    fft = core_refine_template(**kwargs, backend="fft", **common)
    gemm = core_refine_template(
        **kwargs,
        backend="gemm",
        shift_search_radius=None,
        fft_centering=False,
        **common,
    )
    for key in SCORE_KEYS:
        torch.testing.assert_close(gemm[key], fft[key], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["gemm", "fft"])
# On macOS runners without Metal 2.0, autograd's first backward() warns once
# ("Skipping device ..."), which filterwarnings = error would turn into a failure.
@pytest.mark.filterwarnings("ignore:Skipping device:UserWarning")
def test_differentiable_rescore_uses_noise_spectra(workspace, backend):
    kwargs = _workspace_kwargs(workspace, 21)
    h = int(kwargs["projective_filters"].shape[-2])
    kwargs["noise_spectra"] = estimate_noise_spectra(
        kwargs["particle_stack_dft"], (h, h)
    ) * _ring_spectrum(h)
    plain = core_refine_template(**kwargs, backend=backend)

    template_dft = kwargs["template_dft"].clone().requires_grad_()
    with torch.enable_grad():
        result = core_refine_template(
            **{**kwargs, "template_dft": template_dft}, backend=backend
        )
        result["refined_z_score"].sum().backward()
    torch.testing.assert_close(
        result["refined_z_score"].detach(),
        plain["refined_z_score"],
        rtol=1e-4,
        atol=1e-4,
    )
    assert template_dft.grad is not None
    assert torch.isfinite(template_dft.grad).all()


def test_core_refine_template_rejects_bad_noise_spectra(workspace):
    kwargs = _workspace_kwargs(workspace)
    num, h, wr = kwargs["projective_filters"].shape
    with pytest.raises(ValueError, match="noise_spectra"):
        core_refine_template(**kwargs, noise_spectra=torch.ones(num, h + 1, wr))
    with pytest.raises(ValueError, match="noise_spectra"):
        core_refine_template(**kwargs, noise_spectra=torch.ones(num + 1, h, wr))


@pytest.mark.parametrize("normalization", ["euclidean", "noise_weighted"])
def test_manager_passes_noise_spectra(workspace, normalization):
    manager = _workspace_manager(workspace, 21)
    manager.projection_normalization = normalization
    kwargs = manager.make_backend_core_function_kwargs(prefer_refined_angles=False)
    with patch(
        "leopard_em.pydantic_models.managers.refine_template_manager."
        "core_refine_template",
        return_value={"refined_z_score": torch.zeros(1)},
    ) as core:
        manager.get_refine_result(kwargs)
    spectra = core.call_args.kwargs.get("noise_spectra")
    if normalization == "euclidean":
        assert spectra is None
        return
    num, h, wr = kwargs["projective_filters"].shape
    assert spectra.shape == (num, h, wr)
    # pooled per micrograph: the workspace interleaves two micrographs
    paths = list(manager.particle_stack["micrograph_path"])
    groups = torch.tensor(pd.factorize(pd.Series(paths))[0])
    for i in range(num):
        for j in range(num):
            same = torch.equal(spectra[i], spectra[j])
            assert same == (paths[i] == paths[j])
    # the level makes the spread over orientations at each crop's centre match the
    # statistics there, per micrograph (the manager's own orientation draw)
    std = kwargs["corr_std"]
    centre = std[:, std.shape[-2] // 2, std.shape[-1] // 2].double()
    angles = null_orientation_euler_angles(
        min(4096, max(256, -(-65536 // num)))  # the manager's count for this stack
    )
    spread = _centre_correlations(kwargs, spectra, angles).var(dim=0)
    for g in groups.unique():
        torch.testing.assert_close(
            spread[groups == g].sum(),
            centre[groups == g].square().sum(),
            rtol=1e-4,
            atol=0,
        )
    # doubling the statistics' sigma doubles the calibrated correlation
    doubled = manager.noise_spectra({**kwargs, "corr_std": 2 * kwargs["corr_std"]})
    spread2 = _centre_correlations(kwargs, doubled, angles).var(dim=0)
    for g in groups.unique():
        torch.testing.assert_close(
            spread2[groups == g].sum(), 4 * spread[groups == g].sum(), rtol=1e-4, atol=0
        )


def test_manager_keeps_the_estimate_with_local_statistics(workspace):
    """Per-particle statistics make z independent of the level: no calibration."""
    manager = _workspace_manager(workspace, 21, apply_global_filtering=False)
    manager.projection_normalization = "noise_weighted"
    assert manager.local_statistics_orientations > 0
    kwargs = manager.make_backend_core_function_kwargs(prefer_refined_angles=False)
    with patch(
        "leopard_em.pydantic_models.managers.refine_template_manager."
        "calibrate_noise_spectra"
    ) as calibrate:
        spectra = manager.noise_spectra(kwargs)
    calibrate.assert_not_called()
    assert spectra.shape == kwargs["projective_filters"].shape


def test_radial_filters_helper_is_shared():
    """Guard: the helpers imported from test_refine_gemm keep their shapes."""
    assert _radial_filters().shape == (NUM_FILTERS, SIZE, SIZE // 2 + 1)


def _centre_correlations(
    kwargs: dict, noise_spectra: torch.Tensor, euler_angles: torch.Tensor
) -> torch.Tensor:
    """Noise-weighted correlation at every valid crop's centre, shape (K, N), float64.

    Each particle under its own projective filter and CTF, at each orientation.
    """
    images = kwargs["particle_stack_dft"]
    num = images.shape[0]
    filters = torch.stack(
        [
            kwargs["projective_filters"][n]
            * calculate_ctf_filter_stack_full_args(
                defocus_u=kwargs["defocus_u"][n],
                defocus_v=kwargs["defocus_v"][n],
                astigmatism_angle=kwargs["defocus_angle"][n],
                defocus_offsets=torch.zeros(1),
                pixel_size_offsets=torch.zeros(1),
                **kwargs["ctf_kwargs"],
            )[0, 0]
            for n in range(num)
        ]
    )
    h = filters.shape[-2]
    crop = images.shape[-2] - h + 1
    rotations = roma.euler_to_rotmat(
        EULER_ANGLE_FMT, euler_angles, degrees=True
    ).float()
    rows = []
    for start in range(0, rotations.shape[0], 64):
        rot = rotations[start : start + 64]
        k = rot.shape[0]
        rows.append(
            score_hypotheses(
                kwargs["template_dft"],
                rot.repeat_interleave(num, 0),
                filters.repeat(k, 1, 1),
                images.repeat(k, 1, 1),
                torch.tensor([[crop // 2, crop // 2]]).expand(k * num, -1),
                noise_spectra=noise_spectra.repeat(k, 1, 1),
            )
            .reshape(k, num)
            .double()
        )
    return torch.cat(rows)


def test_calibrated_spectra_match_the_statistics_spread(workspace):
    kwargs = _workspace_kwargs(workspace, 21)
    num = kwargs["particle_stack_dft"].shape[0]
    h = int(kwargs["projective_filters"].shape[-2])
    spectra = estimate_noise_spectra(kwargs["particle_stack_dft"], (h, h))
    spectra = spectra * _ring_spectrum(h)  # any shape
    reference = torch.linspace(0.5, 2.0, num)
    groups = torch.tensor([0, 1, 0, 1, 1, 0])
    angles = null_orientation_euler_angles(300, seed=3)
    args = (
        kwargs["particle_stack_dft"],
        kwargs["template_dft"],
        kwargs["projective_filters"],
        kwargs["defocus_u"],
        kwargs["defocus_v"],
        kwargs["defocus_angle"],
        kwargs["ctf_kwargs"],
    )
    calibrated = calibrate_noise_spectra(
        spectra, *args, reference, angles, groups=groups, batch_size=4
    )
    # the shape is kept: one factor per group
    factor = calibrated / spectra
    for n in range(num):
        torch.testing.assert_close(factor[n], factor[n, 0, 0].expand_as(factor[n]))
        torch.testing.assert_close(factor[n], factor[int(groups[n])])
    assert not torch.allclose(factor[0], factor[1])
    # the spread over the orientations equals the reference, per group, exactly
    # (the edge-mean terms that do not scale with the level are solved for)
    spread = _centre_correlations(kwargs, calibrated, angles).var(dim=0)
    for g in (0, 1):
        torch.testing.assert_close(
            spread[groups == g].sum(),
            reference[groups == g].double().square().sum(),
            rtol=1e-5,
            atol=0,
        )
    # the input level does not matter
    torch.testing.assert_close(
        calibrate_noise_spectra(7 * spectra, *args, reference, angles, groups=groups),
        calibrated,
        rtol=1e-4,
        atol=0,
    )
    # a group without a usable reference is left as it is
    partial = reference.clone()
    partial[groups == 1] = float("nan")
    kept = calibrate_noise_spectra(spectra, *args, partial, angles, groups=groups)
    torch.testing.assert_close(kept[groups == 1], spectra[groups == 1])
    torch.testing.assert_close(kept[groups == 0], calibrated[groups == 0])

    with pytest.raises(ValueError, match="two orientations"):
        calibrate_noise_spectra(spectra, *args, reference, angles[:1])
    with pytest.raises(ValueError, match="noise_spectra"):
        calibrate_noise_spectra(spectra[1:], *args, reference, angles)
    with pytest.raises(ValueError, match="reference_std"):
        calibrate_noise_spectra(spectra, *args, reference[1:], angles)


def _compact_volume(size: int) -> torch.Tensor:
    """Detail on a small globular body: a large orientation-averaged part (~0.3)."""
    axis = torch.arange(size) - size // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    body = torch.exp(-(xx**2 / 9.0 + yy**2 / 6.0 + zz**2 / 4.0) / 2.0)
    return _smooth_volume(size, seed=5) + 0.2 * body


def test_calibrated_z_is_unit_variance_for_a_compact_template(workspace):
    """The bug this guards against: sigma is a spread about the orientation mean.

    A search's statistics are the mean and standard deviation over its orientations
    at each pixel. A compact template's orientation-averaged projection holds a
    fraction f of each projection's noise variance, and the mean takes it out of
    sigma. A level read off sigma^2 (periodograms weighted by 1 / sigma^2) then
    gives refined z with a spread of about sqrt(1 - f); the calibrated level gives
    1.
    """
    base = _workspace_kwargs(workspace, 24)
    size = int(base["projective_filters"].shape[-2])
    num, box = 96, 24
    pad = base["template_dft"].shape[0] / size
    template_dft = volume_to_rfft_fourier_slice(_compact_volume(size), pad_factor=pad)

    def spectrum_fn(k):
        return 0.7 + 2.0 * k

    images = _coloured_noise(num, box, spectrum_fn, seed=4)
    kwargs = {
        **base,
        "particle_stack_dft": images,
        "template_dft": template_dft,
        "projective_filters": base["projective_filters"][:1].expand(num, -1, -1),
        "defocus_u": base["defocus_u"][:1].expand(num),
        "defocus_v": base["defocus_v"][:1].expand(num),
        "defocus_angle": base["defocus_angle"][:1].expand(num),
    }
    radius = (
        torch.fft.fftfreq(size)[:, None] ** 2 + torch.fft.rfftfreq(size)[None] ** 2
    ).sqrt()
    exact = spectrum_fn(radius).expand(num, -1, -1)

    # the search: its own scale (x 3), statistics over many orientations per pixel
    search = 3.0 * _centre_correlations(
        kwargs, exact, null_orientation_euler_angles(1024, seed=11)
    )
    mean, sigma = search.mean(dim=0), search.std(dim=0, correction=0)
    coherent = float(mean.square().mean() / (sigma.square() + mean.square()).mean())
    assert coherent > 0.1  # compact enough to matter

    old = estimate_noise_spectra(
        images, (size, size), weights=1.0 / sigma.square().float()
    )
    new = calibrate_noise_spectra(
        old,
        images,
        template_dft,
        kwargs["projective_filters"],
        kwargs["defocus_u"],
        kwargs["defocus_v"],
        kwargs["defocus_angle"],
        kwargs["ctf_kwargs"],
        sigma.float(),
        null_orientation_euler_angles(1024, seed=12),
    )
    # the orientation-averaged part's spread over a finite orientation set is common
    # to all boxes, ~(f / (1 - f)) sqrt(2 / K) in z^2: 1024 orientations each
    held_out = null_orientation_euler_angles(1024, seed=13)

    def z_spread(spectra):
        cc = _centre_correlations(kwargs, spectra, held_out)
        return float(((cc - mean) / sigma).std())

    narrow = z_spread(old)
    assert narrow < 1.0 - coherent / 4
    assert z_spread(new) == pytest.approx(1.0, abs=0.03)
