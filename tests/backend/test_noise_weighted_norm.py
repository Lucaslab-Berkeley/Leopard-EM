"""Noise-weighted projection normalization (refine template).

With a non-flat whitened image spectrum the sum-of-squares normalization leaves the
correlation's noise variance off 1; normalizing by the noise-weighted power
``sum_k W_k |P_k|^2 S_k / (h w)`` makes it 1. Both refine backends, the FFT centering,
the local statistics and the differentiable re-score must use the same norm.
"""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
import roma
import torch

from leopard_em.backend.core_refine_template import (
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
)
from leopard_em.backend.utils import noise_weighted_power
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
    # doubling the statistics' sigma quarters the reference spectrum
    doubled = manager.noise_spectra({**kwargs, "corr_std": 2 * kwargs["corr_std"]})
    torch.testing.assert_close(doubled, spectra / 4)
    # pooled per micrograph: the workspace interleaves two micrographs
    paths = list(manager.particle_stack["micrograph_path"])
    for i in range(num):
        for j in range(num):
            same = torch.equal(spectra[i], spectra[j])
            assert same == (paths[i] == paths[j])


def test_radial_filters_helper_is_shared():
    """Guard: the helpers imported from test_refine_gemm keep their shapes."""
    assert _radial_filters().shape == (NUM_FILTERS, SIZE, SIZE // 2 + 1)
