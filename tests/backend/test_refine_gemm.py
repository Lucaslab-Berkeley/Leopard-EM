"""Tests for the GEMM refine backend and the unified, differentiable refine API.

The GEMM scoring must reproduce the FFT engine's normalized cross-correlation, so most
tests compare the two directly on small CPU problems.
"""

from unittest.mock import patch

import pytest
import roma
import torch

from leopard_em.backend.core_refine_template import (
    core_refine_template,
    local_correlation_statistics,
    null_orientation_euler_angles,
)
from leopard_em.backend.cross_correlation import (
    do_batched_orientation_cross_correlate_cpu,
)
from leopard_em.backend.refine_gemm import (
    _window,
    build_filter_operands,
    build_shift_operands,
    gemm_search_particle,
    normalize_gemm_correlation,
    reference_slice_operands,
    score_hypotheses,
)
from leopard_em.backend.slice_kernels import (
    TritonSliceExtractor,
    can_use_triton_slices,
)
from leopard_em.pydantic_models.config import (
    ComputationalConfigRefine,
    DefocusSearchConfig,
    MovieConfig,
    PixelSizeSearchConfig,
    PositionRefinementConfig,
    PreprocessingFilters,
    RefineOrientationConfig,
)
from leopard_em.pydantic_models.data_structures import export_particle_stack
from leopard_em.pydantic_models.managers import RefineTemplateManager
from leopard_em.utils.fourier_slice import (
    extract_template_fourier_slices,
    volume_to_rfft_fourier_slice,
)

SIZE = 16  # template
BOX = 24  # particle image
ODD_BOX = 25  # odd particle box (#168)
CROP = BOX - SIZE + 1
NUM_ORIENT = 5
NUM_FILTERS = 6


def _smooth_volume(size: int = SIZE, seed: int = 0) -> torch.Tensor:
    """Band-limited random volume (like a real template)."""
    gen = torch.Generator().manual_seed(seed)
    k = torch.fft.fftfreq(size)
    lowpass = torch.exp(
        -(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
        / (2 * 0.12**2)
    )
    noise = torch.randn((size,) * 3, generator=gen)
    return torch.fft.ifftn(torch.fft.fftn(noise) * lowpass).real


def _radial_filters(num: int = NUM_FILTERS, size: int = SIZE) -> torch.Tensor:
    """Centrosymmetric RFFT filters, like CTF * whitening filters."""
    radius = (
        torch.fft.fftfreq(size)[:, None] ** 2 + torch.fft.rfftfreq(size)[None] ** 2
    ).sqrt()
    return torch.stack([torch.cos(7 * radius * (i + 1)) ** 2 + 0.1 for i in range(num)])


def _problem(pad_factor: float, seed: int = 0, box: int = BOX) -> dict:
    gen = torch.Generator().manual_seed(seed)
    volume = _smooth_volume(seed=seed)
    image = torch.randn((box, box), generator=gen)
    rotations = roma.random_rotmat(NUM_ORIENT, device=None)
    return {
        "template_dft": volume_to_rfft_fourier_slice(volume, pad_factor=pad_factor),
        "image": image,
        "image_dft": torch.fft.rfftn(image),
        "rotations": rotations,
        "filters": _radial_filters(),
    }


def _fft_engine_cc(problem: dict) -> torch.Tensor:
    """FFT-engine correlation over the valid crop, shape (O, F, crop * crop)."""
    box = problem["image"].shape[-1]
    crop = box - SIZE + 1
    filters = problem["filters"].reshape(2, 3, SIZE, SIZE // 2 + 1)  # (n_px, n_def)
    cc = do_batched_orientation_cross_correlate_cpu(
        image_dft=problem["image_dft"],
        template_dft=problem["template_dft"],
        rotation_matrices=problem["rotations"],
        projective_filters=filters,
        image_shape_real=(box, box),  # the RFFT width can't tell an odd box
    )[..., :crop, :crop]
    return cc.permute(2, 0, 1, 3, 4).reshape(NUM_ORIENT, NUM_FILTERS, -1)


def _all_shifts(crop: int = CROP) -> torch.Tensor:
    grid = torch.meshgrid(torch.arange(crop), torch.arange(crop), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 2)


@pytest.mark.parametrize("box", [BOX, ODD_BOX])
@pytest.mark.parametrize("pad_factor", [1.0, 2.0])
def test_gemm_correlation_matches_fft_engine(pad_factor, box):
    torch.manual_seed(0)
    problem = _problem(pad_factor, box=box)
    reference = _fft_engine_cc(problem)

    filter_ops = build_filter_operands(problem["filters"], (SIZE, SIZE))
    shift_ops = build_shift_operands(
        problem["image"], _all_shifts(box - SIZE + 1), filter_ops, (SIZE, SIZE)
    )
    x_cat, x_pow = reference_slice_operands(problem["template_dft"], (SIZE, SIZE))(
        problem["rotations"]
    )
    raw = (x_cat @ shift_ops.b_raw).reshape(NUM_ORIENT, NUM_FILTERS, -1)
    cc = normalize_gemm_correlation(
        raw,
        x_cat @ filter_ops.b_edge,
        x_pow @ filter_ops.b_pow,
        shift_ops.patch_sums,
        problem["image_dft"][0, 0].real,
        (SIZE, SIZE),
        (box, box),
    )

    torch.testing.assert_close(cc, reference, atol=1e-5 * reference.abs().max(), rtol=0)


@pytest.mark.parametrize("box", [BOX, ODD_BOX])
def test_score_hypotheses_matches_fft_engine(box):
    torch.manual_seed(1)
    problem = _problem(2.0, box=box)
    reference = _fft_engine_cc(problem)
    crop = box - SIZE + 1

    filter_idx = torch.tensor([0, 1, 2, 5, 3])
    positions = torch.tensor([[0, 0], [8, 8], [3, 7], [5, 0], [1, 2]])
    cc = score_hypotheses(
        template_dft=problem["template_dft"],
        rotation_matrices=problem["rotations"],
        filters=problem["filters"][filter_idx],
        particle_images_dft=problem["image_dft"].expand(NUM_ORIENT, -1, -1),
        positions=positions,
    )

    expected = reference[
        torch.arange(NUM_ORIENT), filter_idx, positions[:, 0] * crop + positions[:, 1]
    ]
    torch.testing.assert_close(cc, expected, atol=1e-5 * expected.abs().max(), rtol=0)


def _search(problem, corr_mean, corr_std, center, radius, batch=2):
    return gemm_search_particle(
        slice_operands=reference_slice_operands(problem["template_dft"], (SIZE, SIZE)),
        rotation_matrices=problem["rotations"],
        image=problem["image"],
        image_sum=problem["image_dft"][0, 0].real,
        filters=problem["filters"],
        corr_mean=corr_mean,
        corr_std=corr_std,
        center=center,
        shift_search_radius=radius,
        orientation_batch_size=batch,
    )


def test_gemm_search_full_crop_finds_global_argmax():
    torch.manual_seed(2)
    problem = _problem(2.0)
    gen = torch.Generator().manual_seed(3)
    corr_mean = torch.randn((CROP, CROP), generator=gen) * 0.1
    corr_std = torch.rand((CROP, CROP), generator=gen) + 0.5

    reference = _fft_engine_cc(problem)
    z_ref = (reference - corr_mean.reshape(-1)) / corr_std.reshape(-1)
    o_i, f_i, s_i = torch.unravel_index(z_ref.argmax(), z_ref.shape)

    best = _search(problem, corr_mean, corr_std, (CROP // 2, CROP // 2), None)

    assert (best.angle_idx, best.filter_idx) == (int(o_i), int(f_i))
    assert (best.pos_y, best.pos_x) == (int(s_i) // CROP, int(s_i) % CROP)
    assert best.z_score == pytest.approx(float(z_ref.max()), rel=1e-5)
    assert best.cross_correlation == pytest.approx(
        float(reference[o_i, f_i, s_i]), rel=1e-5
    )


@pytest.mark.parametrize(
    ("target", "start"),
    [
        ((4, 6), (3, 4)),  # reached by re-centering the window
        ((1, 7), (6, 1)),  # too far: falls back to the whole crop
    ],
)
def test_gemm_window_recenters_toward_the_peak(target, start):
    torch.manual_seed(4)
    problem = _problem(2.0)
    # A z-score landscape that rises steadily toward 'target' and dominates the
    # correlation, so the best position is 'target' whatever the orientation
    ys, xs = torch.meshgrid(torch.arange(CROP), torch.arange(CROP), indexing="ij")
    distance = ((ys - target[0]) ** 2 + (xs - target[1]) ** 2).float().sqrt()
    corr_mean = 100.0 * distance
    corr_std = torch.ones((CROP, CROP))

    best = _search(problem, corr_mean, corr_std, start, radius=1)

    assert (best.pos_y, best.pos_x) == target


@pytest.mark.parametrize(
    ("center", "radius", "crop", "expected"),
    [
        ((4, 4), 1, (9, 9), (3, 5, 3, 5)),
        ((0, 8), 1, (9, 9), (0, 2, 6, 8)),  # shifted to stay inside the crop
        ((4, 4), 4, (9, 9), (0, 8, 0, 8)),  # odd crop: 2r + 1 == n covers it
        ((3, 3), 3, (6, 6), (0, 5, 0, 5)),  # even crop (odd box) is covered too
        ((3, 3), 2, (6, 6), (1, 5, 1, 5)),  # 5 of 6: a real window
        ((3, 0), 2, (6, 10), (1, 5, 0, 4)),
    ],
)
def test_gemm_window_bounds(center, radius, crop, expected):
    assert _window(center, radius, crop) == expected


def test_gemm_zero_radius_searches_only_the_start():
    torch.manual_seed(4)
    problem = _problem(2.0)
    # The z-score peak is far from the start; a zero-radius window must not move to
    # it (re-centering a one-pixel window, then falling back to the whole crop)
    ys, xs = torch.meshgrid(torch.arange(CROP), torch.arange(CROP), indexing="ij")
    distance = ((ys - 1) ** 2 + (xs - 7) ** 2).float().sqrt()
    corr_mean = 100.0 * distance
    corr_std = torch.ones((CROP, CROP))

    reference = reference_slice_operands(problem["template_dft"], (SIZE, SIZE))
    calls = []

    def counted(rotation_matrices):
        calls.append(rotation_matrices.shape[0])
        return reference(rotation_matrices)

    start = (6, 1)
    best = gemm_search_particle(
        slice_operands=counted,
        rotation_matrices=problem["rotations"],
        image=problem["image"],
        image_sum=problem["image_dft"][0, 0].real,
        filters=problem["filters"],
        corr_mean=corr_mean,
        corr_std=corr_std,
        center=start,
        shift_search_radius=0,
        orientation_batch_size=NUM_ORIENT,
    )

    assert (best.pos_y, best.pos_x) == start
    assert calls == [NUM_ORIENT]  # a single pass over the orientations


def test_score_hypotheses_gradient_matches_finite_differences():
    torch.manual_seed(5)
    problem = _problem(2.0)
    template_dft = problem["template_dft"].clone().requires_grad_()
    positions = torch.tensor([[2, 3]] * NUM_ORIENT)
    inputs = {
        "rotation_matrices": problem["rotations"],
        "filters": problem["filters"][:NUM_ORIENT],
        "particle_images_dft": problem["image_dft"].expand(NUM_ORIENT, -1, -1),
        "positions": positions,
    }
    with torch.enable_grad():
        score_hypotheses(template_dft=template_dft, **inputs).sum().backward()
    assert template_dft.grad is not None

    gen = torch.Generator().manual_seed(6)
    direction = torch.complex(
        torch.randn(template_dft.shape, generator=gen),
        torch.randn(template_dft.shape, generator=gen),
    )
    direction *= problem["template_dft"].abs().mean() / direction.abs().mean()
    eps = 1e-2
    plus = score_hypotheses(
        template_dft=problem["template_dft"] + eps * direction, **inputs
    )
    minus = score_hypotheses(
        template_dft=problem["template_dft"] - eps * direction, **inputs
    )
    numeric = float((plus.sum() - minus.sum()) / (2 * eps))
    # d/de f(x + e v) = Re <conj(grad), v> for complex inputs
    analytic = float((template_dft.grad.conj() * direction).real.sum())
    assert analytic == pytest.approx(numeric, rel=2e-2)


#########################################################
### End-to-end core_refine_template on a CPU workspace ###
#########################################################


def _workspace_manager(
    workspace, box: int | None = None, apply_global_filtering: bool = True
) -> RefineTemplateManager:
    workspace.df["refined_relative_defocus"] = 0.0
    stack = export_particle_stack(
        workspace.df,
        str(workspace.root / "stack.h5"),
        extracted_box_size=(box, box) if box else workspace.extracted_box_size,
        original_template_size=workspace.original_template_size,
    )
    manager = RefineTemplateManager(
        template_volume_path=str(workspace.template_path),
        particle_stack=stack,
        defocus_refinement_config=DefocusSearchConfig(
            enabled=True, defocus_min=-200.0, defocus_max=200.0, defocus_step=200.0
        ),
        pixel_size_refinement_config=PixelSizeSearchConfig(enabled=False),
        orientation_refinement_config=RefineOrientationConfig(
            enabled=True,
            psi_step_coarse=4.0,
            psi_step_fine=2.0,
            theta_step_coarse=4.0,
            theta_step_fine=2.0,
        ),
        preprocessing_filters=PreprocessingFilters(),
        computational_config=ComputationalConfigRefine(gpu_ids="cpu"),
        movie_config=MovieConfig(enabled=False),
        apply_global_filtering=apply_global_filtering,
    )
    return manager


def _workspace_kwargs(
    workspace, box: int | None = None, apply_global_filtering: bool = True
) -> dict:
    manager = _workspace_manager(workspace, box, apply_global_filtering)
    return manager.make_backend_core_function_kwargs(prefer_refined_angles=False)


INDEX_KEYS = (
    "angle_idx",
    "refined_pos_y",
    "refined_pos_x",
    "refined_defocus_offset",
    "refined_euler_angles",
)
SCORE_KEYS = ("refined_z_score", "refined_cross_correlation")


@pytest.mark.parametrize("box", [None, 21])  # the workspace's 20 and an odd box
def test_core_refine_template_backends_agree(workspace, box):
    kwargs = _workspace_kwargs(workspace, box)
    if box is not None:
        assert kwargs["particle_stack_dft"].shape[-2:] == (box, box // 2 + 1)
    crop = kwargs["corr_mean"].shape[-1]
    assert crop > 3  # so a radius-1 window is smaller than the crop

    results = {
        "fft": core_refine_template(**kwargs, backend="fft"),
        "gemm_full": core_refine_template(
            **kwargs, backend="gemm", shift_search_radius=None, fft_centering=False
        ),
        # A window covering the whole crop must give the same answer
        "gemm_covering_window": core_refine_template(
            **kwargs, backend="gemm", shift_search_radius=crop // 2, fft_centering=True
        ),
    }
    expected = results["fft"]
    assert set(results["gemm_full"]) == set(expected)
    for name in ("gemm_full", "gemm_covering_window"):
        result = results[name]
        for key in (
            "angle_idx",
            "refined_pos_y",
            "refined_pos_x",
            "refined_defocus_offset",
            "refined_euler_angles",
        ):
            torch.testing.assert_close(result[key], expected[key], msg=f"{name} {key}")
        for key in ("refined_z_score", "refined_cross_correlation"):
            torch.testing.assert_close(
                result[key], expected[key], rtol=1e-4, atol=1e-4, msg=f"{name} {key}"
            )

    # A smaller window searches a subset of the hypotheses: never a better z-score,
    # and the same answer whenever it found the global position
    window = core_refine_template(
        **kwargs, backend="gemm", shift_search_radius=1, fft_centering=True
    )
    assert (window["refined_z_score"] <= expected["refined_z_score"] + 1e-4).all()
    found = (window["refined_pos_y"] == expected["refined_pos_y"]) & (
        window["refined_pos_x"] == expected["refined_pos_x"]
    )
    torch.testing.assert_close(
        window["refined_z_score"][found],
        expected["refined_z_score"][found],
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize("box", [None, 21])  # the workspace's 20 and an odd box
def test_backends_agree_with_local_statistics(workspace, box):
    """#167 on GEMM: per-particle filters and statistics, the same in both backends.

    Particles are filtered one by one (``apply_global_filtering=False``) and each is
    z-scored with its own correlation mean and std over random null orientations.
    """
    kwargs = _workspace_kwargs(workspace, box, apply_global_filtering=False)
    null_angles = null_orientation_euler_angles(32)
    crop = kwargs["corr_mean"].shape[-1]

    fft = core_refine_template(**kwargs, backend="fft", null_euler_angles=null_angles)
    gemm = {
        "gemm_full": core_refine_template(
            **kwargs,
            backend="gemm",
            shift_search_radius=None,
            fft_centering=False,
            null_euler_angles=null_angles,
        ),
        "gemm_covering_window": core_refine_template(
            **kwargs,
            backend="gemm",
            shift_search_radius=crop // 2,
            null_euler_angles=null_angles,
        ),
    }
    for name, result in gemm.items():
        assert set(result) == set(fft)
        for key in INDEX_KEYS:
            torch.testing.assert_close(result[key], fft[key], msg=f"{name} {key}")
        for key in SCORE_KEYS:
            torch.testing.assert_close(
                result[key], fft[key], rtol=1e-4, atol=1e-4, msg=f"{name} {key}"
            )

    # The z-scores are on the particles' own scale, not the search's
    search = core_refine_template(**kwargs, backend="fft")
    assert not torch.allclose(search["refined_z_score"], fft["refined_z_score"])
    for n in range(kwargs["particle_stack_dft"].shape[0]):
        mean, std = local_correlation_statistics(
            particle_image_dft=kwargs["particle_stack_dft"][n],
            template_dft=kwargs["template_dft"],
            null_euler_angles=null_angles,
            defocus_u=kwargs["defocus_u"][n],
            defocus_v=kwargs["defocus_v"][n],
            defocus_angle=kwargs["defocus_angle"][n],
            ctf_kwargs=kwargs["ctf_kwargs"],
            projective_filter=kwargs["projective_filters"][n],
            batch_size=8,
            mag_matrix=kwargs.get("mag_matrix"),
        )
        expected_z = (fft["refined_cross_correlation"][n] - mean[0, 0]) / std[0, 0]
        for result in (fft, *gemm.values()):
            torch.testing.assert_close(
                result["refined_z_score"][n], expected_z, rtol=1e-4, atol=1e-4
            )

    # The default FFT-centered +/- 2 px window never beats the whole crop
    window = core_refine_template(
        **kwargs, backend="gemm", null_euler_angles=null_angles
    )
    assert (window["refined_z_score"] <= fft["refined_z_score"] + 1e-4).all()


@pytest.mark.parametrize("backend", ["gemm", "fft"])
def test_differentiable_rescore_uses_local_statistics(workspace, backend):
    kwargs = _workspace_kwargs(workspace, 21, apply_global_filtering=False)
    kwargs["null_euler_angles"] = null_orientation_euler_angles(16)
    plain = core_refine_template(**kwargs, backend=backend)

    template_dft = kwargs["template_dft"].clone().requires_grad_()
    with torch.enable_grad():
        result = core_refine_template(
            **{**kwargs, "template_dft": template_dft}, backend=backend
        )
        result["refined_z_score"].sum().backward()

    torch.testing.assert_close(result["angle_idx"], plain["angle_idx"])
    torch.testing.assert_close(
        result["refined_z_score"].detach(),
        plain["refined_z_score"],
        rtol=1e-4,
        atol=1e-4,
    )
    assert template_dft.grad is not None
    assert torch.isfinite(template_dft.grad).all()


@pytest.mark.parametrize(
    ("apply_global_filtering", "orientations", "expected"),
    [(False, 8, 8), (False, 0, None), (True, 8, None)],
)
def test_manager_passes_local_statistics_orientations(
    workspace, apply_global_filtering, orientations, expected
):
    manager = _workspace_manager(workspace, 21, apply_global_filtering)
    manager.local_statistics_orientations = orientations
    with patch(
        "leopard_em.pydantic_models.managers.refine_template_manager."
        "core_refine_template",
        return_value={"refined_z_score": torch.zeros(1)},
    ) as core:
        for use_differentiable in (False, True):
            manager.get_refine_result({}, use_differentiable=use_differentiable)
    for call in core.call_args_list:
        null_angles = call.kwargs.get("null_euler_angles")
        if expected is None:
            assert null_angles is None
        else:
            torch.testing.assert_close(
                null_angles, null_orientation_euler_angles(expected)
            )


def test_core_refine_template_is_differentiable(workspace):
    kwargs = _workspace_kwargs(workspace)
    plain = core_refine_template(**kwargs)
    assert not plain["refined_z_score"].requires_grad

    template_dft = kwargs["template_dft"].clone().requires_grad_()
    with torch.enable_grad():
        result = core_refine_template(**{**kwargs, "template_dft": template_dft})
        result["refined_z_score"].sum().backward()

    # Same search result; the re-scored values carry gradients
    torch.testing.assert_close(result["angle_idx"], plain["angle_idx"])
    torch.testing.assert_close(
        result["refined_z_score"].detach(),
        plain["refined_z_score"],
        rtol=1e-4,
        atol=1e-4,
    )
    assert template_dft.grad is not None
    assert torch.isfinite(template_dft.grad).all()
    assert template_dft.grad.abs().sum() > 0


def test_core_differentiable_refine_is_a_deprecated_alias(workspace):
    from leopard_em.backend import core_differentiable_refine

    kwargs = _workspace_kwargs(workspace)
    with pytest.warns(DeprecationWarning, match="core_refine_template"):
        result = core_differentiable_refine(**kwargs)
    torch.testing.assert_close(
        result["angle_idx"], core_refine_template(**kwargs)["angle_idx"]
    )


@pytest.mark.parametrize("local_statistics", [False, True])
@pytest.mark.parametrize("backend", ["gemm", "fft"])
def test_core_refine_template_particle_batches_match_one_pass(
    workspace, backend, local_statistics
):
    kwargs = _workspace_kwargs(workspace, apply_global_filtering=not local_statistics)
    if local_statistics:
        kwargs["null_euler_angles"] = null_orientation_euler_angles(8)
    num_particles = kwargs["particle_stack_dft"].shape[0]
    assert num_particles > 2  # so a batch of 2 leaves a partial last chunk

    expected = core_refine_template(**kwargs, backend=backend)
    for particle_batch_size in (1, 2, num_particles + 5):
        result = core_refine_template(
            **kwargs, backend=backend, particle_batch_size=particle_batch_size
        )
        assert set(result) == set(expected)
        for key, value in expected.items():
            torch.testing.assert_close(
                result[key], value, msg=f"batch of {particle_batch_size}: {key}"
            )


def test_core_refine_template_rejects_bad_options(workspace):
    kwargs = _workspace_kwargs(workspace)
    with pytest.raises(ValueError, match="backend"):
        core_refine_template(**kwargs, backend="streamed")
    with pytest.raises(ValueError, match="shift_search_radius"):
        core_refine_template(**kwargs, shift_search_radius=-1)
    with pytest.raises(ValueError, match="particle_batch_size"):
        core_refine_template(**kwargs, particle_batch_size=0)


def test_refine_config_backend_and_position_defaults():
    assert ComputationalConfigRefine().backend == "gemm"
    for alias in ("batched", "streamed", "fft"):
        assert ComputationalConfigRefine(backend=alias).backend == "fft"
    config = PositionRefinementConfig()
    assert (config.shift_search_radius, config.fft_centering) == (2, True)
    assert (
        PositionRefinementConfig(shift_search_radius=None).shift_search_radius is None
    )
    with pytest.raises(ValueError):
        PositionRefinementConfig(shift_search_radius=-1)


#####################################
### Triton slice kernel (CUDA only) ###
#####################################

requires_triton = pytest.mark.skipif(
    not can_use_triton_slices(
        torch.zeros((2, 2, 2), dtype=torch.complex64, device="cuda")
        if torch.cuda.is_available()
        else torch.zeros((2, 2, 2), dtype=torch.complex64)
    ),
    reason="needs CUDA and Triton",
)


@requires_triton
@pytest.mark.parametrize("pad_factor", [1.0, 2.0])
def test_triton_slices_match_torch_fourier_slice(pad_factor):
    device = torch.device("cuda")
    template_dft = volume_to_rfft_fourier_slice(
        _smooth_volume(32).to(device), pad_factor=pad_factor
    )
    rotations = roma.random_rotmat(64, device=device)
    padded = template_dft.shape[0]

    ours = TritonSliceExtractor(template_dft, (padded, padded))(rotations)
    reference = torch.fft.ifftshift(
        extract_template_fourier_slices(template_dft, rotations, (padded, padded)),
        dim=(-2,),
    )

    # torch-fourier-slice drops a sample now and then exactly at the volume
    # boundary (see slice_kernels docs); everything else agrees to round-off
    error = (ours - reference).abs()
    scale = reference.abs().max()
    boundary_drops = (reference == 0) & (ours != 0)
    assert boundary_drops.sum() <= 0.001 * reference.numel()
    assert error[~boundary_drops].max() <= 1e-5 * scale


@requires_triton
def test_triton_and_reference_gemm_search_agree():
    device = torch.device("cuda")
    torch.manual_seed(7)
    problem = {k: v.to(device) for k, v in _problem(2.0).items()}
    template_dft = problem["template_dft"]
    extractor = TritonSliceExtractor(template_dft, (SIZE, SIZE))
    reference_ops = reference_slice_operands(template_dft, (SIZE, SIZE))

    from leopard_em.backend.refine_gemm import (  # pylint: disable=C0415
        prepare_slices_for_scoring,
        slices_to_operands,
    )

    x_triton, p_triton = slices_to_operands(
        prepare_slices_for_scoring(extractor(problem["rotations"]), rows_centered=False)
    )
    x_ref, p_ref = reference_ops(problem["rotations"])
    torch.testing.assert_close(x_triton, x_ref, atol=1e-4 * x_ref.abs().max(), rtol=0)
    torch.testing.assert_close(p_triton, p_ref, atol=1e-4 * p_ref.abs().max(), rtol=0)
