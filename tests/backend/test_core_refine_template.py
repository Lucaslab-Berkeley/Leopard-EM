"""Characterization tests for the refine-template per-particle reducer.

These lock the behavior of ``_reduce_refine_best_zscore`` on deterministic synthetic
correlation batches so that backend refactors (e.g. moving z-score computation
out of the batch generator and into the reducer) provably do not change the
refined statistics. Runs on CPU; no GPU or downloaded data required, except for the
device-restore test, which needs 2+ GPUs and is skipped otherwise.
"""

from unittest.mock import patch

import pytest
import torch

from leopard_em.backend.core_refine_template import (
    _reduce_refine_best_zscore,
    core_refine_template,
)
from leopard_em.utils.fourier_slice import volume_to_rfft_fourier_slice

# Shapes for the synthetic search space.
N_PX, N_DEF, CROP_H, CROP_W = 2, 3, 4, 5
BATCH_SIZES = (3, 2)  # two orientation batches, 5 offsets total


def _build_synthetic_batches() -> tuple[list[tuple], torch.Tensor, torch.Tensor]:
    """Build deterministic correlation batches in the post-refactor tuple format.

    Returns the batch list ``(start_idx, angle_offsets, cross_correlation,
    crop_h, crop_w)`` (no pre-computed z-score) plus the ``corr_mean`` and
    ``corr_std`` maps. The RNG draw order is fixed so the result is reproducible.
    """
    torch.manual_seed(0)
    corr_mean = torch.randn(CROP_H, CROP_W)
    corr_std = torch.rand(CROP_H, CROP_W) + 0.5  # strictly positive
    euler_offsets = torch.randn(sum(BATCH_SIZES), 3)

    batches = []
    start = 0
    for batch_size in BATCH_SIZES:
        cross_correlation = torch.randn(N_PX, N_DEF, batch_size, CROP_H, CROP_W)
        batches.append(
            (
                start,
                euler_offsets[start : start + batch_size],
                cross_correlation,
                CROP_H,
                CROP_W,
            )
        )
        start += batch_size

    return batches, corr_mean, corr_std


def test_reduce_refine_best_zscore_matches_snapshot():
    """The reducer reproduces the pre-refactor refined statistics exactly.

    Expected values were captured from the original implementation (which
    pre-computed z-score inside the batch generator) on the same synthetic data,
    except ``max_cc``: it used to be the largest correlation in the batch holding the
    best z-score, and is now the correlation at the best hypothesis.
    """
    batches, corr_mean, corr_std = _build_synthetic_batches()
    defocus_offsets = torch.tensor([-10.0, 0.0, 10.0])  # len N_DEF
    pixel_size_offsets = torch.tensor([-0.01, 0.01])  # len N_PX

    result = _reduce_refine_best_zscore(
        iter(batches),
        corr_mean=corr_mean,
        corr_std=corr_std,
        defocus_offsets=defocus_offsets,
        pixel_size_offsets=pixel_size_offsets,
    )

    def _val(key: str) -> float:
        value = result[key]
        return value.item() if torch.is_tensor(value) else value

    # The cross-correlation at the best hypothesis (pixel size 1, defocus 1, angle 2
    # in the first batch, position (1, 0)); not the largest one in that batch.
    assert _val("max_cc") == batches[0][2][1, 1, 2, 1, 0].item()
    assert _val("max_cc") == 2.63523530960083
    assert _val("max_z_score") == 5.6347527503967285
    assert _val("refined_phi_offset") == -2.2187793254852295
    assert _val("refined_theta_offset") == 0.2589845359325409
    assert _val("refined_psi_offset") == -1.0297021865844727
    assert _val("refined_defocus_offset") == 0.0
    assert _val("refined_pixel_size_offset") == 0.009999999776482582
    assert _val("refined_pos_y") == 1
    assert _val("refined_pos_x") == 0
    assert _val("angle_idx") == 2
    assert _val("defocus_idx") == 1
    assert _val("pixel_size_idx") == 1


def _minimal_refine_kwargs(num_particles: int = 2) -> dict:
    """Build minimal CPU tensors accepted by ``core_refine_template``."""
    img_h, img_w = 8, 5  # RFFT width
    tmpl_h, tmpl_w = 4, 3
    crop_h = img_h - tmpl_h + 1
    crop_w = (2 * (img_w - 1)) - (2 * (tmpl_w - 1)) + 1
    return {
        "particle_stack_dft": torch.randn(num_particles, img_h, img_w),
        "template_dft": torch.randn(4, tmpl_h, tmpl_w),
        "euler_angles": torch.zeros(num_particles, 3),
        "euler_angle_offsets": torch.zeros(1, 3),
        "defocus_offsets": torch.zeros(1),
        "defocus_u": torch.zeros(num_particles),
        "defocus_v": torch.zeros(num_particles),
        "defocus_angle": torch.zeros(num_particles),
        "pixel_size_offsets": torch.zeros(1),
        "corr_mean": torch.zeros(num_particles, crop_h, crop_w),
        "corr_std": torch.ones(num_particles, crop_h, crop_w),
        "ctf_kwargs": {},
        "projective_filters": torch.ones(num_particles, tmpl_h, tmpl_w),
        "batch_size": 1,
    }


def _fake_single_gpu_result(num_particles: int = 2) -> dict:
    """Numpy payload matching ``_core_refine_template_single_gpu`` output."""
    return {
        "refined_cross_correlation": torch.zeros(num_particles).numpy(),
        "refined_z_score": torch.ones(num_particles).numpy(),
        "refined_euler_angles": torch.zeros(num_particles, 3).numpy(),
        "refined_defocus_offset": torch.zeros(num_particles).numpy(),
        "refined_pixel_size_offset": torch.zeros(num_particles).numpy(),
        "refined_pos_y": torch.zeros(num_particles).numpy(),
        "refined_pos_x": torch.zeros(num_particles).numpy(),
        "particle_indices": torch.arange(num_particles).numpy(),
        "angle_idx": torch.zeros(num_particles, dtype=torch.long).numpy(),
    }


def test_core_refine_template_single_device_runs_in_process():
    """Single-GPU refine must not spawn a child process (avoids CUDA IPC errors)."""
    num_particles = 2
    kwargs = _minimal_refine_kwargs(num_particles)
    fake = _fake_single_gpu_result(num_particles)

    def _in_process(result_dict, device_id, **_kwargs):
        result_dict[device_id] = fake

    with (
        patch("leopard_em.backend.distributed.run_multiprocess_jobs") as mock_mp,
        patch(
            "leopard_em.backend.core_refine_template._core_refine_template_single_gpu",
            side_effect=_in_process,
        ) as mock_single,
    ):
        result = core_refine_template(device=torch.device("cpu"), **kwargs)

    mock_mp.assert_not_called()
    mock_single.assert_called_once()
    assert result["refined_z_score"].shape == (num_particles,)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2+ CUDA devices to tell the caller's device from the worker's",
)
def test_core_refine_template_single_device_restores_current_cuda_device():
    """Refining in-process on cuda:1 must leave the caller's current device as-is."""
    num_particles = 2
    kwargs = _minimal_refine_kwargs(num_particles)
    fake = _fake_single_gpu_result(num_particles)
    worker_devices = []

    def _sets_device(result_dict, device_id, device, **_kwargs):
        torch.cuda.set_device(device)  # same call the real worker makes
        worker_devices.append(torch.cuda.current_device())
        result_dict[device_id] = fake

    torch.cuda.set_device(0)
    with patch(
        "leopard_em.backend.core_refine_template._core_refine_template_single_gpu",
        side_effect=_sets_device,
    ):
        core_refine_template(device=torch.device("cuda", 1), **kwargs)

    assert worker_devices == [1]
    assert torch.cuda.current_device() == 0


def test_core_refine_template_multi_device_uses_multiprocess():
    """Multi-GPU refine still dispatches through ``run_multiprocess_jobs``."""
    num_particles = 2
    kwargs = _minimal_refine_kwargs(num_particles)
    fake = _fake_single_gpu_result(num_particles)

    with (
        patch(
            "leopard_em.backend.distributed.run_multiprocess_jobs",
            return_value={0: fake},
        ) as mock_mp,
        patch(
            "leopard_em.backend.core_refine_template._core_refine_template_single_gpu"
        ) as mock_single,
    ):
        result = core_refine_template(
            device=[torch.device("cpu"), torch.device("cpu")],
            **kwargs,
        )

    mock_mp.assert_called_once()
    mock_single.assert_not_called()
    assert result["refined_z_score"].shape == (num_particles,)


if __name__ == "__main__":
    test_reduce_refine_best_zscore_matches_snapshot()
    test_core_refine_template_single_device_runs_in_process()
    test_core_refine_template_multi_device_uses_multiprocess()


TEMPLATE_SIZE = 16


def _pinned_peak_kwargs(box: int, peak: tuple[int, int]) -> dict:
    """One particle whose z-score peak is forced to crop index ``peak``.

    A deep dip in ``corr_mean`` at ``peak`` makes it the best z-score whatever the
    correlation, so the reported offset can be checked against the crop geometry.
    """
    torch.manual_seed(0)
    crop = box - TEMPLATE_SIZE + 1
    corr_mean = torch.zeros(1, crop, crop)
    corr_mean[0, peak[0], peak[1]] = -1e6
    volume = torch.randn(TEMPLATE_SIZE, TEMPLATE_SIZE, TEMPLATE_SIZE)
    return {
        "particle_stack_dft": torch.fft.rfftn(torch.randn(1, box, box), dim=(-2, -1)),
        "template_dft": volume_to_rfft_fourier_slice(volume),
        "euler_angles": torch.zeros(1, 3),
        "euler_angle_offsets": torch.zeros(1, 3),
        "defocus_offsets": torch.zeros(1),
        "defocus_u": torch.full((1,), 10000.0),
        "defocus_v": torch.full((1,), 10000.0),
        "defocus_angle": torch.zeros(1),
        "pixel_size_offsets": torch.zeros(1),
        "corr_mean": corr_mean,
        "corr_std": torch.ones(1, crop, crop),
        "ctf_kwargs": {
            "voltage": 300.0,
            "spherical_aberration": 2.7,
            "amplitude_contrast_ratio": 0.07,
            "ctf_B_factor": 0.0,
            "phase_shift": 0.0,
            "pixel_size": 1.0,
            "template_shape": (TEMPLATE_SIZE, TEMPLATE_SIZE),
            "even_zernikes": None,
            "odd_zernikes": None,
        },
        "projective_filters": torch.ones(1, TEMPLATE_SIZE, TEMPLATE_SIZE // 2 + 1),
        "device": torch.device("cpu"),
        "batch_size": 1,
    }


REFINE_BACKENDS = {
    "fft": {"backend": "fft"},
    "gemm-window": {"backend": "gemm"},  # FFT-centered +/- 2 pixel window
    "gemm-full": {"backend": "gemm", "shift_search_radius": None},
}


@pytest.mark.parametrize("differentiable", [False, True])
@pytest.mark.parametrize("backend", list(REFINE_BACKENDS))
@pytest.mark.parametrize("box", [20, 21])  # box - template even and odd
@pytest.mark.parametrize("corner", ["top-right", "bottom-left"])
def test_refined_offsets_follow_crop_origin(backend, differentiable, box, corner):
    """Offsets are relative to the input position, which sits at the crop margin.

    Boxes are cropped from ``pos - (box - template) // 2``, so the input position is
    at that index of the valid region for even and odd boxes alike. With grad mode
    on, the winning hypothesis is re-scored differentiably (GEMM's
    ``score_hypotheses``), which must read the odd box at its true width.
    """
    last = box - TEMPLATE_SIZE
    peak = (0, last) if corner == "top-right" else (last, 0)
    kwargs = {**_pinned_peak_kwargs(box, peak), **REFINE_BACKENDS[backend]}
    if differentiable:
        kwargs["particle_stack_dft"] = kwargs["particle_stack_dft"].requires_grad_()
        with torch.enable_grad():
            result = core_refine_template(**kwargs)
        assert result["refined_z_score"].requires_grad
    else:
        result = core_refine_template(**kwargs)

    margin = (box - TEMPLATE_SIZE) // 2
    assert int(result["refined_pos_y"][0]) == peak[0] - margin
    assert int(result["refined_pos_x"][0]) == peak[1] - margin


@pytest.mark.parametrize("box", [20, 21])
def test_gemm_window_starts_at_the_input_position(box):
    """Without FFT centering, a zero-radius GEMM window scores the input position.

    That is ``(box - template) // 2`` into the valid crop, i.e. a reported offset of
    (0, 0), also for odd boxes, whose crop center is one pixel further down-right.
    """
    crop = box - TEMPLATE_SIZE + 1
    kwargs = _pinned_peak_kwargs(box, (crop - 1, crop - 1))  # peak away from the start
    result = core_refine_template(
        **kwargs, backend="gemm", shift_search_radius=0, fft_centering=False
    )
    assert int(result["refined_pos_y"][0]) == 0
    assert int(result["refined_pos_x"][0]) == 0


# ----------------------------------------------------------------------------------
# Per-particle correlation statistics (local whitening)
# ----------------------------------------------------------------------------------


def _small_refine_case(seed: int = 0) -> dict:
    """A 16^3 random template and a 24 px box holding its projection plus noise."""
    import pandas as pd  # pylint: disable=import-outside-toplevel

    from leopard_em.utils.ctf_utils import (  # pylint: disable=import-outside-toplevel
        _setup_ctf_kwargs_from_particle_stack,
    )
    from leopard_em.utils.fourier_slice import (  # pylint: disable=import-outside-toplevel
        volume_to_rfft_fourier_slice,
    )

    gen = torch.Generator().manual_seed(seed)
    volume = torch.randn(16, 16, 16, generator=gen)
    template_dft = volume_to_rfft_fourier_slice(volume)
    df = pd.DataFrame(
        {
            "voltage": [300.0],
            "spherical_aberration": [2.7],
            "amplitude_contrast_ratio": [0.07],
            "phase_shift": [0.0],
            "ctf_B_factor": [0.0],
            "refined_pixel_size": [1.0],
            "mag_matrix": [None],
            "even_zernikes": [None],
            "odd_zernikes": [None],
        }
    )
    ctf_kwargs = _setup_ctf_kwargs_from_particle_stack(df, template_shape=(16, 16))
    image = torch.randn(24, 24, generator=gen)
    image[4:20, 4:20] += 0.5 * volume.sum(dim=0)  # a projection along z, roughly
    return {
        "particle_image_dft": torch.fft.rfftn(image),
        "template_dft": template_dft,
        "defocus_u": 5000.0,
        "defocus_v": 5000.0,
        "defocus_angle": 0.0,
        "ctf_kwargs": ctf_kwargs,
        "projective_filter": torch.ones(16, 9),
    }


def test_null_orientation_euler_angles_reproducible_and_uniform():
    """A fixed seed repeats the draw, which averages to no preferred orientation."""
    # pylint: disable=import-outside-toplevel
    import roma

    from leopard_em.backend.core_refine_template import null_orientation_euler_angles
    from leopard_em.backend.utils import EULER_ANGLE_FMT

    a = null_orientation_euler_angles(4096)
    assert a.shape == (4096, 3) and a.dtype == torch.float32
    torch.testing.assert_close(a, null_orientation_euler_angles(4096))
    assert not torch.allclose(a, null_orientation_euler_angles(4096, seed=1))
    mean_rotation = roma.euler_to_rotmat(EULER_ANGLE_FMT, a, degrees=True).mean(dim=0)
    assert mean_rotation.abs().max() < 0.05  # E[R] = 0 for a uniform draw


def test_local_correlation_statistics_are_the_pooled_moments():
    """Mean and std over the null orientations and the correlation window."""
    # pylint: disable=import-outside-toplevel
    from leopard_em.backend.core_refine_template import (
        _iter_refine_particle_correlation_batches,
        local_correlation_statistics,
        null_orientation_euler_angles,
    )

    case = _small_refine_case()
    angles = null_orientation_euler_angles(40)
    mean, std = local_correlation_statistics(
        null_euler_angles=angles, batch_size=7, **case
    )
    corr = torch.cat(
        [
            c.reshape(-1, h, w)
            for _, _, c, h, w in _iter_refine_particle_correlation_batches(
                euler_angles=torch.zeros(3),
                euler_angle_offsets=angles,
                defocus_offsets=torch.zeros(1),
                pixel_size_offsets=torch.zeros(1),
                batch_size=40,
                **case,
            )
        ]
    )
    assert corr.shape[0] == 40 and mean.shape == std.shape == (9, 9)
    torch.testing.assert_close(mean, torch.full((9, 9), corr.mean().item()))
    torch.testing.assert_close(
        std, torch.full((9, 9), corr.std(correction=0).item()), rtol=1e-4, atol=1e-6
    )
    with pytest.raises(ValueError):
        local_correlation_statistics(null_euler_angles=angles[:1], **case)


@pytest.mark.parametrize("backend", list(REFINE_BACKENDS))
def test_local_statistics_make_refined_z_independent_of_the_box_scale(backend):
    """A box filtered on its own correlates on its own scale (e.g. a region whose
    spectrum differs from the micrograph's). With the search's statistics its z-score
    follows that scale; with statistics recomputed from the box it does not, in
    either refine backend."""
    # pylint: disable=import-outside-toplevel
    from leopard_em.backend.core_refine_template import null_orientation_euler_angles

    case = _small_refine_case()
    common = {
        "template_dft": case["template_dft"],
        "euler_angles": torch.zeros(1, 3),
        "euler_angle_offsets": torch.zeros(1, 3),
        "defocus_u": torch.tensor([case["defocus_u"]]),
        "defocus_v": torch.tensor([case["defocus_v"]]),
        "defocus_angle": torch.tensor([case["defocus_angle"]]),
        "defocus_offsets": torch.zeros(1),
        "pixel_size_offsets": torch.zeros(1),
        "corr_mean": torch.zeros(1, 9, 9),
        "corr_std": torch.full((1, 9, 9), 0.5),
        "ctf_kwargs": case["ctf_kwargs"],
        "projective_filters": case["projective_filter"][None],
        "device": torch.device("cpu"),
        "batch_size": 8,
        **REFINE_BACKENDS[backend],
    }
    angles = null_orientation_euler_angles(256)
    z = {}
    for scale in (1.0, 3.0):
        image = (scale * case["particle_image_dft"])[None]
        z[("search", scale)] = float(
            core_refine_template(particle_stack_dft=image, **common)["refined_z_score"]
        )
        z[("local", scale)] = float(
            core_refine_template(
                particle_stack_dft=image, null_euler_angles=angles, **common
            )["refined_z_score"]
        )
    assert z[("search", 3.0)] == pytest.approx(3.0 * z[("search", 1.0)], rel=1e-4)
    assert z[("local", 3.0)] == pytest.approx(z[("local", 1.0)], rel=1e-4)
