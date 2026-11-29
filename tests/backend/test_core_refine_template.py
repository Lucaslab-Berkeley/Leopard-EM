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
    pre-computed z-score inside the batch generator) on the same synthetic data.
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

    assert _val("max_cc") == 3.4028263092041016
    assert _val("max_z_score") == 5.6347527503967285
    assert _val("refined_phi_offset") == -2.2187793254852295
    assert _val("refined_theta_offset") == 0.2589845359325409
    assert _val("refined_psi_offset") == -1.0297021865844727
    assert _val("refined_defocus_offset") == 0.0
    assert _val("refined_pixel_size_offset") == 0.009999999776482582
    assert _val("refined_pos_y") == 1
    assert _val("refined_pos_x") == 0
    assert _val("angle_idx") == 2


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


def test_local_statistics_make_refined_z_independent_of_the_box_scale():
    """A box filtered on its own correlates on its own scale (e.g. a region whose
    spectrum differs from the micrograph's). With the search's statistics its z-score
    follows that scale; with statistics recomputed from the box it does not."""
    # pylint: disable=import-outside-toplevel
    from leopard_em.backend.core_refine_template import (
        _core_refine_template_single_thread,
        null_orientation_euler_angles,
    )

    case = _small_refine_case()
    common = {
        "template_dft": case["template_dft"],
        "euler_angles": torch.zeros(3),
        "euler_angle_offsets": torch.zeros(1, 3),
        "defocus_u": case["defocus_u"],
        "defocus_v": case["defocus_v"],
        "defocus_angle": case["defocus_angle"],
        "defocus_offsets": torch.zeros(1),
        "pixel_size_offsets": torch.zeros(1),
        "corr_mean": torch.zeros(9, 9),
        "corr_std": torch.full((9, 9), 0.5),
        "ctf_kwargs": case["ctf_kwargs"],
        "projective_filter": case["projective_filter"],
        "batch_size": 8,
    }
    angles = null_orientation_euler_angles(256)
    z = {}
    for scale in (1.0, 3.0):
        image = scale * case["particle_image_dft"]
        z[("search", scale)] = float(
            _core_refine_template_single_thread(particle_image_dft=image, **common)[
                "max_z_score"
            ]
        )
        z[("local", scale)] = float(
            _core_refine_template_single_thread(
                particle_image_dft=image, null_euler_angles=angles, **common
            )["max_z_score"]
        )
    assert z[("search", 3.0)] == pytest.approx(3.0 * z[("search", 1.0)], rel=1e-4)
    assert z[("local", 3.0)] == pytest.approx(z[("local", 1.0)], rel=1e-4)
