"""Backend functions related to correlating and refining particle stacks."""

# Following pylint error ignored because torc.fft.* is not recognized as callable
# pylint: disable=E1102,too-many-lines

import math
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from typing import Literal, NamedTuple, cast

import roma
import torch
import tqdm
from torch_fourier_slice import extract_central_slices_rfft_3d, transform_slice_2d

from leopard_em.backend.cross_correlation import (
    do_batched_orientation_cross_correlate,
    do_batched_orientation_cross_correlate_cpu,
)
from leopard_em.backend.distributed import run_device_jobs
from leopard_em.backend.utils import (
    EULER_ANGLE_FMT,
    combine_euler_angles,
    normalize_template_projection,
)
from leopard_em.utils.cross_correlation import handle_correlation_mode
from leopard_em.utils.ctf_utils import (
    calculate_ctf_filter_stack_full_args,
    move_ctf_kwargs_tensors_to_device,
)


def _make_device_streams(
    device: torch.device, num_cuda_streams: int
) -> list[torch.cuda.Stream | None]:
    """Create CUDA streams when running on CUDA, otherwise a CPU placeholder."""
    if device.type == "cuda":
        return [torch.cuda.Stream(device=device) for _ in range(num_cuda_streams)]
    return [None]


def _synchronize_device_streams(streams: list[torch.cuda.Stream | None]) -> None:
    """Synchronize CUDA streams and no-op for CPU placeholders."""
    for stream in streams:
        if stream is not None:
            stream.synchronize()


class _RefineTemplateStackOnDevice(NamedTuple):
    """All per-device tensors for one refine- or inspect-template GPU chunk."""

    particle_stack_dft: torch.Tensor
    particle_indices: torch.Tensor
    template_dft: torch.Tensor
    euler_angles: torch.Tensor
    euler_angle_offsets: torch.Tensor
    defocus_u: torch.Tensor
    defocus_v: torch.Tensor
    defocus_angle: torch.Tensor
    defocus_offsets: torch.Tensor
    pixel_size_offsets: torch.Tensor
    corr_mean: torch.Tensor
    corr_std: torch.Tensor
    projective_filters: torch.Tensor
    mag_matrix: torch.Tensor | None


# pylint: disable=too-many-arguments,too-many-positional-arguments
def _move_refine_template_stack_to_device(
    device: torch.device,
    particle_stack_dft: torch.Tensor,
    particle_indices: torch.Tensor,
    template_dft: torch.Tensor,
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_u: torch.Tensor,
    defocus_v: torch.Tensor,
    defocus_angle: torch.Tensor,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    corr_mean: torch.Tensor,
    corr_std: torch.Tensor,
    projective_filters: torch.Tensor,
    mag_matrix: torch.Tensor | None,
) -> _RefineTemplateStackOnDevice:
    """Move stack, template, and search grids to ``device`` (refine and inspect)."""
    return _RefineTemplateStackOnDevice(
        particle_stack_dft=particle_stack_dft.to(device),
        particle_indices=particle_indices.to(device),
        template_dft=template_dft.to(device),
        euler_angles=euler_angles.to(device),
        euler_angle_offsets=euler_angle_offsets.to(device),
        defocus_u=defocus_u.to(device),
        defocus_v=defocus_v.to(device),
        defocus_angle=defocus_angle.to(device),
        defocus_offsets=defocus_offsets.to(device),
        pixel_size_offsets=pixel_size_offsets.to(device),
        corr_mean=corr_mean.to(device),
        corr_std=corr_std.to(device),
        projective_filters=projective_filters.to(device),
        mag_matrix=mag_matrix.to(device) if mag_matrix is not None else None,
    )


def _tqdm_for_refine_particle_loop(
    num_particles: int,
    device: torch.device,
    device_id: int,
    desc_verb: str,
) -> tqdm.tqdm:
    """Progress bar over particle index for a single device (refine or inspect)."""
    return tqdm.tqdm(
        range(num_particles),
        total=num_particles,
        desc=f"{desc_verb} particles on device {device.index}...",
        leave=True,
        position=device_id,
        dynamic_ncols=True,
        unit="particle",
        smoothing=0.1,
    )


# NOTE: Disabling pylint for too many arguments because we are taking a data-oriented
# approach where each argument is independent and explicit.
# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-locals
def core_refine_template(
    particle_stack_dft: torch.Tensor,  # (N, H, W)
    template_dft: torch.Tensor,  # (d, h, w)
    euler_angles: torch.Tensor,  # (N, 3)
    euler_angle_offsets: torch.Tensor,  # (k, 3)
    defocus_offsets: torch.Tensor,  # (l,)
    defocus_u: torch.Tensor,  # (N,)
    defocus_v: torch.Tensor,  # (N,)
    defocus_angle: torch.Tensor,  # (N,)
    pixel_size_offsets: torch.Tensor,  # (m,)
    corr_mean: torch.Tensor,  # (N, H - h + 1, W - w + 1)
    corr_std: torch.Tensor,  # (N, H - h + 1, W - w + 1)
    ctf_kwargs: dict,
    projective_filters: torch.Tensor,  # (N, h, w)
    device: torch.device | list[torch.device],
    batch_size: int = 32,
    num_cuda_streams: int = 1,
    mag_matrix: torch.Tensor | None = None,
    null_euler_angles: torch.Tensor | None = None,  # (r, 3)
) -> dict[str, torch.Tensor]:
    """Core function to refine orientations and defoci of a set of particles.

    Parameters
    ----------
    particle_stack_dft : torch.Tensor
        The stack of particle real-Fourier transformed and un-fftshifted images.
        Shape of (N, H, W).
    template_dft : torch.Tensor
        The template volume to extract central slices from. Real-Fourier transformed
        and fftshifted.
    euler_angles : torch.Tensor
        The Euler angles for each particle in the stack. Shape of (N, 3).
    euler_angle_offsets : torch.Tensor
        The Euler angle offsets to apply to each particle. Shape of (k, 3).
    defocus_u : torch.Tensor
        The defocus along the major axis for each particle in the stack. Shape of (N,).
    defocus_v : torch.Tensor
        The defocus along the minor for each particle in the stack. Shape of (N,).
    defocus_angle : torch.Tensor
        The defocus astigmatism angle for each particle in the stack. Shape of (N,).
        Is the same as the defocus for the micrograph the particle came from.
    defocus_offsets : torch.Tensor
        The defocus offsets to search over for each particle. Shape of (l,).
    pixel_size_offsets : torch.Tensor
        The pixel size offsets to search over for each particle. Shape of (m,).
    corr_mean : torch.Tensor
        The mean of the cross-correlation values from the full orientation search
        for the pixels around the center of the particle.
        Shape of (H - h + 1, W - w + 1).
    corr_std : torch.Tensor
        The standard deviation of the cross-correlation values from the full
        orientation search for the pixels around the center of the particle.
        Shape of (H - h + 1, W - w + 1).
    ctf_kwargs : dict
        Keyword arguments to pass to the CTF calculation function.
    projective_filters : torch.Tensor
        Projective filters to apply to each Fourier slice particle. Shape of (N, h, w).
    device : torch.device | list[torch.device]
        Device or list of devices to use for processing.
    batch_size : int, optional
        The number of cross-correlations to process in one batch, defaults to 32.
    num_cuda_streams : int, optional
        Number of CUDA streams to use for parallel processing. Defaults to 1.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    null_euler_angles : torch.Tensor | None, optional
        Orientations (ZYZ Euler angles in degrees, shape (r, 3)) used to recompute
        each particle's correlation mean and standard deviation from its own filtered
        image, pooled over the correlation window (see
        :func:`local_correlation_statistics`), in place of ``corr_mean`` and
        ``corr_std``. Needed when the particle images are filtered per particle
        (local whitening): the search's statistics were measured under the
        micrograph's filters, so they no longer match the correlation's scale. If
        None (default), ``corr_mean`` and ``corr_std`` are used.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary containing the refined parameters for all particles.
    """
    # Convert single device to list for consistent handling
    if isinstance(device, torch.device):
        device = [device]

    ###########################################
    ### Split particle stack across devices ###
    ###########################################

    kwargs_per_device = construct_multi_gpu_refine_template_kwargs(
        particle_stack_dft=particle_stack_dft,
        template_dft=template_dft,
        euler_angles=euler_angles,
        euler_angle_offsets=euler_angle_offsets,
        defocus_u=defocus_u,
        defocus_v=defocus_v,
        defocus_angle=defocus_angle,
        defocus_offsets=defocus_offsets,
        pixel_size_offsets=pixel_size_offsets,
        corr_mean=corr_mean,
        corr_std=corr_std,
        ctf_kwargs=ctf_kwargs,
        projective_filters=projective_filters,
        batch_size=batch_size,
        devices=device,
        num_cuda_streams=num_cuda_streams,
        mag_matrix=mag_matrix,
        null_euler_angles=null_euler_angles,
    )

    # Runs in-process for a single device, one spawned process per device otherwise
    results = run_device_jobs(
        target=_core_refine_template_single_gpu,
        kwargs_list=kwargs_per_device,
    )

    # Synchronize all devices to ensure all computations are complete
    for dev in device:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    # Shape information for offset calculations
    _, img_h, img_w = particle_stack_dft.shape
    _, template_h, template_w = template_dft.shape
    # account for RFFT
    img_w = 2 * (img_w - 1)
    template_w = 2 * (template_w - 1)

    ordered_results = [results[k] for k in sorted(results.keys(), key=int)]

    # Concatenate results from all devices
    refined_cross_correlation = torch.cat(
        [torch.from_numpy(r["refined_cross_correlation"]) for r in ordered_results]
    )
    refined_z_score = torch.cat(
        [torch.from_numpy(r["refined_z_score"]) for r in ordered_results]
    )
    refined_euler_angles = torch.cat(
        [torch.from_numpy(r["refined_euler_angles"]) for r in ordered_results]
    )
    refined_defocus_offset = torch.cat(
        [torch.from_numpy(r["refined_defocus_offset"]) for r in ordered_results]
    )
    refined_pixel_size_offset = torch.cat(
        [torch.from_numpy(r["refined_pixel_size_offset"]) for r in ordered_results]
    )
    refined_pos_y = torch.cat(
        [torch.from_numpy(r["refined_pos_y"]) for r in ordered_results]
    )
    refined_pos_x = torch.cat(
        [torch.from_numpy(r["refined_pos_x"]) for r in ordered_results]
    )

    # Ensure the results are sorted back to the original particle order
    # (If particles were split across devices, we need to reorder the results)
    particle_indices = torch.cat(
        [torch.from_numpy(r["particle_indices"]) for r in ordered_results]
    )
    angle_idx = torch.cat([torch.from_numpy(r["angle_idx"]) for r in ordered_results])
    sort_indices = torch.argsort(particle_indices)

    refined_cross_correlation = refined_cross_correlation[sort_indices]
    refined_z_score = refined_z_score[sort_indices]
    refined_euler_angles = refined_euler_angles[sort_indices]
    refined_defocus_offset = refined_defocus_offset[sort_indices]
    refined_pixel_size_offset = refined_pixel_size_offset[sort_indices]
    refined_pos_y = refined_pos_y[sort_indices]
    refined_pos_x = refined_pos_x[sort_indices]
    angle_idx = angle_idx[sort_indices]

    # Offset refined_pos_{x,y} by the extracted box size (same as original)
    refined_pos_y -= (img_h - template_h + 1) // 2
    refined_pos_x -= (img_w - template_w + 1) // 2

    return {
        "refined_cross_correlation": refined_cross_correlation,
        "refined_z_score": refined_z_score,
        "refined_euler_angles": refined_euler_angles,
        "refined_defocus_offset": refined_defocus_offset,
        "refined_pixel_size_offset": refined_pixel_size_offset,
        "refined_pos_y": refined_pos_y,
        "refined_pos_x": refined_pos_x,
        "angle_idx": angle_idx,
    }


# pylint: disable=too-many-locals
def construct_multi_gpu_refine_template_kwargs(
    particle_stack_dft: torch.Tensor,
    template_dft: torch.Tensor,
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_u: torch.Tensor,
    defocus_v: torch.Tensor,
    defocus_angle: torch.Tensor,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    corr_mean: torch.Tensor,
    corr_std: torch.Tensor,
    ctf_kwargs: dict,
    projective_filters: torch.Tensor,
    batch_size: int,
    devices: list[torch.device],
    num_cuda_streams: int,
    mag_matrix: torch.Tensor | None = None,
    null_euler_angles: torch.Tensor | None = None,
) -> list[dict]:
    """Split particle stack between requested devices.

    Parameters
    ----------
    particle_stack_dft : torch.Tensor
        Particle stack to split.
    template_dft : torch.Tensor
        Template volume.
    euler_angles : torch.Tensor
        Euler angles for each particle.
    euler_angle_offsets : torch.Tensor
        Euler angle offsets to search over.
    defocus_u : torch.Tensor
        Defocus U values for each particle.
    defocus_v : torch.Tensor
        Defocus V values for each particle.
    defocus_angle : torch.Tensor
        Defocus angle values for each particle.
    defocus_offsets : torch.Tensor
        Defocus offsets to search over.
    pixel_size_offsets : torch.Tensor
        Pixel size offsets to search over.
    corr_mean : torch.Tensor
        Mean of the cross-correlation
    corr_std : torch.Tensor
        Standard deviation of the cross-correlation
    ctf_kwargs : dict
        CTF calculation parameters.
    projective_filters : torch.Tensor
        Projective filters for each particle.
    batch_size : int
        Batch size for orientation processing.
    devices : list[torch.device]
        List of devices to split across.
    num_cuda_streams : int
        Number of CUDA streams to use per device.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    null_euler_angles : torch.Tensor | None, optional
        Orientations for per-particle correlation statistics (shared by every
        device); see :func:`core_refine_template`. Default is None.

    Returns
    -------
    list[dict]
        List of dictionaries containing the kwargs to call the single-GPU function.
    """
    num_devices = len(devices)
    kwargs_per_device = []
    num_particles = particle_stack_dft.shape[0]

    # Calculate how many particles to assign to each device
    particles_per_device = [num_particles // num_devices] * num_devices
    # Distribute remaining particles
    for i in range(num_particles % num_devices):
        particles_per_device[i] += 1

    # Split the particle stack across devices
    start_idx = 0
    for device_idx, num_device_particles in enumerate(particles_per_device):
        if num_device_particles == 0:
            continue

        end_idx = start_idx + num_device_particles
        device = devices[device_idx]

        # Get particle indices for this device
        particle_indices = torch.arange(start_idx, end_idx)

        # Split tensors for this device. All these tensors are per-particle, that is
        # the i-th element in each tensor corresponds to the i-th particle in the stack.
        #
        # Move to CPU before passing to child processes: Python multiprocessing uses
        # fork on Linux, and CUDA tensors shared across forked processes via CUDA IPC
        # are unreliable (they silently read as zeros for non-primary GPUs). Sending CPU
        # tensors avoids CUDA IPC entirely; each worker does a clean CPU-->GPU transfer
        # via _move_refine_template_stack_to_device.
        device_particle_stack_dft = particle_stack_dft[start_idx:end_idx].cpu()
        device_euler_angles = euler_angles[start_idx:end_idx].cpu()
        device_defocus_u = defocus_u[start_idx:end_idx].cpu()
        device_defocus_v = defocus_v[start_idx:end_idx].cpu()
        device_defocus_angle = defocus_angle[start_idx:end_idx].cpu()
        device_projective_filters = projective_filters[start_idx:end_idx].cpu()
        device_corr_mean = corr_mean[start_idx:end_idx].cpu()
        device_corr_std = corr_std[start_idx:end_idx].cpu()

        kwargs = {
            "particle_stack_dft": device_particle_stack_dft,
            "particle_indices": particle_indices,
            "template_dft": template_dft.cpu(),
            "euler_angles": device_euler_angles,
            "euler_angle_offsets": euler_angle_offsets.cpu(),
            "defocus_u": device_defocus_u,
            "defocus_v": device_defocus_v,
            "defocus_angle": device_defocus_angle,
            "defocus_offsets": defocus_offsets.cpu(),
            "pixel_size_offsets": pixel_size_offsets.cpu(),
            "corr_mean": device_corr_mean,
            "corr_std": device_corr_std,
            "projective_filters": device_projective_filters,
            "ctf_kwargs": ctf_kwargs,
            "batch_size": batch_size,
            "num_cuda_streams": num_cuda_streams,
            "device": device,
            "mag_matrix": mag_matrix.cpu() if mag_matrix is not None else None,
            "null_euler_angles": (
                null_euler_angles.cpu() if null_euler_angles is not None else None
            ),
        }

        kwargs_per_device.append(kwargs)
        start_idx = end_idx

    return kwargs_per_device


# pylint: disable=too-many-locals, too-many-statements
def _core_refine_template_single_gpu(
    result_dict: dict,
    device_id: int,
    particle_stack_dft: torch.Tensor,
    particle_indices: torch.Tensor,
    template_dft: torch.Tensor,
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_u: torch.Tensor,
    defocus_v: torch.Tensor,
    defocus_angle: torch.Tensor,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    corr_mean: torch.Tensor,
    corr_std: torch.Tensor,
    projective_filters: torch.Tensor,
    ctf_kwargs: dict,
    batch_size: int,
    device: torch.device,
    num_cuda_streams: int = 1,
    mag_matrix: torch.Tensor | None = None,
    null_euler_angles: torch.Tensor | None = None,
) -> None:
    """Run refine template on a subset of particles on a single GPU.

    Parameters
    ----------
    result_dict : dict
        Dictionary to store results, shared between processes.
    device_id : int
        ID of this device/process.
    particle_stack_dft : torch.Tensor
        Subset of particle stack for this device.
    particle_indices : torch.Tensor
        Original indices of particles in this subset.
    template_dft : torch.Tensor
        Template volume.
    euler_angles : torch.Tensor
        Euler angles for particles in this subset.
    euler_angle_offsets : torch.Tensor
        Euler angle offsets to search over.
    defocus_u : torch.Tensor
        Defocus U values for particles in this subset.
    defocus_v : torch.Tensor
        Defocus V values for particles in this subset.
    defocus_angle : torch.Tensor
        Defocus angle values for particles in this subset.
    defocus_offsets : torch.Tensor
        Defocus offsets to search over.
    pixel_size_offsets : torch.Tensor
        Pixel size offsets to search over.
    corr_mean : torch.Tensor
        Mean of the cross-correlation
    corr_std : torch.Tensor
        Standard deviation of the cross-correlation
    projective_filters : torch.Tensor
        Projective filters for particles in this subset.
    ctf_kwargs : dict
        CTF calculation parameters.
    batch_size : int
        Batch size for orientation processing.
    device : torch.device
        Torch device to run this process on.
    num_cuda_streams : int, optional
        Number of CUDA streams to use for parallel processing. Defaults to 1.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    null_euler_angles : torch.Tensor | None, optional
        Orientations for per-particle correlation statistics; see
        :func:`core_refine_template`. Default is None.
    """
    if device.type == "cuda":
        torch.cuda.set_device(device)

    streams = _make_device_streams(device, num_cuda_streams)

    refine_stack = _move_refine_template_stack_to_device(
        device,
        particle_stack_dft,
        particle_indices,
        template_dft,
        euler_angles,
        euler_angle_offsets,
        defocus_u,
        defocus_v,
        defocus_angle,
        defocus_offsets,
        pixel_size_offsets,
        corr_mean,
        corr_std,
        projective_filters,
        mag_matrix,
    )

    if null_euler_angles is not None:
        null_euler_angles = null_euler_angles.to(device)

    num_particles = refine_stack.particle_stack_dft.shape[0]
    pbar_iter = _tqdm_for_refine_particle_loop(
        num_particles, device, device_id, "Refining"
    )

    #############################################################################
    ### Iterate over each particle in the stack to get the refined statistics ###
    #############################################################################

    refined_statistics = []
    for i in pbar_iter:
        particle_image_dft = refine_stack.particle_stack_dft[i]

        # Distribute different particles across streams
        stream = streams[i % len(streams)]
        stream_context: AbstractContextManager[None] = (
            nullcontext()
            if stream is None
            else cast(AbstractContextManager[None], torch.cuda.stream(stream))
        )
        with stream_context:
            refined_stats = _core_refine_template_single_thread(
                particle_image_dft=particle_image_dft,
                template_dft=refine_stack.template_dft,
                euler_angles=refine_stack.euler_angles[i, :],
                euler_angle_offsets=refine_stack.euler_angle_offsets,
                defocus_u=refine_stack.defocus_u[i],
                defocus_v=refine_stack.defocus_v[i],
                defocus_angle=refine_stack.defocus_angle[i],
                defocus_offsets=refine_stack.defocus_offsets,
                pixel_size_offsets=refine_stack.pixel_size_offsets,
                ctf_kwargs=ctf_kwargs,
                corr_mean=refine_stack.corr_mean[i],
                corr_std=refine_stack.corr_std[i],
                projective_filter=refine_stack.projective_filters[i],
                batch_size=batch_size,
                mag_matrix=refine_stack.mag_matrix,
                null_euler_angles=null_euler_angles,
            )
            refined_statistics.append(refined_stats)

    # Wait for all streams to finish
    _synchronize_device_streams(streams)

    # For each particle, calculate the new best orientation, defocus, and position
    refined_cross_correlation = torch.tensor(
        [stats["max_cc"] for stats in refined_statistics], device=device
    )
    refined_z_score = torch.tensor(
        [stats["max_z_score"] for stats in refined_statistics], device=device
    )
    refined_defocus_offset = torch.tensor(
        [stats["refined_defocus_offset"] for stats in refined_statistics],
        device=device,
    )
    refined_pixel_size_offset = torch.tensor(
        [stats["refined_pixel_size_offset"] for stats in refined_statistics],
        device=device,
    )
    refined_pos_y = torch.tensor(
        [stats["refined_pos_y"] for stats in refined_statistics], device=device
    )
    refined_pos_x = torch.tensor(
        [stats["refined_pos_x"] for stats in refined_statistics], device=device
    )
    angle_idx = torch.tensor(
        [stats["angle_idx"] for stats in refined_statistics], device=device
    )

    # Compose the previous Euler angles with the refined offsets
    refined_euler_angles = torch.empty((num_particles, 3), device=device)
    for i, stats in enumerate(refined_statistics):
        composed_refined_angle = combine_euler_angles(
            torch.tensor(
                [
                    stats["refined_phi_offset"],
                    stats["refined_theta_offset"],
                    stats["refined_psi_offset"],
                ],
                dtype=refine_stack.euler_angles.dtype,
                device=device,
            ),
            refine_stack.euler_angles[i, :],  # original angle
        )
        refined_euler_angles[i, :] = composed_refined_angle

    # wrap the euler angles back to original ranges
    refined_euler_angles[:, 0] = torch.where(
        refined_euler_angles[:, 0] < 0,
        refined_euler_angles[:, 0] + 360,
        refined_euler_angles[:, 0],
    )
    refined_euler_angles[:, 1] = torch.where(
        refined_euler_angles[:, 1] < 0,
        refined_euler_angles[:, 1] + 180,
        refined_euler_angles[:, 1],
    )
    refined_euler_angles[:, 2] = torch.where(
        refined_euler_angles[:, 2] < 0,
        refined_euler_angles[:, 2] + 360,
        refined_euler_angles[:, 2],
    )

    # Store the results in the shared dict
    result = {
        "refined_cross_correlation": refined_cross_correlation.cpu().numpy(),
        "refined_z_score": refined_z_score.cpu().numpy(),
        "refined_euler_angles": refined_euler_angles.cpu().numpy(),
        "refined_defocus_offset": refined_defocus_offset.cpu().numpy(),
        "refined_pixel_size_offset": refined_pixel_size_offset.cpu().numpy(),
        "refined_pos_y": refined_pos_y.cpu().numpy(),
        "refined_pos_x": refined_pos_x.cpu().numpy(),
        "particle_indices": refine_stack.particle_indices.cpu().numpy(),  # sort keys
        "angle_idx": angle_idx.cpu().numpy(),
    }

    result_dict[device_id] = result


def _iter_refine_particle_correlation_batches(
    particle_image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_u: float,
    defocus_v: float,
    defocus_angle: float,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    ctf_kwargs: dict,
    projective_filter: torch.Tensor,
    batch_size: int = 32,
    mag_matrix: torch.Tensor | None = None,
    apply_projection_normalization: bool = True,
) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, int, int]]:
    """Yield batched local correlations for one particle using refine semantics.

    Note
    ----
    Only correlations are computed here, z-score normalization must happen externally to
    this function.
    """
    img_h, img_w = particle_image_dft.shape
    _, template_h, template_w = template_dft.shape
    img_w = 2 * (img_w - 1)
    template_w = 2 * (template_w - 1)
    crop_h = img_h - template_h + 1
    crop_w = img_w - template_w + 1

    default_rot_matrix = roma.euler_to_rotmat(
        EULER_ANGLE_FMT, euler_angles, degrees=True, device=particle_image_dft.device
    )
    default_rot_matrix = default_rot_matrix.to(torch.float32)

    ctf_dev_kwargs = move_ctf_kwargs_tensors_to_device(
        ctf_kwargs, particle_image_dft.device
    )
    ctf_filters = calculate_ctf_filter_stack_full_args(
        defocus_u=defocus_u,
        defocus_v=defocus_v,
        astigmatism_angle=defocus_angle,
        defocus_offsets=defocus_offsets,
        pixel_size_offsets=pixel_size_offsets,
        **ctf_dev_kwargs,
    )
    combined_projective_filter = projective_filter[None, None, ...] * ctf_filters

    num_batches = math.ceil(euler_angle_offsets.shape[0] / batch_size)
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, euler_angle_offsets.shape[0])
        euler_angle_offsets_batch = euler_angle_offsets[start_idx:end_idx]
        rot_matrix_batch = roma.euler_to_rotmat(
            EULER_ANGLE_FMT,
            euler_angle_offsets_batch,
            degrees=True,
            device=particle_image_dft.device,
        )
        rot_matrix_batch = rot_matrix_batch.to(torch.float32)
        rot_matrix_batch = roma.rotmat_composition(
            (rot_matrix_batch, default_rot_matrix)
        )

        if particle_image_dft.device.type == "cuda":
            cross_correlation = do_batched_orientation_cross_correlate(
                image_dft=particle_image_dft,
                template_dft=template_dft,
                rotation_matrices=rot_matrix_batch,
                projective_filters=combined_projective_filter,
                apply_normalization=apply_projection_normalization,
                mag_matrix=mag_matrix,
            )
        else:
            cross_correlation = do_batched_orientation_cross_correlate_cpu(
                image_dft=particle_image_dft,
                template_dft=template_dft,
                rotation_matrices=rot_matrix_batch,
                projective_filters=combined_projective_filter,
                apply_normalization=apply_projection_normalization,
                mag_matrix=mag_matrix,
            )

        cross_correlation = cross_correlation[..., :crop_h, :crop_w]

        yield (
            start_idx,
            euler_angle_offsets_batch,
            cross_correlation,
            crop_h,
            crop_w,
        )


def null_orientation_euler_angles(num: int, seed: int = 0) -> torch.Tensor:
    """Orientations drawn uniformly over SO(3), as Euler angles for refine.

    Parameters
    ----------
    num : int
        Number of orientations.
    seed : int, optional
        Seed of the draw, so that a refine is reproducible. Default is 0.

    Returns
    -------
    torch.Tensor
        ``(num, 3)`` float32 Euler angles (``EULER_ANGLE_FMT``, degrees).
    """
    generator = torch.Generator().manual_seed(seed)
    quaternions = torch.randn(num, 4, generator=generator, dtype=torch.float64)
    quaternions = quaternions / quaternions.norm(dim=-1, keepdim=True)
    rotmats = roma.unitquat_to_rotmat(quaternions)
    return roma.rotmat_to_euler(EULER_ANGLE_FMT, rotmats, degrees=True).float()


def local_correlation_statistics(
    particle_image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    null_euler_angles: torch.Tensor,
    defocus_u: float,
    defocus_v: float,
    defocus_angle: float,
    ctf_kwargs: dict,
    projective_filter: torch.Tensor,
    batch_size: int = 32,
    mag_matrix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Correlation mean and standard deviation of one particle under its own filters.

    The filtered particle image is cross-correlated with the template at every
    orientation in ``null_euler_angles``, at the particle's defocus and through the
    same projective filter and projection normalization as the refinement. The mean
    and standard deviation are then taken over those orientations and over every
    position of the valid cross-correlation window.

    Use this when the particle images are filtered per particle (local whitening).
    The search's per-pixel statistics were measured under the micrograph's filters,
    and a box whose own spectrum differs from the micrograph's correlates on another
    scale, which would otherwise inflate or deflate its z-score. Local whitening
    flattens each box, so its noise level is one number per particle.

    Pooling over the window matters. The search's per-pixel statistics come from
    every orientation it searched. A per-pixel estimate from a few hundred or
    thousand null orientations scatters by a few percent from pixel to pixel, and
    refinement keeps the best z over the window, so it would favor the positions
    where the standard deviation came out low.

    Parameters
    ----------
    particle_image_dft : torch.Tensor
        The filtered, real-Fourier transformed particle image. Shape of (H, W).
    template_dft : torch.Tensor
        The template volume (real-Fourier transformed and fftshifted).
    null_euler_angles : torch.Tensor
        Orientations to average over, ``(r, 3)`` Euler angles in degrees
        (e.g. :func:`null_orientation_euler_angles`).
    defocus_u, defocus_v, defocus_angle : float
        The particle's defocus and astigmatism angle.
    ctf_kwargs : dict
        Keyword arguments of the CTF calculation.
    projective_filter : torch.Tensor
        The particle's projective filter. Shape of (h, w).
    batch_size : int, optional
        Orientations per cross-correlation batch. Default is 32.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). Default is None.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Mean and standard deviation, each broadcast to the window's shape
        (H - h + 1, W - w + 1).
    """
    device = particle_image_dft.device
    zero = torch.zeros(1, device=device)
    batches = _iter_refine_particle_correlation_batches(
        particle_image_dft=particle_image_dft,
        template_dft=template_dft,
        euler_angles=torch.zeros(3, device=device),
        euler_angle_offsets=null_euler_angles.to(device),
        defocus_u=defocus_u,
        defocus_v=defocus_v,
        defocus_angle=defocus_angle,
        defocus_offsets=zero,
        pixel_size_offsets=zero,
        ctf_kwargs=ctf_kwargs,
        projective_filter=projective_filter,
        batch_size=batch_size,
        mag_matrix=mag_matrix,
    )
    total = torch.zeros((), dtype=torch.float64, device=device)
    total_sq = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    orientations = 0
    shape = (1, 1)
    for _, angles, cross_correlation, crop_h, crop_w in batches:
        values = cross_correlation.to(torch.float64)
        total += values.sum()
        total_sq += values.square().sum()
        count += values.numel()
        orientations += len(angles)
        shape = (crop_h, crop_w)
    if orientations < 2:
        raise ValueError("null_euler_angles must hold at least two orientations")
    mean = total / count
    std = (total_sq / count - mean.square()).clamp(min=0.0).sqrt()
    if not std > 0:  # e.g. an all-zero box: z = 0, not inf
        std = torch.full_like(std, float("inf"))
    return (
        mean.float().expand(shape).clone(),
        std.float().expand(shape).clone(),
    )


def _reduce_refine_best_zscore(
    correlation_batches: Iterator[tuple[int, torch.Tensor, torch.Tensor, int, int]],
    corr_mean: torch.Tensor,
    corr_std: torch.Tensor,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
) -> dict[str, float | int]:
    """Reduce local correlation batches to the current refine-template best result."""
    max_cc = -1e9
    max_z_score = -1e9
    refined_phi_offset = 0.0
    refined_theta_offset = 0.0
    refined_psi_offset = 0.0
    full_angle_idx = 0
    refined_defocus_offset = 0.0
    refined_pixel_size_offset = 0.0
    refined_pos_y = 0
    refined_pos_x = 0

    for (
        start_idx,
        euler_angle_offsets_batch,
        cross_correlation,
        crop_h,
        crop_w,
    ) in correlation_batches:
        z_score = (cross_correlation - corr_mean) / corr_std

        if z_score.max() > max_z_score:
            max_cc = cross_correlation.max()
            max_z_score = z_score.max()
            max_values, max_indices = torch.max(z_score.view(-1, crop_h, crop_w), dim=0)
            _, max_pos = torch.max(max_values.view(-1), dim=0)
            y_idx, x_idx = max_pos // crop_w, max_pos % crop_w

            flat_idx = max_indices[y_idx, x_idx]
            num_angles_batch = len(euler_angle_offsets_batch)
            px_idx = flat_idx // (len(defocus_offsets) * num_angles_batch)
            defocus_idx = (flat_idx // num_angles_batch) % len(defocus_offsets)
            angle_idx = flat_idx % num_angles_batch

            refined_phi_offset = euler_angle_offsets_batch[angle_idx, 0]
            refined_theta_offset = euler_angle_offsets_batch[angle_idx, 1]
            refined_psi_offset = euler_angle_offsets_batch[angle_idx, 2]
            refined_defocus_offset = defocus_offsets[defocus_idx]
            refined_pixel_size_offset = pixel_size_offsets[px_idx]
            refined_pos_y = y_idx
            refined_pos_x = x_idx
            full_angle_idx = angle_idx + start_idx

    return {
        "max_cc": max_cc,
        "max_z_score": max_z_score,
        "refined_phi_offset": refined_phi_offset,
        "refined_theta_offset": refined_theta_offset,
        "refined_psi_offset": refined_psi_offset,
        "refined_defocus_offset": refined_defocus_offset,
        "refined_pixel_size_offset": refined_pixel_size_offset,
        "refined_pos_y": refined_pos_y,
        "refined_pos_x": refined_pos_x,
        "angle_idx": full_angle_idx,
    }


# pylint: disable=too-many-locals, too-many-statements
def _core_refine_template_single_thread(
    particle_image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_u: float,
    defocus_v: float,
    defocus_angle: float,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    corr_mean: torch.Tensor,
    corr_std: torch.Tensor,
    ctf_kwargs: dict,
    projective_filter: torch.Tensor,
    batch_size: int = 32,
    mag_matrix: torch.Tensor | None = None,
    null_euler_angles: torch.Tensor | None = None,
) -> dict[str, float | int]:
    """Run the single-threaded core refine template function.

    Parameters
    ----------
    particle_image_dft : torch.Tensor
        The real-Fourier transformed particle image. Shape of (H, W).
    template_dft : torch.Tensor
        The template volume to extract central slices from. Real-Fourier transformed
        and fftshifted.
    euler_angles : torch.Tensor
        The previous best euler angle for the particle. Shape of (3,).
    euler_angle_offsets : torch.Tensor
        The Euler angle offsets to apply to each particle. Shape of (k, 3).
    defocus_u : float
        The defocus along the major axis for the particle.
    defocus_v : float
        The defocus along the minor for the particle.
    defocus_angle : float
        The defocus astigmatism angle for the particle.
    defocus_offsets : torch.Tensor
        The defocus offsets to search over for each particle. Shape of (l,).
    pixel_size_offsets : torch.Tensor
        The pixel size offsets to search over for each particle. Shape of (m,).
    corr_mean : torch.Tensor
        The mean of the cross-correlation values from the full orientation search
        for the pixels around the center of the particle.
    corr_std : torch.Tensor
        The standard deviation of the cross-correlation values from the full
        orientation search for the pixels around the center of the particle.
    ctf_kwargs : dict
        Keyword arguments to pass to the CTF calculation function.
    projective_filter : torch.Tensor
        Projective filters to apply to the Fourier slice particle. Shape of (h, w).
    batch_size : int, optional
        The number of orientations to cross-correlate at once. Default is 32.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    null_euler_angles : torch.Tensor | None, optional
        If given, ``corr_mean`` and ``corr_std`` are replaced by the particle's own
        statistics over these orientations (:func:`local_correlation_statistics`).
        Default is None.

    Returns
    -------
    dict[str, float | int]
        The refined statistics for the particle.
    """
    if null_euler_angles is not None:
        corr_mean, corr_std = local_correlation_statistics(
            particle_image_dft=particle_image_dft,
            template_dft=template_dft,
            null_euler_angles=null_euler_angles,
            defocus_u=defocus_u,
            defocus_v=defocus_v,
            defocus_angle=defocus_angle,
            ctf_kwargs=ctf_kwargs,
            projective_filter=projective_filter,
            batch_size=batch_size,
            mag_matrix=mag_matrix,
        )

    correlation_batches = _iter_refine_particle_correlation_batches(
        particle_image_dft=particle_image_dft,
        template_dft=template_dft,
        euler_angles=euler_angles,
        euler_angle_offsets=euler_angle_offsets,
        defocus_u=defocus_u,
        defocus_v=defocus_v,
        defocus_angle=defocus_angle,
        defocus_offsets=defocus_offsets,
        pixel_size_offsets=pixel_size_offsets,
        ctf_kwargs=ctf_kwargs,
        projective_filter=projective_filter,
        batch_size=batch_size,
        mag_matrix=mag_matrix,
    )

    return _reduce_refine_best_zscore(
        correlation_batches=correlation_batches,
        corr_mean=corr_mean,
        corr_std=corr_std,
        defocus_offsets=defocus_offsets,
        pixel_size_offsets=pixel_size_offsets,
    )


# pylint: disable=too-many-locals
def cross_correlate_particle_stack(
    particle_stack_dft: torch.Tensor,  # (N, H, W)
    template_dft: torch.Tensor,  # (d, h, w)
    rotation_matrices: torch.Tensor,  # (N, 3, 3)
    projective_filters: torch.Tensor,  # (N, h, w)
    mode: Literal["valid", "same"] = "valid",
    batch_size: int = 1024,
    mag_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-correlate a stack of particle images against a template.

    Here, the argument 'particle_stack_dft' is a set of RFFT-ed particle images with
    necessary filtering already applied. The zeroth dimension corresponds to unique
    particles.

    Parameters
    ----------
    particle_stack_dft : torch.Tensor
        The stack of particle real-Fourier transformed and un-fftshifted images.
        Shape of (N, H, W).
    template_dft : torch.Tensor
        The template volume to extract central slices from. Real-Fourier transformed
        and fftshifted.
    rotation_matrices : torch.Tensor
        The orientations of the particles to take the Fourier slices of, as a long
        list of rotation matrices. Shape of (N, 3, 3).
    projective_filters : torch.Tensor
        Projective filters to apply to each Fourier slice particle. Shape of (N, h, w).
    mode : Literal["valid", "same"], optional
        Correlation mode to use, by default "valid". If "valid", the output will be
        the valid cross-correlation of the inputs. If "same", the output will be the
        same shape as the input particle stack.
    batch_size : int, optional
        The number of particle images to cross-correlate at once. Default is 1024.
        Larger sizes will consume more memory. If -1, then the entire stack will be
        cross-correlated at once.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.

    Returns
    -------
    torch.Tensor
        The cross-correlation of the particle stack with the template. Shape will depend
        on the mode used. If "valid", the output will be (N, H-h+1, W-w+1). If "same",
        the output will be (N, H, W).

    Raises
    ------
    ValueError
        If the mode is not "valid" or "same".
    """
    # Helpful constants for later use
    device = particle_stack_dft.device
    num_particles, image_h, image_w = particle_stack_dft.shape
    _, template_h, template_w = template_dft.shape
    # account for RFFT
    image_w = 2 * (image_w - 1)
    template_w = 2 * (template_w - 1)

    if batch_size == -1:
        batch_size = num_particles

    if mode == "valid":
        output_shape = (
            num_particles,
            image_h - template_h + 1,
            image_w - template_w + 1,
        )
    elif mode == "same":
        output_shape = (num_particles, image_h, image_w)
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'valid' or 'same'.")

    out_correlation = torch.zeros(output_shape, device=device)

    # Loop over the particle stack in batches
    for i in range(0, num_particles, batch_size):
        batch_particles_dft = particle_stack_dft[i : i + batch_size]
        batch_rotation_matrices = rotation_matrices[i : i + batch_size]
        batch_projective_filters = projective_filters[i : i + batch_size]

        # Extract the Fourier slice and apply the projective filters
        fourier_slice = extract_central_slices_rfft_3d(
            volume_rfft=template_dft,
            rotation_matrices=batch_rotation_matrices,
        )
        # Apply anisotropic magnification transform if provided
        # pylint: disable=duplicate-code
        if mag_matrix is not None:
            rfft_shape = (template_h, template_w)
            stack_shape = (batch_rotation_matrices.shape[0],)
            fourier_slice = transform_slice_2d(
                projection_image_dfts=fourier_slice,
                rfft_shape=rfft_shape,
                stack_shape=stack_shape,
                transform_matrix=mag_matrix,
            )
        fourier_slice = torch.fft.ifftshift(fourier_slice, dim=(-2,))
        fourier_slice[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)
        fourier_slice *= -1  # flip contrast
        fourier_slice *= batch_projective_filters

        # Inverse Fourier transform and normalize the projection
        projections = torch.fft.irfftn(fourier_slice, dim=(-2, -1))
        projections = torch.fft.ifftshift(projections, dim=(-2, -1))
        projections = normalize_template_projection(
            projections, (template_h, template_w), (image_h, image_w)
        )

        # Padded forward FFT and cross-correlate
        projections_dft = torch.fft.rfftn(
            projections, dim=(-2, -1), s=(image_h, image_w)
        )
        projections_dft = batch_particles_dft * projections_dft.conj()
        cross_correlation = torch.fft.irfftn(projections_dft, dim=(-2, -1))

        # Handle the output shape
        cross_correlation = handle_correlation_mode(
            cross_correlation, output_shape, mode
        )

        out_correlation[i : i + batch_size] = cross_correlation

    return out_correlation
