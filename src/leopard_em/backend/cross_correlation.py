"""File containing Fourier-slice based cross-correlation functions for 2DTM."""

import torch
from torch_fourier_shell_correlation import fsc

from leopard_em.backend.utils import (
    noise_weighted_power,
    normalize_template_projection,
    normalize_template_projection_compiled,
)
from leopard_em.utils.fourier_slice import (
    extract_template_fourier_slices,
    projection_shape_from_filters,
)
from leopard_em.utils.zipfft_support import (
    zipfft,
    zipfft_supported_batch_sizes,
    zipfft_supported_image_shapes,
)


def _image_shape_from_rfft(image_dft: torch.Tensor) -> tuple[int, int]:
    """Real-space ``(H, W)`` implied by an untransposed ``(H, W // 2 + 1)`` RFFT.

    Assumes an even real-space width, which every Leopard-EM padding path guarantees.
    """
    return (int(image_dft.shape[-2]), 2 * (int(image_dft.shape[-1]) - 1))


def square_image_shape_from_rfft(image_dft: torch.Tensor) -> tuple[int, int]:
    """Real-space ``(H, H)`` of a square image from its ``(H, H // 2 + 1)`` RFFT.

    The RFFT width alone can't tell an even width from the odd width one larger, so
    this uses the height. Particle boxes are square, so this holds for odd sizes too.

    Parameters
    ----------
    image_dft : torch.Tensor
        RFFT of one or more square images, shape ``(..., H, H // 2 + 1)``.

    Returns
    -------
    tuple[int, int]
        The real-space ``(H, H)``.

    Raises
    ------
    ValueError
        If the RFFT shape is not that of a square image.
    """
    height, rfft_width = int(image_dft.shape[-2]), int(image_dft.shape[-1])
    if rfft_width != height // 2 + 1:
        raise ValueError(
            "Particle images must be square: expected an RFFT of shape "
            f"(..., {height}, {height // 2 + 1}), got (..., {height}, {rfft_width})."
        )
    return height, height


# pylint: disable=too-many-locals,E1102
def do_streamed_orientation_cross_correlate(
    image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    projective_filters: torch.Tensor,
    streams: list[torch.cuda.Stream],
    apply_normalization: bool = True,
    mag_matrix: torch.Tensor | None = None,
    image_shape_real: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Calculates a grid of 2D cross-correlations over multiple CUDA streams.

    NOTE: This function is more performant than a batched 2D cross-correlation with
    shape (N, H, W) when the kernel (template) is much smaller than the image (e.g.
    kernel is 512x512 and image is 4096x4096). Each cross-correlation is computed
    individually and stored in a batched tensor for the grid of orientations, defoci,
    and pixel size values.

    NOTE: this function returns a cross-correlogram with "same" mode (i.e. the
    same size as the input image). See numpy correlate docs for more information.

    Parameters
    ----------
    image_dft : torch.Tensor
        Real-fourier transform (RFFT) of the image with large image filters
        already applied. Has shape (H, W // 2 + 1).
    template_dft : torch.Tensor
        Real-fourier transform (RFFT) of the template volume to take Fourier
        slices from, as prepared by 'volume_to_rfft_fourier_slice'. Has shape
        (L, H, W // 2 + 1) where (L, H, W) is the (possibly zero-padded) real-space
        shape of the template volume. Slices are cropped back to the template size
        (h, w), which is taken from 'projective_filters'.
    rotation_matrices : torch.Tensor
        Rotation matrices to apply to the template volume. Has shape
        (num_orientations, 3, 3).
    projective_filters : torch.Tensor
        Multiplied 'ctf_filters' with 'whitening_filter_template'. Has shape
        (num_Cs, num_defocus, h, w // 2 + 1). Is RFFT and not fftshifted.
    streams : list[torch.cuda.Stream]
        List of CUDA streams to use for parallel computation. Each stream will
        handle a separate cross-correlation.
    apply_normalization : bool, optional
        Whether to apply normalization to the template projections, by default True
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    image_shape_real : tuple[int, int] | None, optional
        True real-space shape ``(H, W)`` of the image. When None, it is inferred from
        ``image_dft`` assuming an untransposed ``(H, W // 2 + 1)`` RFFT layout.
        Default is None.

    Returns
    -------
    torch.Tensor
        Cross-correlation of the image with the template volume for each
        orientation and defocus value. Will have shape
        (num_Cs, num_defocus, num_orientations, H, W).
    """
    if image_shape_real is None:
        image_shape_real = _image_shape_from_rfft(image_dft)

    # Accounting for RFFT shape
    projection_shape_real = projection_shape_from_filters(projective_filters)

    num_orientations = rotation_matrices.shape[0]
    num_Cs = projective_filters.shape[0]  # pylint: disable=invalid-name
    num_defocus = projective_filters.shape[1]

    cross_correlation = torch.empty(
        size=(num_Cs, num_defocus, num_orientations, *image_shape_real),
        dtype=image_dft.real.dtype,  # Deduce the real dtype from complex DFT
        device=image_dft.device,
    )

    # Extract template-size central slices (cropping a padded volume and
    # applying the anisotropic magnification transform when provided)
    fourier_slices = extract_template_fourier_slices(
        template_dft=template_dft,
        rotation_matrices=rotation_matrices,
        projection_shape=projection_shape_real,
        mag_matrix=mag_matrix,
    )
    fourier_slices = torch.fft.ifftshift(fourier_slices, dim=(-2,))
    fourier_slices[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)
    fourier_slices *= -1  # flip contrast

    # Barrier to ensure Fourier slice computation on default stream is done before
    # continuing computation in parallel on non-default streams.
    default_stream = torch.cuda.default_stream(image_dft.device)
    for s in streams:
        s.wait_stream(default_stream)

    # Iterate over the orientations
    for i in range(num_orientations):
        fourier_slice = fourier_slices[i]

        # Iterate over the different pixel sizes (Cs) and defocus values for this
        # particular orientation
        for j in range(num_defocus):
            for k in range(num_Cs):
                # Use a round-robin scheduling for the streams
                job_idx = (i * num_defocus * num_Cs) + (j * num_Cs) + k
                stream_idx = job_idx % len(streams)
                stream = streams[stream_idx]

                with torch.cuda.stream(stream):
                    # Apply the projective filter and do template normalization
                    fourier_slice_filtered = fourier_slice * projective_filters[k, j]
                    projection = torch.fft.irfft2(fourier_slice_filtered)
                    projection = torch.fft.ifftshift(projection, dim=(-2, -1))

                    if apply_normalization:
                        projection = normalize_template_projection_compiled(
                            projection,
                            projection_shape_real,
                            image_shape_real,
                        )

                    # NOTE: Decomposing 2D FFT into component 1D FFTs. Saves on first
                    # pass where many lines are zeros. Approx 6-8% speedup.
                    temp_fft = torch.fft.rfft(projection, n=image_shape_real[1], dim=-1)
                    projection_dft = torch.fft.fft(
                        temp_fft, n=image_shape_real[0], dim=-2
                    )

                    # # Padded forward Fourier transform for cross-correlation
                    # projection_dft = torch.fft.rfft2(projection, s=image_shape_real)

                    projection_dft[0, 0] = 0 + 0j

                    # Cross correlation step by element-wise multiplication
                    projection_dft = image_dft * projection_dft.conj()
                    torch.fft.irfft2(
                        projection_dft,
                        s=image_shape_real,
                        out=cross_correlation[k, j, i],
                    )

    # Record 'fourier_slices' on each stream to ensure it's not deallocated before all
    # streams are finished processing.
    for s in streams:
        fourier_slices.record_stream(s)

    # Wait for all streams to finish
    for stream in streams:
        stream.synchronize()

    # shape is (num_Cs, num_defocus, num_orientations, H, W)
    return cross_correlation


# pylint: disable=E1102
def do_batched_orientation_cross_correlate(
    image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    projective_filters: torch.Tensor,
    apply_normalization: bool = True,
    requires_grad: bool = False,
    mag_matrix: torch.Tensor | None = None,
    image_shape_real: tuple[int, int] | None = None,
    noise_spectrum: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched projection and cross-correlation with fixed (batched) filters.

    NOTE: This function is similar to `do_streamed_orientation_cross_correlate` but
    it computes cross-correlation batches over the orientation space. For example, if
    there are 32 orientations to process and 10 different defocus values, then there
    would be a total of 10 batched-32 cross-correlations computed.

    NOTE: that this function returns a cross-correlogram with "same" mode (i.e. the
    same size as the input image). See numpy correlate docs for more information.

    Parameters
    ----------
    image_dft : torch.Tensor
        Real-fourier transform (RFFT) of the image with large image filters
        already applied. Has shape (H, W // 2 + 1).
    template_dft : torch.Tensor
        Real-fourier transform (RFFT) of the template volume to take Fourier
        slices from, as prepared by 'volume_to_rfft_fourier_slice'. Has shape
        (L, H, W // 2 + 1) where (L, H, W) is the (possibly zero-padded) real-space
        shape of the template volume. Slices are cropped back to the template size
        (h, w), which is taken from 'projective_filters'.
    rotation_matrices : torch.Tensor
        Rotation matrices to apply to the template volume. Has shape
        (num_orientations, 3, 3).
    projective_filters : torch.Tensor
        Multiplied 'ctf_filters' with 'whitening_filter_template'. Has shape
        (num_Cs, num_defocus, h, w // 2 + 1). Is RFFT and not fftshifted.
    apply_normalization : bool, optional
        Whether to apply normalization to the template projections, by default True
    requires_grad : bool, optional
        Whether the input is requires_grad. Default is False.
        If True, the input will be cloned before any in-place operations.
        If False, the input will be used as is.
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    image_shape_real : tuple[int, int] | None, optional
        True real-space shape ``(H, W)`` of the image. When None, it is inferred from
        ``image_dft`` assuming an untransposed ``(H, W // 2 + 1)`` RFFT layout.
        Default is None.
    noise_spectrum : torch.Tensor | None, optional
        Noise power spectrum of the image's template-sized patches, shape
        (h, w // 2 + 1), RFFT and not fftshifted. If given (with
        ``apply_normalization``), each projection is normalized by its noise-weighted
        power (:func:`~leopard_em.backend.utils.noise_weighted_power`) instead of its
        sum of squares. Default is None.

    Returns
    -------
    torch.Tensor
        Cross-correlation of the image with the template volume for each
        orientation and defocus value. Will have shape
        (num_Cs, num_defocus, num_orientations, H, W).
    """
    # Accounting for RFFT shape
    if image_shape_real is None:
        image_shape_real = _image_shape_from_rfft(image_dft)

    projection_shape_real = projection_shape_from_filters(projective_filters)

    num_Cs = projective_filters.shape[0]  # pylint: disable=invalid-name
    num_defocus = projective_filters.shape[1]

    cross_correlation = torch.empty(
        size=(
            num_Cs,
            num_defocus,
            rotation_matrices.shape[0],
            *image_shape_real,
        ),
        dtype=image_dft.real.dtype,  # Deduce the real dtype from complex DFT
        device=image_dft.device,
    )

    # Extract template-size central slices (cropping a padded volume and
    # applying the anisotropic magnification transform when provided)
    fourier_slice = extract_template_fourier_slices(
        template_dft=template_dft,
        rotation_matrices=rotation_matrices,
        projection_shape=projection_shape_real,
        mag_matrix=mag_matrix,
    )
    fourier_slice = torch.fft.ifftshift(fourier_slice, dim=(-2,))
    # Zero out the DC component (mean zero) - avoid in-place when requires_grad
    if requires_grad:
        fourier_slice = fourier_slice.clone()
    fourier_slice[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)
    fourier_slice = -1 * fourier_slice  # flip contrast

    # Apply the projective filters on a new batch dimension
    fourier_slice = fourier_slice[None, None, ...] * projective_filters[:, :, None, ...]
    noise_power = None
    if apply_normalization and noise_spectrum is not None:
        noise_power = noise_weighted_power(
            fourier_slice, noise_spectrum, projection_shape_real
        )

    # Inverse Fourier transform into real space and normalize
    projections = torch.fft.irfftn(fourier_slice, dim=(-2, -1))
    projections = torch.fft.ifftshift(projections, dim=(-2, -1))

    if apply_normalization:
        projections = normalize_template_projection_compiled(
            projections,
            projection_shape_real,
            image_shape_real,
            noise_power,
        )

    for j in range(num_defocus):
        for k in range(num_Cs):
            projections_dft = torch.fft.rfftn(
                projections[k, j, ...], dim=(-2, -1), s=image_shape_real
            )
            # Zero out DC component - clone first if requires_grad to avoid in-place
            if requires_grad:
                projections_dft = projections_dft.clone()
            projections_dft[..., 0, 0] = 0 + 0j

            # Cross correlation step by element-wise multiplication
            projections_dft = image_dft[None, ...] * projections_dft.conj()

            if requires_grad:
                # Don't use out= parameter to preserve autograd
                cross_correlation[k, j, ...] = torch.fft.irfftn(
                    projections_dft, dim=(-2, -1), s=image_shape_real
                )
            else:
                # Use out= parameter for memory efficiency
                torch.fft.irfftn(
                    projections_dft,
                    dim=(-2, -1),
                    s=image_shape_real,
                    out=cross_correlation[k, j, ...],
                )

    return cross_correlation


def _filtered_template_slices(
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    projective_filters: torch.Tensor,
    mag_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Filtered template slices before the inverse transform (DC at ``[0, 0]``).

    Template-size central slices (a padded volume cropped, the magnification
    transform applied when given), DC removed, contrast flipped and the projective
    filters applied on a new orientation dimension: shape
    (..., orientations, h, w // 2 + 1) for filters of shape (..., h, w // 2 + 1).
    """
    fourier_slice = extract_template_fourier_slices(
        template_dft=template_dft,
        rotation_matrices=rotation_matrices,
        projection_shape=projection_shape_from_filters(projective_filters),
        mag_matrix=mag_matrix,
    )
    fourier_slice = torch.fft.ifftshift(fourier_slice, dim=(-2,))
    fourier_slice[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)
    fourier_slice *= -1  # flip contrast

    # Apply the projective filters on a new orientation dimension
    return fourier_slice * projective_filters[..., None, :, :]


# pylint: disable=E1102
def do_batched_orientation_cross_correlate_cpu(
    image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    projective_filters: torch.Tensor,
    apply_normalization: bool = True,
    mag_matrix: torch.Tensor | None = None,
    image_shape_real: tuple[int, int] | None = None,
    noise_spectrum: torch.Tensor | None = None,
) -> torch.Tensor:
    """Same as `do_streamed_orientation_cross_correlate` but on the CPU.

    The only difference is that this function does not call into a compiled torch
    function for normalization.

    TODO: Figure out a better way to split up CPU/GPU functions while remaining
    performant and not duplicating code.

    Parameters
    ----------
    image_dft : torch.Tensor
        Real-fourier transform (RFFT) of the image with large image filters
        already applied. Has shape (H, W // 2 + 1).
    template_dft : torch.Tensor
        Real-fourier transform (RFFT) of the template volume to take Fourier
        slices from, as prepared by 'volume_to_rfft_fourier_slice'. Has shape
        (L, H, W // 2 + 1); may be zero-padded relative to the template size.
    rotation_matrices : torch.Tensor
        Rotation matrices to apply to the template volume. Has shape
        (orientations, 3, 3).
    projective_filters : torch.Tensor
        Multiplied 'ctf_filters' with 'whitening_filter_template'. Has shape
        (defocus_batch, h, w // 2 + 1). Is RFFT and not fftshifted.
    apply_normalization : bool, optional
        Whether to apply normalization to the template projections, by default True
    mag_matrix : torch.Tensor | None, optional
        Anisotropic magnification matrix of shape (2, 2). If None,
        no magnification transform is applied. Default is None.
    image_shape_real : tuple[int, int] | None, optional
        True real-space shape ``(H, W)`` of the image. When None, it is inferred from
        ``image_dft`` assuming an untransposed ``(H, W // 2 + 1)`` RFFT layout.
        Default is None.
    noise_spectrum : torch.Tensor | None, optional
        Noise power spectrum of the image's template-sized patches; see
        :func:`do_batched_orientation_cross_correlate`. Default is None.

    Returns
    -------
    torch.Tensor
        Cross-correlation for the batch of orientations and defocus values.s
    """
    # Accounting for RFFT shape
    if image_shape_real is None:
        image_shape_real = _image_shape_from_rfft(image_dft)

    projection_shape_real = projection_shape_from_filters(projective_filters)

    # Filtered projections, before normalization
    fourier_slice = _filtered_template_slices(
        template_dft, rotation_matrices, projective_filters, mag_matrix
    )
    noise_power = None
    if apply_normalization and noise_spectrum is not None:
        noise_power = noise_weighted_power(
            fourier_slice, noise_spectrum, projection_shape_real
        )
    projections = torch.fft.irfftn(fourier_slice, dim=(-2, -1))
    projections = torch.fft.ifftshift(projections, dim=(-2, -1))

    if apply_normalization:
        projections = normalize_template_projection(
            projections,
            projection_shape_real,
            image_shape_real,
            noise_power,
        )

    # Padded forward Fourier transform for cross-correlation
    projections_dft = torch.fft.rfftn(projections, dim=(-2, -1), s=image_shape_real)
    projections_dft[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)

    # Cross correlation step by element-wise multiplication
    projections_dft = image_dft[None, None, None, ...] * projections_dft.conj()
    cross_correlation = torch.fft.irfftn(
        projections_dft, dim=(-2, -1), s=image_shape_real
    )

    return cross_correlation


# pylint: disable=too-many-locals,E1102
def do_batched_orientation_frc(
    image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    projective_filters: torch.Tensor,
    apply_normalization: bool = True,
    mag_matrix: torch.Tensor | None = None,
    image_shape_real: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched projection and Fourier ring correlation with fixed filters.

    Parameters
    ----------
    image_dft : torch.Tensor
        Real-Fourier transform (RFFT) of the image with large-image filters applied.
    template_dft : torch.Tensor
        Real-Fourier transform (RFFT) of the template volume.
    rotation_matrices : torch.Tensor
        Rotation matrices for orientation offsets. Shape (num_orientations, 3, 3).
    projective_filters : torch.Tensor
        Filter stack with shape (num_Cs, num_defocus, h, w // 2 + 1).
    apply_normalization : bool, optional
        Whether to normalize real-space projections before FRC.
    mag_matrix : torch.Tensor | None, optional
        Optional anisotropic magnification matrix.
    image_shape_real : tuple[int, int] | None, optional
        True real-space shape ``(H, W)`` of the image. When None, it is inferred from
        ``image_dft`` assuming an untransposed ``(H, W // 2 + 1)`` RFFT layout.
        Default is None.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        - frc_values: shape (num_Cs, num_defocus, num_orientations, num_freq_bins)
        - frequency_bins: shape (num_freq_bins,)
    """
    if image_shape_real is None:
        image_shape_real = _image_shape_from_rfft(image_dft)

    projection_shape_real = projection_shape_from_filters(projective_filters)

    num_orientations = rotation_matrices.shape[0]
    num_cs = projective_filters.shape[0]
    num_defocus = projective_filters.shape[1]

    # Extract template-size central slices (cropping a padded volume and
    # applying the anisotropic magnification transform when provided)
    fourier_slice = extract_template_fourier_slices(
        template_dft=template_dft,
        rotation_matrices=rotation_matrices,
        projection_shape=projection_shape_real,
        mag_matrix=mag_matrix,
    )
    fourier_slice = torch.fft.ifftshift(fourier_slice, dim=(-2,))
    fourier_slice[..., 0, 0] = 0 + 0j
    fourier_slice *= -1

    fourier_slice = fourier_slice[None, None, ...] * projective_filters[:, :, None, ...]

    projections = torch.fft.irfftn(fourier_slice, dim=(-2, -1))
    projections = torch.fft.ifftshift(projections, dim=(-2, -1))

    if apply_normalization:
        if image_dft.device.type == "cuda":
            projections = normalize_template_projection_compiled(
                projections,
                projection_shape_real,
                image_shape_real,
            )
        else:
            projections = normalize_template_projection(
                projections,
                projection_shape_real,
                image_shape_real,
            )

    image_real = torch.fft.irfftn(image_dft, dim=(-2, -1), s=image_shape_real).real
    frequency_bins = torch.fft.rfftfreq(image_shape_real[-1], device=image_dft.device)
    num_freq_bins = int(frequency_bins.shape[0])
    frc_values = torch.empty(
        (num_cs, num_defocus, num_orientations, num_freq_bins),
        dtype=image_real.dtype,
        device=image_dft.device,
    )

    for j in range(num_defocus):
        for k in range(num_cs):
            for i in range(num_orientations):
                frc_values[k, j, i] = fsc(
                    projections[k, j, i].real,
                    image_real,
                )

    return frc_values, frequency_bins


# pylint: disable=E1102
def do_batched_orientation_cross_correlate_zipfft(
    image_dft: torch.Tensor,
    template_dft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    projective_filters: torch.Tensor,
    image_shape_real: tuple[int, int],
) -> torch.Tensor:
    """Batched projection and cross-correlation using zipfft backend.

    This function uses the zipfft library for accelerated 2D cross-correlation
    compared to `do_batched_orientation_cross_correlate`.

    NOTE: that this function returns a cross-correlogram with "same" mode (i.e. the
    same size as the input image). See numpy correlate docs for more information.

    Parameters
    ----------
    image_dft : torch.Tensor
        Real-fourier transform (RFFT) of the image with large image filters
        already applied. Unlike the other backends in this module, this tensor must
        already be transposed into the contiguous ``(W // 2 + 1, H)`` layout that the
        zipFFT kernel expects (see ``_prepare_image_dft`` in
        ``leopard_em.backend.core_match_template``).
    template_dft : torch.Tensor
        Real-fourier transform (RFFT) of the template volume to take Fourier
        slices from, as prepared by 'volume_to_rfft_fourier_slice'. Has shape
        (L, H, W // 2 + 1) where (L, H, W) is the (possibly zero-padded) real-space
        shape of the template volume. Slices are cropped back to the template size
        (h, w), which is taken from 'projective_filters'.
    rotation_matrices : torch.Tensor
        Rotation matrices to apply to the template volume. Has shape
        (num_orientations, 3, 3).
    projective_filters : torch.Tensor
        Multiplied 'ctf_filters' with 'whitening_filter_template'. Has shape
        (num_Cs, num_defocus, h, w // 2 + 1). Is RFFT and not fftshifted.
    image_shape_real : tuple[int, int]
        True real-space shape ``(H, W)`` of the image. Required rather than inferred,
        because ``image_dft`` arrives transposed and its axes alone are ambiguous.

    Returns
    -------
    torch.Tensor
        Cross-correlation of the image with the template volume for each
        orientation and defocus value. Will have shape
        (num_Cs, num_defocus, num_orientations, H, W).

    Raises
    ------
    ImportError
        If the optional ``zipfft`` package is not installed.
    ValueError
        If ``image_dft`` is not in the expected transposed layout for
        ``image_shape_real``, or if zipFFT has no compiled configuration for the
        given template and image shapes.
    """
    if zipfft is None:
        raise ImportError(
            "backend='zipfft' requires the optional 'zipfft' package, which is not "
            "installed in this environment. Install it from "
            "https://github.com/mgiammar/zipFFT, or select a different backend "
            "('streamed' or 'batched')."
        )

    # Accounting for RFFT shape
    projection_shape_real = projection_shape_from_filters(projective_filters)

    # 'image_shape_real' is the true (H, W)
    # 'transposed_dft_shape' is the layout the zipFFT reads
    transposed_dft_shape = (image_shape_real[1] // 2 + 1, image_shape_real[0])
    if tuple(image_dft.shape[-2:]) != transposed_dft_shape:
        raise ValueError(
            f"'image_dft' has trailing shape {tuple(image_dft.shape[-2:])}, but a "
            f"{image_shape_real} image transposed for zipFFT must have shape "
            f"{transposed_dft_shape}. Pass the DFT through '_prepare_image_dft'."
        )

    # NOTE: zipFFT only runs shapes it was compiled for, check here and raise error
    if image_shape_real not in zipfft_supported_image_shapes(projection_shape_real):
        raise ValueError(
            f"zipFFT has no compiled configuration for a {image_shape_real} image "
            f"with a {projection_shape_real} template. Compile the required shape, "
            f"or select the 'streamed' or 'batched' backend."
        )

    num_orientations = rotation_matrices.shape[0]
    num_Cs = projective_filters.shape[0]  # pylint: disable=invalid-name
    num_defocus = projective_filters.shape[1]

    # Output shape for cross-correlation
    output_shape = (
        image_shape_real[0] - projection_shape_real[0] + 1,
        image_shape_real[1] - projection_shape_real[1] + 1,
    )

    cross_correlation = torch.empty(
        size=(num_Cs, num_defocus, num_orientations, *output_shape),
        dtype=image_dft.real.dtype,
        device=image_dft.device,
    )

    # Extract template-size central slices (cropping a padded volume and
    # applying the anisotropic magnification transform when provided)
    fourier_slice = extract_template_fourier_slices(
        template_dft=template_dft,
        rotation_matrices=rotation_matrices,
        projection_shape=projection_shape_real,
    )
    fourier_slice = torch.fft.ifftshift(fourier_slice, dim=(-2,))
    fourier_slice[..., 0, 0] = 0 + 0j  # zero out the DC component (mean zero)
    fourier_slice *= -1  # flip contrast

    # Apply the projective filters on a new batch dimension
    fourier_slice = fourier_slice[None, None, ...] * projective_filters[:, :, None, ...]

    # Inverse Fourier transform into real space and normalize
    projections = torch.fft.irfftn(fourier_slice, dim=(-2, -1))
    projections = torch.fft.ifftshift(projections, dim=(-2, -1))
    projections = normalize_template_projection_compiled(
        projections,
        projection_shape_real,
        image_shape_real,
    )

    # Create workspace for FFT operations
    # Shape: (num_orientations, fft_size_y, fft_size_x // 2 + 1)
    corr_workspace = torch.empty(
        num_orientations,
        image_shape_real[0],
        image_shape_real[1] // 2 + 1,
        dtype=torch.complex64,
        device=image_dft.device,
    )

    # NOTE: zipFFT is compiled for a fixed set of (template, image, batch) configs.
    # Both this lookup and the trailing (fft_y, fft_x) arguments of
    # 'zipfft.padded_rconv2d.corr' below take the true (H, W), not the transposed buffer
    # layout.
    supported_batch_sizes = zipfft_supported_batch_sizes(
        projection_shape_real, image_shape_real
    )

    for j in range(num_defocus):
        for k in range(num_Cs):
            # Use zipfft for cross-correlation
            # projections[k, j, ...] has shape (num_orientations, H_proj, W_proj)
            # image_dft is already in the (W // 2 + 1, H) contiguous layout verified
            # by the 'transposed_dft_shape' check above
            # cross_correlation[k, j, ...] has shape (num_orientations, H_out, W_out)

            # NOTE: zipFFT only supports certain batch sizes for optimal performance.
            #       If requested orientation batch size not supported, fall back to
            #       per-orientation (batch=1) processing.
            if num_orientations in supported_batch_sizes:
                # pylint: disable=c-extension-no-member
                zipfft.padded_rconv2d.corr(
                    projections[k, j, ...],
                    corr_workspace,
                    image_dft,
                    cross_correlation[k, j, ...],
                    image_shape_real[0],
                    image_shape_real[1],
                )
            else:
                for i in range(num_orientations):
                    # pylint: disable=c-extension-no-member
                    zipfft.padded_rconv2d.corr(
                        projections[k, j, i, ...],
                        corr_workspace[i, ...],
                        image_dft,
                        cross_correlation[k, j, i, ...],
                        image_shape_real[0],
                        image_shape_real[1],
                    )

    # NOTE: zipFFT internally does not synchronize CUDA, so must do it manually
    torch.cuda.synchronize()

    return cross_correlation
