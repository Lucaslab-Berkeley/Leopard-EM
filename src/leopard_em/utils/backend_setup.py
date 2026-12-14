"""Backend setup and orchestration utility functions."""

import warnings
from typing import TYPE_CHECKING, Any

import pandas as pd
import torch
from torch_motion_correction.deformation_field import DeformationField

from leopard_em.pydantic_models.formats import LARGE_STD_PADDING, local_stat_padding
from leopard_em.utils.ctf_utils import _setup_ctf_kwargs_from_particle_stack
from leopard_em.utils.fourier_slice import (
    DEFAULT_FOURIER_PAD_FACTOR,
    volume_to_rfft_fourier_slice,
)
from leopard_em.utils.image_processing import apply_image_filtering

# Using the TYPE_CHECKING statement to avoid circular imports
if TYPE_CHECKING:
    from leopard_em.pydantic_models.config.correlation_filters import (
        PreprocessingFilters,
    )
    from leopard_em.pydantic_models.data_structures.particle_stack import (
        ParticleStackCSV,
        ParticleStackHDF5,
    )


# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
def _process_particle_images_for_filters(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    preprocessing_filters: "PreprocessingFilters",
    template: torch.Tensor,
    particle_images: torch.Tensor,
    apply_global_filtering: bool,
    fixed_image_filters: torch.Tensor | None,
    fixed_projective_filters: torch.Tensor | None,
    full_image_shape: tuple[int, int] | None = None,
    extracted_box_shape: tuple[int, int] | None = None,
    fixed_normalization_factor: torch.Tensor | None = None,
    *,
    pad_factor: float = DEFAULT_FOURIER_PAD_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process particle images and compute filters.

    Shared logic for both micrograph and particle image paths.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    template : torch.Tensor
        The 3D template volume.
    particle_images : torch.Tensor
        The particle images to process.
    apply_global_filtering : bool
        Whether global filtering was applied.
    fixed_image_filters : torch.Tensor | None
        Optional per-particle Fourier filters matching ``particle_images`` RFFT shape,
        applied when whitening particle images (same convention as
        ``construct_image_filters(..., output_shape=images_dft.shape[-2:])``).
    fixed_projective_filters : torch.Tensor | None
        Optional per-particle filters at template RFFT resolution for the correlation
        backend (same convention as historical ``construct_image_filters`` /
        ``construct_projective_filters`` template ``output_shape``).
    full_image_shape : tuple[int, int] | None
        Optional full image shape used for normalization scaling.
    extracted_box_shape : tuple[int, int] | None
        Optional extracted box shape used for normalization scaling.
    fixed_normalization_factor : torch.Tensor | None
        Optional precomputed per-particle normalization factors to reuse for
        each frame (old-style frame normalization).
    pad_factor : float, optional
        Zero-padding factor applied to the template volume before its 3D FFT, by
        default ``DEFAULT_FOURIER_PAD_FACTOR``. See
        :func:`leopard_em.utils.fourier_slice.volume_to_rfft_fourier_slice`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        A tuple containing:
        - particle_images_dft: The particle images in Fourier space
        - template_dft: The Fourier transformed template
        - projective_filters: Filters applied to template projections (backend)
    """
    device = template.device
    box_h, box_w = particle_stack.extracted_box_size
    filter_full_shape = full_image_shape or (box_h, box_w)
    filter_extracted_shape = extracted_box_shape or (box_h, box_w)

    if not apply_global_filtering:
        particle_images_dft = torch.fft.rfftn(particle_images, dim=(-2, -1))  # pylint: disable=not-callable
        particle_images_dft[..., 0, 0] = 0.0 + 0.0j  # Zero out DC component
        raw_particle_dft = particle_images_dft.detach()

        image_filters = fixed_image_filters
        if image_filters is None:
            with torch.no_grad():
                image_filters = particle_stack.construct_image_filters(
                    preprocessing_filters,
                    output_shape=particle_images_dft.shape[-2:],
                    images_dft=raw_particle_dft,
                ).to(device)

        particle_images_dft = apply_image_filtering(
            particle_stack,
            preprocessing_filters,
            particle_images_dft,
            full_image_shape=filter_full_shape,
            extracted_box_shape=filter_extracted_shape,
            precomputed_filter_stack=image_filters,
            precomputed_normalization_factor=fixed_normalization_factor,
        )

        projective_filters = fixed_projective_filters
        if projective_filters is None:
            with torch.no_grad():
                projective_filters = particle_stack.construct_image_filters(
                    preprocessing_filters,
                    output_shape=(template.shape[-2], template.shape[-1] // 2 + 1),
                    images_dft=raw_particle_dft,
                ).to(device)
    else:
        particle_images_dft = torch.fft.rfftn(particle_images, dim=(-2, -1))  # pylint: disable=not-callable
        particle_images_dft[..., 0, 0] = 0.0 + 0.0j
        if fixed_image_filters is not None and fixed_normalization_factor is not None:
            particle_images_dft = apply_image_filtering(
                particle_stack,
                preprocessing_filters,
                particle_images_dft,
                full_image_shape=filter_full_shape,
                extracted_box_shape=filter_extracted_shape,
                precomputed_filter_stack=fixed_image_filters,
                precomputed_normalization_factor=fixed_normalization_factor,
            )

        projective_filters = fixed_projective_filters
        if projective_filters is None:
            projective_filters = torch.ones(
                (
                    particle_images.shape[0],
                    template.shape[-2],
                    template.shape[-1] // 2 + 1,
                ),
                device=device,
            )
    template_dft = volume_to_rfft_fourier_slice(template, pad_factor=pad_factor)

    return (
        particle_images_dft,
        template_dft,
        projective_filters,
    )


# pylint: disable=too-many-arguments
def setup_frame_filters_particle_stack(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    preprocessing_filters: "PreprocessingFilters",
    template: torch.Tensor,
    particle_images: torch.Tensor,
    apply_global_filtering: bool = False,
    fixed_image_filters: torch.Tensor | None = None,
    fixed_projective_filters: torch.Tensor | None = None,
    fixed_normalization_factor: torch.Tensor | None = None,
    full_image_shape: tuple[int, int] | None = None,
    extracted_box_shape: tuple[int, int] | None = None,
    *,
    pad_factor: float = DEFAULT_FOURIER_PAD_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare backend image/template inputs for a per-frame particle stack.

    The frame-correlation path already extracts particles for a single movie frame,
    so this helper only handles particle-local filtering and template DFT setup.
    ``pad_factor`` is the template zero-padding factor passed to
    :func:`leopard_em.utils.fourier_slice.volume_to_rfft_fourier_slice`.
    """
    return _process_particle_images_for_filters(
        particle_stack=particle_stack,
        preprocessing_filters=preprocessing_filters,
        template=template,
        particle_images=particle_images,
        apply_global_filtering=apply_global_filtering,
        fixed_image_filters=fixed_image_filters,
        fixed_projective_filters=fixed_projective_filters,
        full_image_shape=full_image_shape,
        extracted_box_shape=extracted_box_shape,
        fixed_normalization_factor=fixed_normalization_factor,
        pad_factor=pad_factor,
    )


# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
def _setup_images_filters_from_micrographs(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    preprocessing_filters: "PreprocessingFilters",
    template: torch.Tensor,
    apply_global_filtering: bool,
    movie: torch.Tensor | None,
    deformation_field: DeformationField | None,
    particle_shifts: torch.Tensor | None,
    pre_exposure: float,
    fluence_per_frame: float,
    image_stack: torch.Tensor | None,
    particle_indices: list[pd.Index] | None,
    *,
    pad_factor: float = DEFAULT_FOURIER_PAD_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Setup images and filters when extracting from micrographs.

    Handles the case where images_are_particles=False.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    template : torch.Tensor
        The 3D template volume.
    apply_global_filtering : bool
        If True, apply filtering to the full micrograph before particle extraction.
    movie: torch.Tensor | None
        The movie tensor.
    deformation_field: DeformationField | None
        The deformation field tensor.
    particle_shifts: torch.Tensor | None
        The particle shifts tensor. If provided, takes precedence over
        deformation_field. Shape is (T, N, 2) where T is frames, N is particles.
    pre_exposure: float
        The pre-exposure fluence in electrons per Angstrom squared.
    fluence_per_frame: float
        The fluence per frame in electrons per Angstrom squared.
    image_stack: torch.Tensor | None
        The image stack tensor.
    particle_indices: list[pd.Index] | None
        The particle indices to process.
    pad_factor : float, optional
        Zero-padding factor applied to the template volume before its 3D FFT, by
        default ``DEFAULT_FOURIER_PAD_FACTOR``. See
        :func:`leopard_em.utils.fourier_slice.volume_to_rfft_fourier_slice`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        A tuple containing:
        - particle_images_dft: The particle images in Fourier space
        - template_dft: The Fourier transformed template
        - projective_filters: Filters applied to the template
    """
    device = template.device
    box_h, box_w = particle_stack.extracted_box_size
    projective_filters = None

    # Load micrograph images
    if image_stack is not None:
        micrograph_images = image_stack
        micrograph_indexes = particle_indices
        if micrograph_indexes is None:
            raise ValueError(
                "particle_indices must be provided when image_stack is provided."
            )
    else:
        micrograph_images, micrograph_indexes = (
            particle_stack.load_images_grouped_by_column(column_name="micrograph_path")
        )
        micrograph_images = micrograph_images.to(device)

    # Apply global filtering if needed
    if apply_global_filtering:
        img_h, img_w = micrograph_images.shape[-2:]
        micrograph_images_dft = torch.fft.rfftn(micrograph_images, dim=(-2, -1))  # pylint: disable=not-callable
        if micrograph_images.requires_grad:
            micrograph_images_dft = micrograph_images_dft.clone()
        micrograph_images_dft[..., 0, 0] = 0.0 + 0.0j  # Zero out DC component

        # Compute filters without gradient tracking (filters are just preprocessing)
        with torch.no_grad():
            projective_filters = particle_stack.construct_projective_filters(
                preprocessing_filters,
                output_shape=(template.shape[-2], template.shape[-1] // 2 + 1),
                images_dft=micrograph_images_dft.detach(),
                indices=micrograph_indexes,
            ).to(device)
        micrograph_images_dft = apply_image_filtering(
            particle_stack,
            preprocessing_filters,
            micrograph_images_dft,
            full_image_shape=(img_h, img_w),
            extracted_box_shape=(box_h + 1, box_w + 1),
        )
        micrograph_images = torch.fft.irfftn(  # pylint: disable=not-callable
            micrograph_images_dft, dim=(-2, -1), s=(img_h, img_w)
        )

    # Extract particle images
    if movie is not None and (
        deformation_field is not None or particle_shifts is not None
    ):
        particle_images = particle_stack.construct_image_stack_from_movie(
            movie=movie,
            deformation_field=deformation_field,
            particle_shifts=particle_shifts,
            pos_reference="top-left",
            handle_bounds="pad",
            padding_mode="reflect",
            padding_value=0.0,
            pre_exposure=pre_exposure,
            fluence_per_frame=fluence_per_frame,
        )
    else:
        # Not construct_image_stack: the micrographs may be globally filtered here, and
        # filtered crops must not end up in particle_stack.image_stack (to_hdf5 would
        # store them as unfiltered images).
        particle_images = particle_stack.crop_particle_regions(
            images=micrograph_images,
            indices=micrograph_indexes,
            extraction_size=particle_stack.extracted_box_size,
            pos_reference="top-left",
            padding_value=0.0,
            handle_bounds="pad",
            padding_mode="reflect",  # avoid issues of zeros
        )

    particle_images = particle_images.to(device)

    # Process particle images
    return _process_particle_images_for_filters(
        particle_stack=particle_stack,
        preprocessing_filters=preprocessing_filters,
        template=template,
        particle_images=particle_images,
        apply_global_filtering=apply_global_filtering,
        fixed_image_filters=None,
        fixed_projective_filters=projective_filters,
        pad_factor=pad_factor,
    )


# pylint: disable=too-many-arguments
def _setup_images_filters_from_particles(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    preprocessing_filters: "PreprocessingFilters",
    template: torch.Tensor,
    apply_global_filtering: bool,
    image_stack: torch.Tensor,
    *,
    pad_factor: float = DEFAULT_FOURIER_PAD_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Setup images and filters when images are already particles.

    Handles the case where images_are_particles=True. Filters are computed and
    applied per particle; global (whole-micrograph) filtering is not supported here.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    template : torch.Tensor
        The 3D template volume.
    apply_global_filtering : bool
        Must be False. Caller-provided particle images carry no record of how they
        were extracted or filtered, and there is no micrograph to filter globally.
    image_stack: torch.Tensor
        The image stack tensor (must be provided).
    pad_factor : float, optional
        Zero-padding factor applied to the template volume before its 3D FFT, by
        default ``DEFAULT_FOURIER_PAD_FACTOR``. See
        :func:`leopard_em.utils.fourier_slice.volume_to_rfft_fourier_slice`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        A tuple containing:
        - particle_images_dft: The particle images in Fourier space
        - template_dft: The Fourier transformed template
        - projective_filters: Filters applied to the template

    Raises
    ------
    ValueError
        If ``apply_global_filtering`` is True.
    """
    # The global branch of '_process_particle_images_for_filters' expects images
    # cropped from an already-filtered micrograph; given raw particle images it would
    # skip whitening and normalization altogether. Refuse rather than guess.
    if apply_global_filtering:
        raise ValueError(
            "Global (whole-micrograph) filtering is not possible for pre-extracted "
            "particle images (images_are_particles=True). Set "
            "apply_global_filtering=False to filter each particle image, or pass the "
            "micrographs (images_are_particles=False) to filter globally."
        )

    particle_images = image_stack.to(template.device)

    return _process_particle_images_for_filters(
        particle_stack=particle_stack,
        preprocessing_filters=preprocessing_filters,
        template=template,
        particle_images=particle_images,
        apply_global_filtering=False,
        fixed_image_filters=None,
        fixed_projective_filters=None,
        pad_factor=pad_factor,
    )


# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
def setup_images_filters_particle_stack(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    preprocessing_filters: "PreprocessingFilters",
    template: torch.Tensor,
    apply_global_filtering: bool = True,
    movie: torch.Tensor | None = None,
    deformation_field: DeformationField | None = None,
    particle_shifts: torch.Tensor | None = None,
    pre_exposure: float = 0.0,
    fluence_per_frame: float = 1.0,
    image_stack: torch.Tensor | None = None,
    particle_indices: list[pd.Index] | None = None,
    images_are_particles: bool = False,
    *,
    pad_factor: float = DEFAULT_FOURIER_PAD_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract and preprocess particle images and calculate filters.

    This function extracts particle images from a particle stack, performs FFT,
    applies filters, and prepares the template for further processing.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    template : torch.Tensor
        The 3D template volume.
    apply_global_filtering : bool, optional
        If True, apply filtering to the full micrograph before particle extraction.
        If False, filters are calculated and applied to the cropped particle images.
        Default is True. Must be False for pre-extracted particles
        (``images_are_particles=True``), which can only be filtered per particle.
    movie: torch.Tensor | None
        The movie tensor.
    deformation_field: DeformationField | None
        The deformation field tensor.
    particle_shifts: torch.Tensor | None
        The particle shifts tensor. If provided, takes precedence over
        deformation_field. Shape is (T, N, 2) where T is frames, N is particles.
    pre_exposure: float
        The pre-exposure fluence in electrons per Angstrom squared.
    fluence_per_frame: float
        The fluence per frame in electrons per Angstrom squared.
    image_stack: torch.Tensor | None
        The image stack tensor.
    particle_indices: list[pd.Index] | None
        The particle indices to process.
    images_are_particles: bool
        Whether the images are particles or not. Defaults to False.
    pad_factor : float, optional
        Zero-padding factor applied to the template volume before its 3D FFT, by
        default ``DEFAULT_FOURIER_PAD_FACTOR``. See
        :func:`leopard_em.utils.fourier_slice.volume_to_rfft_fourier_slice`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        A tuple containing:
        - particle_images_dft: The particle images in Fourier space
        - template_dft: The Fourier transformed template
        - projective_filters: Filters applied to the template
    """
    if images_are_particles:
        if image_stack is None:
            raise ValueError(
                "image_stack must be provided when images_are_particles=True."
            )
        return _setup_images_filters_from_particles(
            particle_stack=particle_stack,
            preprocessing_filters=preprocessing_filters,
            template=template,
            apply_global_filtering=apply_global_filtering,
            image_stack=image_stack,
            pad_factor=pad_factor,
        )
    return _setup_images_filters_from_micrographs(
        particle_stack=particle_stack,
        preprocessing_filters=preprocessing_filters,
        template=template,
        apply_global_filtering=apply_global_filtering,
        movie=movie,
        deformation_field=deformation_field,
        particle_shifts=particle_shifts,
        pre_exposure=pre_exposure,
        fluence_per_frame=fluence_per_frame,
        image_stack=image_stack,
        particle_indices=particle_indices,
        pad_factor=pad_factor,
    )


_CORR_AVERAGE_COLUMN = "correlation_average_path"
_CORR_STD_COLUMN = "correlation_variance_path"  # NOTE: actually per-pixel std


def _sanitize_corr_std(corr_std_stack: torch.Tensor) -> torch.Tensor:
    """Replace non-finite or non-positive standard deviations with a large value."""
    valid = torch.isfinite(corr_std_stack) & (corr_std_stack > 0)
    return torch.where(
        valid, corr_std_stack, torch.full_like(corr_std_stack, LARGE_STD_PADDING)
    )


# pylint: disable=too-many-arguments
def _setup_correlation_stacks_from_micrographs(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    mean_stack: torch.Tensor | None,
    std_stack: torch.Tensor | None,
    particle_indices: list[pd.Index] | None,
    extracted_box_size: tuple[int, int],
    device: torch.device,
    use_stored_local_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Setup per-particle correlation mean and std stacks from full-size maps.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    mean_stack : torch.Tensor | None
        Pre-loaded full-size correlation mean maps. If None, the particle stack's
        (stored or referenced) ``correlation_average_path`` maps are used.
    std_stack : torch.Tensor | None
        Pre-loaded full-size correlation standard deviation maps. If None, the
        particle stack's (stored or referenced) ``correlation_variance_path`` maps are
        used (the "correlation_variance" map holds the standard deviation).
    particle_indices : list[pd.Index] | None
        Row positions of the particles belonging to each pre-loaded map. Required when
        ``mean_stack`` or ``std_stack`` is provided.
    extracted_box_size : tuple[int, int]
        The size of the extracted (valid cross-correlation) box.
    device : torch.device
        The device to use.
    use_stored_local_stats : bool
        Use per-particle maps already held in ``particle_stack.local_stats`` (e.g.
        loaded from an HDF5 stack) when available. Defaults to True.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing:
        - corr_mean_stack: The mean correlation stack
        - corr_std_stack: The standard deviation correlation stack
    """
    provided = {_CORR_AVERAGE_COLUMN: mean_stack, _CORR_STD_COLUMN: std_stack}
    stacks: dict[str, torch.Tensor] = {}
    for column, full_maps in provided.items():
        if full_maps is None:
            stacks[column] = particle_stack.get_local_stat_maps(
                columns=[column],
                device=device,
                valid_size=extracted_box_size,
                use_stored=use_stored_local_stats,
            )[column]
            continue

        if particle_indices is None:
            raise ValueError(
                "particle_indices must be provided when mean_stack or std_stack is "
                "provided."
            )
        stacks[column] = particle_stack.crop_particle_regions(
            images=full_maps,
            indices=particle_indices,
            extraction_size=extracted_box_size,
            pos_reference="top-left",
            handle_bounds="pad",
            padding_mode="constant",
            padding_value=local_stat_padding(column),
        ).to(device)

    corr_mean_stack = stacks[_CORR_AVERAGE_COLUMN]
    corr_std_stack = _sanitize_corr_std(stacks[_CORR_STD_COLUMN])

    return corr_mean_stack, corr_std_stack


def _setup_correlation_stacks_from_particles(
    mean_stack: torch.Tensor | None,
    std_stack: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Setup correlation mean and std stacks from pre-loaded per-particle maps.

    Parameters
    ----------
    mean_stack : torch.Tensor | None
        Pre-loaded per-particle correlation mean stack.
    std_stack : torch.Tensor | None
        Pre-loaded per-particle correlation standard deviation stack.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing:
        - corr_mean_stack: The mean correlation stack
        - corr_std_stack: The standard deviation correlation stack

    Raises
    ------
    ValueError
        If mean_stack or std_stack are None, or their shapes differ.
    """
    if mean_stack is None or std_stack is None:
        raise ValueError(
            "mean_stack and std_stack must be provided when "
            "images_are_particles is True."
        )
    if mean_stack.shape != std_stack.shape:
        raise ValueError(
            f"mean_stack shape {tuple(mean_stack.shape)} does not match std_stack "
            f"shape {tuple(std_stack.shape)}."
        )

    return mean_stack, _sanitize_corr_std(std_stack)


def resolve_particle_image_source(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    apply_global_filtering: bool,
    movie_in_use: bool = False,
    warn_on_filter_switch: bool = True,
) -> tuple[torch.Tensor | None, bool]:
    """Decide whether to use the particle stack's stored image stack.

    Notes
    -----
    Whole-micrograph (global) filtering is impossible for pre-extracted particles, so a
    stored image stack can only be used with ``apply_global_filtering=False``.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack.
    apply_global_filtering : bool
        The requested filtering mode.
    movie_in_use : bool
        True when particles will be extracted from a movie (motion-corrected); the
        movie takes precedence over a stored image stack.
    warn_on_filter_switch : bool
        Deprecated and ignored. Requesting global filtering with a stored image stack
        now raises instead of warning and switching to per-particle filtering.

    Returns
    -------
    tuple[torch.Tensor | None, bool]
        The stored image stack to use (or None to extract particles from the
        micrographs/movie as usual) and the effective ``apply_global_filtering``.

    Raises
    ------
    ValueError
        If the stored image stack would be used and ``apply_global_filtering`` is True.
    """
    del warn_on_filter_switch  # deprecated, no longer used
    stored = particle_stack.get_stored_image_stack()
    if stored is None:
        return None, apply_global_filtering

    if movie_in_use:
        warnings.warn(
            "Ignoring the particle stack's stored image stack because particles are "
            "being extracted from a movie.",
            UserWarning,
            stacklevel=2,
        )
        return None, apply_global_filtering

    if apply_global_filtering:
        raise ValueError(
            "The particle stack stores its particle images, and global "
            "(whole-micrograph) filtering is not possible for pre-extracted particles. "
            "Set 'apply_global_filtering: false' to filter each stored particle image, "
            "or set 'use_stored_image_stack: false' on the particle stack to "
            "re-extract the particles from the micrographs and filter them globally."
        )
    return stored, False


def astigmatism_angle_tensor(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    device: torch.device,
) -> torch.Tensor:
    """Return the per-particle astigmatism angle as a tensor on ``device``."""
    return torch.tensor(
        particle_stack["astigmatism_angle"].to_numpy().copy(), device=device
    )


# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
def setup_static_particle_kwargs(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    template: torch.Tensor,
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    device_list: list,
    mean_stack: torch.Tensor | None = None,
    std_stack: torch.Tensor | None = None,
    particle_indices: list[pd.Index] | None = None,
    images_are_particles: bool = False,
) -> dict[str, Any]:
    """Build the image-independent half of the backend kwargs.

    These are the per-particle inputs that do not depend on per-image filtering:
    Euler angles/offsets, defocus values, correlation mean/std stacks, CTF kwargs,
    and the magnification matrix. They are shared by the standard particle path
    (:func:`setup_particle_backend_kwargs`) and the per-frame inspection path, which
    recomputes image filters separately for each frame.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    template : torch.Tensor
        The 3D template volume (used for device and CTF output shape).
    euler_angles : torch.Tensor
        The set of Euler angles to use.
    euler_angle_offsets : torch.Tensor
        The relative Euler angle offsets to search over.
    defocus_offsets : torch.Tensor
        The relative defocus values to search over.
    pixel_size_offsets : torch.Tensor
        The relative pixel size values to search over.
    device_list : list
        List of computational devices to use.
    mean_stack : torch.Tensor | None
        The correlation mean stack tensor.
    std_stack : torch.Tensor | None
        The correlation standard deviation stack tensor (the "correlation_variance"
        result map holds the standard deviation).
    particle_indices : list[pd.Index] | None
        Row positions of the particles belonging to each pre-loaded full-size map.
    images_are_particles : bool
        Whether the images are particles or not. Defaults to False.

    Returns
    -------
    dict[str, Any]
        Dictionary of the image-independent backend keyword arguments.
    """
    device = template.device
    extracted_box_size = particle_stack.geometry.valid_size

    # Setup correlation stacks
    if images_are_particles and (mean_stack is not None or std_stack is not None):
        corr_mean_stack, corr_std_stack = _setup_correlation_stacks_from_particles(
            mean_stack=mean_stack,
            std_stack=std_stack,
        )
    else:
        corr_mean_stack, corr_std_stack = _setup_correlation_stacks_from_micrographs(
            particle_stack=particle_stack,
            mean_stack=mean_stack,
            std_stack=std_stack,
            particle_indices=particle_indices,
            extracted_box_size=extracted_box_size,
            device=device,
        )

    # The best defocus values for each particle (+ astigmatism)
    defocus_u, defocus_v = particle_stack.get_absolute_defocus()
    defocus_u = defocus_u.to(device)
    defocus_v = defocus_v.to(device)
    defocus_angle = astigmatism_angle_tensor(particle_stack, device)

    ctf_kwargs = _setup_ctf_kwargs_from_particle_stack(
        particle_stack, (template.shape[-2], template.shape[-1])
    )

    # Extract mag_matrix from particle stack and convert to 2x2 tensor.
    # All particles should have the same mag_matrix value.
    mag_matrix_tensor = ctf_kwargs["mag_matrix"]

    return {
        "euler_angles": euler_angles,
        "euler_angle_offsets": euler_angle_offsets,
        "defocus_u": defocus_u,
        "defocus_v": defocus_v,
        "defocus_angle": defocus_angle,
        "defocus_offsets": defocus_offsets,
        "pixel_size_offsets": pixel_size_offsets,
        "corr_mean": corr_mean_stack,
        "corr_std": corr_std_stack,
        "ctf_kwargs": ctf_kwargs,
        "device": device_list,
        "mag_matrix": mag_matrix_tensor,
    }


# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
def setup_particle_backend_kwargs(
    particle_stack: "ParticleStackCSV | ParticleStackHDF5",
    template: torch.Tensor,
    preprocessing_filters: "PreprocessingFilters",
    euler_angles: torch.Tensor,
    euler_angle_offsets: torch.Tensor,
    defocus_offsets: torch.Tensor,
    pixel_size_offsets: torch.Tensor,
    apply_global_filtering: bool,
    device_list: list,
    movie: torch.Tensor | None = None,
    deformation_field: DeformationField | None = None,
    particle_shifts: torch.Tensor | None = None,
    pre_exposure: float = 0.0,
    fluence_per_frame: float = 1.0,
    image_stack: torch.Tensor | None = None,
    mean_stack: torch.Tensor | None = None,
    std_stack: torch.Tensor | None = None,
    particle_indices: list[pd.Index] | None = None,
    images_are_particles: bool = False,
    *,
    pad_factor: float = DEFAULT_FOURIER_PAD_FACTOR,
) -> dict[str, Any]:
    """Create common kwargs dictionary for template backend functions.

    This function extracts the common code between RefineTemplateManager and
    OptimizeTemplateManager's make_backend_core_function_kwargs methods.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack containing images to process.
    template : torch.Tensor
        The 3D template volume.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    euler_angles : torch.Tensor
        The set of Euler angles to use.
    euler_angle_offsets : torch.Tensor
        The relative Euler angle offsets to search over.
    defocus_offsets : torch.Tensor
        The relative defocus values to search over.
    pixel_size_offsets : torch.Tensor
        The relative pixel size values to search over.
    apply_global_filtering : bool
        If True, apply filtering to the full micrograph before particle extraction.
        If False, filters are calculated and applied to the cropped particle images.
    device_list : list
        List of computational devices to use.
    movie: torch.Tensor | None
        The movie tensor.
    deformation_field: DeformationField | None
        The deformation field tensor.
    particle_shifts: torch.Tensor | None
        The particle shifts tensor. If provided, takes precedence over
        deformation_field. Shape is (T, N, 2) where T is frames, N is particles.
    pre_exposure: float
        The pre-exposure fluence in electrons per Angstrom squared.
    fluence_per_frame: float
        The fluence per frame in electrons per Angstrom squared.
    image_stack: torch.Tensor | None
        The image stack tensor.
    mean_stack: torch.Tensor | None
        The mean stack tensor.
    std_stack: torch.Tensor | None
        The std stack tensor.
    particle_indices: list[pd.Index] | None
        The particle indices to process.
    images_are_particles: bool
        Whether the images are particles or not. Defaults to False.
    pad_factor : float, optional
        Zero-padding factor applied to the template volume before its 3D FFT, by
        default ``DEFAULT_FOURIER_PAD_FACTOR``. See
        :func:`leopard_em.utils.fourier_slice.volume_to_rfft_fourier_slice`.

    Returns
    -------
    dict[str, Any]
        Dictionary of keyword arguments for backend functions.

    Notes
    -----
    When no ``image_stack`` is passed and the particle stack holds a stored image stack
    (see :func:`resolve_particle_image_source`), the stored particle images are used
    with per-particle filtering instead of extracting from the micrographs; this
    requires ``apply_global_filtering=False`` and raises ``ValueError`` otherwise. This
    only happens when ``mean_stack``, ``std_stack`` and ``particle_indices`` are not
    given either: those describe full-size micrograph maps, so the micrographs are used.
    """
    caller_gave_micrograph_inputs = (
        mean_stack is not None or std_stack is not None or particle_indices is not None
    )
    if image_stack is None and not caller_gave_micrograph_inputs:
        movie_in_use = movie is not None and (
            deformation_field is not None or particle_shifts is not None
        )
        stored_images, apply_global_filtering = resolve_particle_image_source(
            particle_stack=particle_stack,
            apply_global_filtering=apply_global_filtering,
            movie_in_use=movie_in_use,
        )
        if stored_images is not None:
            image_stack = stored_images
            images_are_particles = True

    static_kwargs = setup_static_particle_kwargs(
        particle_stack=particle_stack,
        template=template,
        euler_angles=euler_angles,
        euler_angle_offsets=euler_angle_offsets,
        defocus_offsets=defocus_offsets,
        pixel_size_offsets=pixel_size_offsets,
        device_list=device_list,
        mean_stack=mean_stack,
        std_stack=std_stack,
        particle_indices=particle_indices,
        images_are_particles=images_are_particles,
    )

    (
        particle_images_dft,
        template_dft,
        projective_filters,
    ) = setup_images_filters_particle_stack(
        particle_stack=particle_stack,
        preprocessing_filters=preprocessing_filters,
        template=template,
        apply_global_filtering=apply_global_filtering,
        movie=movie,
        deformation_field=deformation_field,
        particle_shifts=particle_shifts,
        pre_exposure=pre_exposure,
        fluence_per_frame=fluence_per_frame,
        image_stack=image_stack,
        particle_indices=particle_indices,
        images_are_particles=images_are_particles,
        pad_factor=pad_factor,
    )

    return {
        **static_kwargs,
        "particle_stack_dft": particle_images_dft,
        "template_dft": template_dft,
        "projective_filters": projective_filters,
    }
