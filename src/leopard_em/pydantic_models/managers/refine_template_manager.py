"""Pydantic model for running the refine template program."""

import math
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import ConfigDict, Field
from torch_motion_correction.deformation_field import DeformationField

from leopard_em.backend.core_refine_template import (
    calibrate_noise_spectra,
    core_refine_template,
    estimate_noise_spectra,
    null_orientation_euler_angles,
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
from leopard_em.pydantic_models.custom_types import BaseModel2DTM, ExcludedTensor
from leopard_em.pydantic_models.data_structures import (
    AnyParticleStack,
    ParticleStackCSV,
    ParticleStackHDF5,
    export_particle_stack,
)
from leopard_em.pydantic_models.data_structures.particle_stack import (
    _warn_allow_file_overwrite_deprecated,
)
from leopard_em.pydantic_models.data_structures.particle_stack._table import (
    apply_position_offsets,
)
from leopard_em.pydantic_models.data_structures.particle_stack.export import (
    check_output_not_input,
)
from leopard_em.pydantic_models.formats import (
    LARGE_STD_PADDING,
    REFINED_DF_COLUMN_ORDER,
    result_column_order,
)
from leopard_em.pydantic_models.results.match_template_result import (
    check_file_path_and_permissions,
)
from leopard_em.utils.backend_setup import setup_particle_backend_kwargs
from leopard_em.utils.data_io import (
    load_mrc_volume,
    load_template_tensor,
    read_particle_shifts_from_csv,
)
from leopard_em.utils.fourier_slice import projection_shape_from_filters

# Level calibration of the noise-weighted norm (RefineTemplateManager.noise_spectra):
# orientations scored per particle, enough for about this many hypotheses per stack
# (the level's relative error is then ~sqrt(2 / hypotheses), ~0.3 % in z^2)
NOISE_CALIBRATION_HYPOTHESES = 65536
MIN_NOISE_CALIBRATION_ORIENTATIONS = 256
MAX_NOISE_CALIBRATION_ORIENTATIONS = 4096


class RefineTemplateManager(BaseModel2DTM):
    """Model holding parameters necessary for running the refine template program.

    Attributes
    ----------
    template_volume_path : str
        Path to the template volume MRC file.
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        Particle stack object containing particle data. Use ``ParticleStackCSV`` for a
        CSV-backed particle table or ``ParticleStackHDF5`` for an HDF5-backed one. Both
        expose the same in-memory API.
    defocus_refinement_config : DefocusSearchConfig
        Configuration for defocus refinement.
    pixel_size_refinement_config : PixelSizeSearchConfig
        Configuration for pixel size refinement.
    orientation_refinement_config : RefineOrientationConfig
        Configuration for orientation refinement.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    computational_config : ComputationalConfigRefine
        What computational resources to allocate for the program.
    apply_global_filtering : bool
        If True, apply filtering to the full micrograph before particle extraction.
        If False, filter are calculated and applied to the cropped particle images.
        Default is True.
    local_statistics_orientations : int
        With ``apply_global_filtering=False``, the number of random orientations
        (uniform over SO(3), fixed seed) over which each particle's correlation mean
        and standard deviation are recomputed from its own filtered image, pooled
        over the correlation window, in place of the search's per-pixel statistics.
        The search's statistics were measured under the micrograph's filters, so a
        particle filtered on its own correlates on another scale wherever its
        spectrum differs from the micrograph's, which inflates (or deflates) its
        refined z-score. 0 keeps the search's statistics. Ignored with
        ``apply_global_filtering=True``. Used by both refine backends and by
        ``run_differentiable_refine``, where the statistics carry no gradient.
        Default is 256, about a third of the cost of 1024 with z-scores within
        about 1 % of 1024's.
    projection_normalization : Literal["euclidean", "noise_weighted"]
        How each filtered template projection is normalized. ``"euclidean"``
        (default) divides by its sum of squares: the correlation is unit-variance on
        noise only if the whitened image is flat where the projection has power, and
        the CTF puts that power on residual Thon rings and on the whitening's radial
        error, ~1.02-1.05 too wide. ``"noise_weighted"`` divides by
        ``sqrt(sum_k W_k |P_k|^2 S_k / (h w))``, with ``S`` the whitened particle
        images' noise power spectrum on the template grid, pooled per micrograph
        (:func:`~leopard_em.backend.core_refine_template.estimate_noise_spectra`).
        ``S``'s shape makes every hypothesis's noise variance the same; its level is
        set so that the correlation's variance over random orientations at each
        particle's pixel equals ``corr_std^2`` there
        (:func:`~leopard_em.backend.core_refine_template.calibrate_noise_spectra`),
        which makes the refined z unit-variance on noise for any template size. The
        statistics must be the mean and standard deviation over the search's
        orientations at each pixel, as a 2DTM search computes them.
    template_volume : ExcludedTensor
        The template volume tensor (excluded from serialization).
    movie_config : MovieConfig
        Configuration for the movie.
    position_refinement_config : PositionRefinementConfig
        How particle positions are searched by the ``"gemm"`` backend (window
        half-width and FFT centering). Defaults to a +/- 2 pixel window.

    Methods
    -------
    TODO serialization/import methods
    __init__(self, skip_mrc_preloads: bool = False, **data: Any)
        Initialize the refine template manager.
    make_backend_core_function_kwargs(self) -> dict[str, Any]
        Create the kwargs for the backend refine_template core function.
    run_refine_template(self, correlation_batch_size: int = 32,
                        particle_batch_size: int | None = None) -> None
        Run the refine template program.
    refine_result_to_dataframe(self, result, prefer_refined_angles: bool = True)
        -> pd.DataFrame
        Build the refined particle DataFrame from a backend result (no I/O).
    export_results(self, output_dataframe_path: str, result, ...) -> None
        Build the refined DataFrame and write it to disk, matching the input
        particle_stack's back-end by default (override with `output_format`).
    """

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)

    template_volume_path: str  # In df per-particle, but ensure only one reference
    particle_stack: AnyParticleStack
    defocus_refinement_config: DefocusSearchConfig
    pixel_size_refinement_config: PixelSizeSearchConfig
    orientation_refinement_config: RefineOrientationConfig
    preprocessing_filters: PreprocessingFilters
    computational_config: ComputationalConfigRefine
    movie_config: MovieConfig
    apply_global_filtering: bool = True
    position_refinement_config: PositionRefinementConfig = Field(
        default_factory=PositionRefinementConfig
    )
    local_statistics_orientations: int = Field(default=256, ge=0)
    projection_normalization: Literal["euclidean", "noise_weighted"] = "euclidean"

    # Excluded tensors
    template_volume: ExcludedTensor

    def __init__(self, skip_mrc_preloads: bool = False, **data: Any):
        super().__init__(**data)

        # Load the data from the MRC files
        if not skip_mrc_preloads:
            self.template_volume = load_mrc_volume(self.template_volume_path)

    def make_backend_core_function_kwargs(
        self,
        prefer_refined_angles: bool = True,
        template_tensor: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Create the kwargs for the backend refine_template core function.

        Parameters
        ----------
        prefer_refined_angles : bool
            Whether to use the refined angles from the particle stack. Defaults to
            True.
        template_tensor : torch.Tensor | None
            Optional template volume override. If None, the configured template
            volume/path is used.
        """
        # Ensure the template is loaded in as a Tensor object
        if template_tensor is None:
            template = load_template_tensor(
                template_volume=self.template_volume,
                template_volume_path=self.template_volume_path,
            )
        else:
            template = load_template_tensor(template_volume=template_tensor)

        # The set of "best" euler angles from match template search
        # Check if refined angles exist, otherwise use the original angles
        euler_angles = self.particle_stack.get_euler_angles(prefer_refined_angles)

        # The relative Euler angle offsets to search over
        euler_angle_offsets = self.orientation_refinement_config.euler_angles_offsets

        # The relative defocus values to search over
        defocus_offsets = self.defocus_refinement_config.defocus_values

        # The relative pixel size values to search over
        pixel_size_offsets = self.pixel_size_refinement_config.pixel_size_values

        # Load movie, deformation field, and particle shifts
        movie = self.movie_config.movie
        particle_shifts = None
        deformation_field = None

        if self.movie_config.enabled:
            # Particle shifts take precedence over deformation field
            if self.movie_config.particle_shifts_path:
                if movie is None:
                    raise ValueError(
                        "Movie must be loaded when using particle shifts. "
                        "Ensure movie_path is set and movie is enabled."
                    )
                t, _, _ = movie.shape
                num_particles = self.particle_stack.num_particles
                particle_shifts = read_particle_shifts_from_csv(
                    csv_path=self.movie_config.particle_shifts_path,
                    num_frames=t,
                    num_particles=num_particles,
                )
            else:
                # Use deformation field if particle shifts not provided
                deformation_field_tensor = self.movie_config.deformation_field
                if deformation_field_tensor is not None:
                    deformation_field = DeformationField(
                        data=deformation_field_tensor,
                        grid_type="catmull_rom",
                    )

        # Use the common utility function to set up the backend kwargs
        # pylint: disable=duplicate-code
        return setup_particle_backend_kwargs(
            particle_stack=self.particle_stack,
            template=template,
            preprocessing_filters=self.preprocessing_filters,
            euler_angles=euler_angles,
            euler_angle_offsets=euler_angle_offsets,
            defocus_offsets=defocus_offsets,
            pixel_size_offsets=pixel_size_offsets,
            apply_global_filtering=self.apply_global_filtering,
            movie=movie,
            deformation_field=deformation_field,
            particle_shifts=particle_shifts,
            pre_exposure=self.movie_config.pre_exposure,
            fluence_per_frame=self.movie_config.fluence_per_frame,
            device_list=self.computational_config.gpu_devices,
            pad_factor=self.computational_config.template_pad_factor,
        )

    def make_differentiable_backend_kwargs(
        self,
        image_stack: torch.Tensor,
        mean_stack: torch.Tensor,
        std_stack: torch.Tensor,
        particle_indices: list[pd.Index],
        template_tensor: torch.Tensor | None = None,
        prefer_refined_angles: bool = True,
        images_are_particles: bool = False,
    ) -> dict[str, Any]:
        """Create the kwargs for the backend differentiable refine core function.

        Parameters
        ----------
        image_stack : torch.Tensor
            Pre-loaded image stack tensor.
        mean_stack : torch.Tensor
            Pre-loaded mean stack tensor.
        std_stack : torch.Tensor
            Pre-loaded std stack tensor.
        particle_indices : list[pd.Index]
            The particle indices to process.
        template_tensor : torch.Tensor | None
            Pre-loaded template tensor. If None, will be loaded from the template volume
            path. Defaults to None.
        prefer_refined_angles : bool
            Whether to use the refined angles from the particle stack. Defaults to
            True.
        images_are_particles : bool
            Whether the images are particles or not. Defaults to False.
        """
        # Determine device from image_stack
        device = image_stack.device
        # Ensure the template is loaded in as a Tensor object
        if template_tensor is None:
            template = load_template_tensor(
                template_volume=self.template_volume,
                template_volume_path=self.template_volume_path,
            ).to(device)
        else:
            template = template_tensor.to(device)

        # The set of "best" euler angles from match template search
        # Check if refined angles exist, otherwise use the original angles
        euler_angles = self.particle_stack.get_euler_angles(prefer_refined_angles)
        euler_angles = euler_angles.to(device)

        # The relative Euler angle offsets to search over
        euler_angle_offsets = self.orientation_refinement_config.euler_angles_offsets
        # The relative defocus values to search over
        defocus_offsets = self.defocus_refinement_config.defocus_values
        # The relative pixel size values to search over
        pixel_size_offsets = self.pixel_size_refinement_config.pixel_size_values

        # Use the common utility function to set up the backend kwargs
        # pylint: disable=duplicate-code
        return setup_particle_backend_kwargs(
            particle_stack=self.particle_stack,
            template=template,
            preprocessing_filters=self.preprocessing_filters,
            euler_angles=euler_angles,
            euler_angle_offsets=euler_angle_offsets,
            defocus_offsets=defocus_offsets,
            pixel_size_offsets=pixel_size_offsets,
            apply_global_filtering=self.apply_global_filtering,
            device_list=[device],
            image_stack=image_stack,
            mean_stack=mean_stack,
            std_stack=std_stack,
            particle_indices=particle_indices,
            images_are_particles=images_are_particles,
            pad_factor=self.computational_config.template_pad_factor,
        )

    def run_refine_template(
        self,
        output_dataframe_path: str,
        correlation_batch_size: int = 32,
        output_format: Literal["csv", "hdf5"] | None = None,
        allow_file_overwrite: bool | None = None,
        particle_batch_size: int | None = None,
    ) -> None:
        """Run the refine template program and export the resultant DataFrame.

        Parameters
        ----------
        output_dataframe_path : str
            Path to save the refined particle data.
        correlation_batch_size : int
            Number of orientations to process in one batch, defaults to 32.
        output_format : Literal["csv", "hdf5"] | None
            Output back-end to write. Defaults to None, which infers it from the
            extension of ``output_dataframe_path`` (``.csv`` / ``.h5``, ``.hdf5``) and
            otherwise matches the back-end of ``self.particle_stack``.
        allow_file_overwrite : bool | None
            Deprecated and ignored; an existing file at ``output_dataframe_path`` is
            always overwritten (atomically), unless it is the input particle stack's
            file, which raises ``ValueError``.
        particle_batch_size : int | None
            Number of particles each GPU moves to the device and refines at once, to
            bound GPU memory for large particle stacks. Defaults to None (all of a
            GPU's particles at once).
        """
        if allow_file_overwrite is not None:
            _warn_allow_file_overwrite_deprecated()
        # Fail before the run if the output would replace the input stack or the
        # output directory is not writable
        check_output_not_input([output_dataframe_path], self.particle_stack)
        check_file_path_and_permissions(output_dataframe_path, allow_overwrite=True)

        backend_kwargs = self.make_backend_core_function_kwargs()

        result = self.get_refine_result(
            backend_kwargs,
            correlation_batch_size,
            particle_batch_size=particle_batch_size,
        )

        self.export_results(
            output_dataframe_path=output_dataframe_path,
            result=result,
            output_format=output_format,
        )

    # pylint: disable=too-many-positional-arguments,too-many-arguments
    def run_differentiable_refine(
        self,
        output_dataframe_path: str,
        image_stack: torch.Tensor,
        mean_stack: torch.Tensor,
        std_stack: torch.Tensor,
        particle_indices: list[pd.Index],
        template_tensor: torch.Tensor | None = None,
        correlation_batch_size: int = 32,
        images_are_particles: bool = False,
        output_format: Literal["csv", "hdf5"] | None = None,
        allow_file_overwrite: bool | None = None,
        particle_batch_size: int | None = None,
    ) -> None:
        """Run the differentiable refine template program and export the DataFrame.

        Parameters
        ----------
        output_dataframe_path : str
            Path to save the refined particle data.
        image_stack : torch.Tensor
            Pre-loaded image stack tensor.
        mean_stack : torch.Tensor
            Pre-loaded mean stack tensor.
        std_stack : torch.Tensor
            Pre-loaded std stack tensor.
        particle_indices : list[pd.Index]
            The particle indices to process.
        template_tensor : torch.Tensor | None
            Pre-loaded template tensor. If None, will be loaded from the template volume
            path. Defaults to None.
        correlation_batch_size : int
            Number of cross-correlations to process in one batch, defaults to 32.
        images_are_particles : bool
            Whether the images are particles or not. Defaults to False. Particle
            images can only be filtered per particle, so this requires
            ``apply_global_filtering=False``; with ``apply_global_filtering=True`` a
            ``ValueError`` is raised.
        output_format : Literal["csv", "hdf5"] | None
            Output back-end to write. Defaults to None, which infers it from the
            extension of ``output_dataframe_path`` (``.csv`` / ``.h5``, ``.hdf5``) and
            otherwise matches the back-end of ``self.particle_stack``.
        allow_file_overwrite : bool | None
            Deprecated and ignored; an existing file at ``output_dataframe_path`` is
            always overwritten (atomically), unless it is the input particle stack's
            file, which raises ``ValueError``.
        particle_batch_size : int | None
            Number of particles each GPU moves to the device and refines at once, to
            bound GPU memory for large particle stacks. Defaults to None (all of a
            GPU's particles at once).
        """
        if allow_file_overwrite is not None:
            _warn_allow_file_overwrite_deprecated()
        # Fail before the run if the output would replace the input stack or the
        # output directory is not writable
        check_output_not_input([output_dataframe_path], self.particle_stack)
        check_file_path_and_permissions(output_dataframe_path, allow_overwrite=True)

        backend_kwargs = self.make_differentiable_backend_kwargs(
            image_stack=image_stack,
            mean_stack=mean_stack,
            std_stack=std_stack,
            template_tensor=template_tensor,
            particle_indices=particle_indices,
            images_are_particles=images_are_particles,
        )

        result = self.get_refine_result(
            backend_kwargs,
            correlation_batch_size,
            use_differentiable=True,
            particle_batch_size=particle_batch_size,
        )

        self.export_results(
            output_dataframe_path=output_dataframe_path,
            result=result,
            output_format=output_format,
        )

    def get_refine_result(
        self,
        backend_kwargs: dict,
        correlation_batch_size: int = 32,
        use_differentiable: bool = False,
        particle_batch_size: int | None = None,
    ) -> dict[str, np.ndarray | torch.Tensor]:
        """Get refine template result.

        Parameters
        ----------
        backend_kwargs : dict
            Keyword arguments for the backend processing
        correlation_batch_size : int
            Number of orientations to process at once. Defaults to 32.
        use_differentiable : bool
            If True, run with grad mode enabled and return the result as tensors, so
            the refined cross-correlation and z-score carry gradients to any input
            that requires grad. If False, return numpy arrays. Defaults to False.
        particle_batch_size : int | None
            Number of particles each GPU moves to the device and refines at once, to
            bound GPU memory for large particle stacks. Defaults to None (all of a
            GPU's particles at once).

        Returns
        -------
        dict[str, np.ndarray | torch.Tensor]
            The result of the refine template program. Returns torch.Tensor
            for differentiable refine, np.ndarray for regular refine.
        """
        refine_options: dict[str, Any] = {
            "batch_size": correlation_batch_size,
            "num_cuda_streams": self.computational_config.num_cpus,
            "backend": self.computational_config.backend,
            "shift_search_radius": self.position_refinement_config.shift_search_radius,
            "fft_centering": self.position_refinement_config.fft_centering,
            "particle_batch_size": particle_batch_size,
        }
        if self._uses_local_statistics():
            # per-particle filters: the search's statistics do not match (see the
            # local_statistics_orientations attribute)
            refine_options["null_euler_angles"] = null_orientation_euler_angles(
                self.local_statistics_orientations
            )
        if self.projection_normalization == "noise_weighted":
            refine_options["noise_spectra"] = self.noise_spectra(backend_kwargs)
        if use_differentiable:
            with torch.enable_grad():
                tensor_result: dict[str, np.ndarray | torch.Tensor] = {
                    **core_refine_template(**refine_options, **backend_kwargs)
                }
            return tensor_result

        result = core_refine_template(**refine_options, **backend_kwargs)
        return {k: v.cpu().numpy() for k, v in result.items()}

    def noise_spectra(self, backend_kwargs: dict) -> torch.Tensor:
        """Noise power spectra of the backend's particle images, one per micrograph.

        The shape comes from
        :func:`~leopard_em.backend.core_refine_template.estimate_noise_spectra`: the
        particles are pooled by ``micrograph_path`` when the particle stack has one
        row per backend particle, else all together, each periodogram weighted by
        ``1 / sigma^2`` (``sigma`` the mean of the particle's ``corr_std`` over its
        valid crop; padded values left out, a particle with none left out of the
        pool).

        The level is then set by
        :func:`~leopard_em.backend.core_refine_template.calibrate_noise_spectra`
        when the z-score uses the particle stack's statistics: each micrograph's
        spectra are scaled so the correlation's variance over
        ``NOISE_CALIBRATION_HYPOTHESES / N`` (at least
        ``MIN_NOISE_CALIBRATION_ORIENTATIONS``) uniform random orientations, at the
        centre of each valid crop, equals ``corr_std^2`` there. With per-particle
        statistics (``local_statistics_orientations``) the z-score does not depend on
        the level, and it is left as estimated.

        Parameters
        ----------
        backend_kwargs : dict
            The backend keyword arguments (``particle_stack_dft``,
            ``projective_filters``, ``corr_std``, ``template_dft``, the defocus
            arrays, ``ctf_kwargs``, ``mag_matrix`` and ``device``).

        Returns
        -------
        torch.Tensor
            Shape ``(N, h, w // 2 + 1)``.
        """
        particle_stack_dft = backend_kwargs["particle_stack_dft"].detach()
        filters = backend_kwargs["projective_filters"]
        template_shape = projection_shape_from_filters(filters)
        groups = None
        num = particle_stack_dft.shape[0]
        try:
            paths = self.particle_stack["micrograph_path"]
        except KeyError:
            paths = None
        if paths is not None and len(paths) == num:
            codes, _ = pd.factorize(paths.astype(str))
            groups = torch.as_tensor(codes, device=particle_stack_dft.device)
        with torch.no_grad():
            std = backend_kwargs["corr_std"].detach().to(torch.float64)
            valid = torch.isfinite(std) & (std > 0) & (std < LARGE_STD_PADDING / 2)
            count = valid.flatten(1).sum(dim=1)
            mean = torch.where(valid, std, 0.0).flatten(1).sum(dim=1) / count.clamp(
                min=1
            )
            weights = torch.where(count > 0, 1.0 / mean.square(), 0.0)
            spectra = estimate_noise_spectra(
                particle_stack_dft,
                template_shape,
                groups,
                weights=weights.to(particle_stack_dft.device),
            )
            if self._uses_local_statistics():
                return spectra
            centre = std[:, std.shape[-2] // 2, std.shape[-1] // 2]
            centre_valid = valid[:, std.shape[-2] // 2, std.shape[-1] // 2]
            usable = max(1, int(centre_valid.sum()))
            num_orient = min(
                MAX_NOISE_CALIBRATION_ORIENTATIONS,
                max(
                    MIN_NOISE_CALIBRATION_ORIENTATIONS,
                    math.ceil(NOISE_CALIBRATION_HYPOTHESES / usable),
                ),
            )
            devices = backend_kwargs.get("device") or [particle_stack_dft.device]
            return calibrate_noise_spectra(
                spectra,
                particle_stack_dft,
                backend_kwargs["template_dft"].detach(),
                filters.detach(),
                backend_kwargs["defocus_u"],
                backend_kwargs["defocus_v"],
                backend_kwargs["defocus_angle"],
                backend_kwargs["ctf_kwargs"],
                torch.where(centre_valid, centre, torch.nan),
                null_orientation_euler_angles(num_orient),
                groups=groups,
                mag_matrix=backend_kwargs.get("mag_matrix"),
                device=devices[0],
            )

    def _uses_local_statistics(self) -> bool:
        """Whether the backend replaces the stack's statistics by per-particle ones."""
        return (
            not self.apply_global_filtering and self.local_statistics_orientations > 0
        )

    # pylint: disable=too-many-locals
    def refine_result_to_dataframe(
        self,
        result: dict[str, np.ndarray | torch.Tensor],
        prefer_refined_angles: bool = True,
    ) -> pd.DataFrame:
        """Convert refine template result to a DataFrame.

        Parameters
        ----------
        result : dict[str, np.ndarray | torch.Tensor]
            The result of the refine template program. Can contain either
            np.ndarray (regular refine) or torch.Tensor (differentiable refine).
        prefer_refined_angles : bool
            Kept for backward compatibility and has no effect: position offsets are
            always added to the positions the particles were cropped at. Defaults to
            True.

        Returns
        -------
        pd.DataFrame
            The refined particle data. Not written to disk; use ``export_results`` to do
            both in one call.
        """
        del prefer_refined_angles  # no longer used, see docstring
        # pylint: disable=duplicate-code
        df_refined = self.particle_stack.get_dataframe_copy()

        # Convert torch.Tensor to numpy if needed
        result_dict: dict[str, np.ndarray] = {}
        for k, v in result.items():
            if isinstance(v, torch.Tensor):
                result_dict[k] = v.cpu().detach().numpy()
            else:
                result_dict[k] = v

        # x and y positions, offset from where the particles were cropped
        apply_position_offsets(
            df_refined,
            result_dict["refined_pos_y"],
            result_dict["refined_pos_x"],
            cropped_at=self.particle_stack.position_columns,
        )

        # Euler angles
        df_refined["refined_psi"] = result_dict["refined_euler_angles"][:, 2]
        df_refined["refined_theta"] = result_dict["refined_euler_angles"][:, 1]
        df_refined["refined_phi"] = result_dict["refined_euler_angles"][:, 0]

        # Defocus
        df_refined["refined_relative_defocus"] = (
            result_dict["refined_defocus_offset"]
            + self.particle_stack.get_relative_defocus().cpu().numpy()
        )

        # Pixel size
        df_refined["refined_pixel_size"] = (
            result_dict["refined_pixel_size_offset"]
            + self.particle_stack.get_pixel_size().cpu().numpy()
        )

        # Cross-correlation statistics
        # Check if correlation statistic files exist and use them if available
        # This allows for shifts during refinement

        # if (
        #    "correlation_average_path" in df_refined.columns
        #    and "correlation_variance_path" in df_refined.columns
        # ):
        # Check if files exist for at least the first entry
        #    if (
        #        df_refined["correlation_average_path"].iloc[0]
        #        and df_refined["correlation_variance_path"].iloc[0]
        #    ):
        # Load the correlation statistics from the files
        #        correlation_average = read_mrc_to_numpy(
        #            df_refined["correlation_average_path"].iloc[0]
        #        )
        #        correlation_variance = read_mrc_to_numpy(
        #            df_refined["correlation_variance_path"].iloc[0]
        #        )
        #        df_refined["correlation_mean"] = correlation_average[
        #            df_refined["refined_pos_y"], df_refined["refined_pos_x"]
        #           ]
        #        df_refined["correlation_variance"] = correlation_variance[
        #            df_refined["refined_pos_y"], df_refined["refined_pos_x"]
        #        ]
        refined_mip = result_dict["refined_cross_correlation"]
        refined_scaled_mip = result_dict["refined_z_score"]
        df_refined["refined_mip"] = refined_mip
        df_refined["refined_scaled_mip"] = refined_scaled_mip

        # Reorder the columns
        df_refined = df_refined.reindex(
            columns=result_column_order(REFINED_DF_COLUMN_ORDER, df_refined.columns)
        )

        return df_refined

    def export_results(
        self,
        output_dataframe_path: str,
        result: dict[str, np.ndarray | torch.Tensor],
        prefer_refined_angles: bool = True,
        output_format: Literal["csv", "hdf5"] | None = None,
        allow_file_overwrite: bool | None = None,
    ) -> ParticleStackCSV | ParticleStackHDF5:
        """Build the refined DataFrame and write it to disk.

        Parameters
        ----------
        output_dataframe_path : str
            Path to save the refined particle data.
        result : dict[str, np.ndarray | torch.Tensor]
            The result of the refine template program. Can contain either np.ndarray
            (regular refine) or torch.Tensor (differentiable refine).
        prefer_refined_angles : bool
            Kept for backward compatibility and has no effect: position offsets are
            always added to the positions the particles were cropped at. Defaults to
            True.
        output_format : Literal["csv", "hdf5"] | None
            Output back-end to write. Defaults to None, which infers it from the
            extension of ``output_dataframe_path`` (``.csv`` / ``.h5``, ``.hdf5``) and
            otherwise matches the back-end of ``self.particle_stack``.
        allow_file_overwrite : bool | None
            Deprecated and ignored; an existing file at ``output_dataframe_path`` is
            always overwritten (atomically), unless it is the input particle stack's
            file, which raises ``ValueError``.

        Returns
        -------
        ParticleStackCSV | ParticleStackHDF5
            The refined particle stack, already written to ``output_dataframe_path``.
            Reuse directly instead of re-reading from disk if feeding into another
            program.
        """
        if allow_file_overwrite is not None:
            _warn_allow_file_overwrite_deprecated()

        df_refined = self.refine_result_to_dataframe(
            result=result, prefer_refined_angles=prefer_refined_angles
        )
        return export_particle_stack(
            df=df_refined,
            output_path=output_dataframe_path,
            source_particle_stack=self.particle_stack,
            output_format=output_format,
        )
