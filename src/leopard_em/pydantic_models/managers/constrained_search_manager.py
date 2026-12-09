# pylint: disable=duplicate-code
"""Pydantic model for running the constrained search program."""

import os
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import roma
import torch
from pydantic import ConfigDict, Field

from leopard_em.analysis.zscore_metric import gaussian_noise_zscore_cutoff
from leopard_em.backend.core_refine_template import core_refine_template
from leopard_em.backend.utils import EULER_ANGLE_FMT
from leopard_em.pydantic_models.config import (
    ComputationalConfigRefine,
    ConstrainedOrientationConfig,
    DefocusSearchConfig,
    PreprocessingFilters,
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
    pixel_positions,
)
from leopard_em.pydantic_models.data_structures.particle_stack.export import (
    check_output_not_input,
)
from leopard_em.pydantic_models.formats import (
    CONSTRAINED_DF_COLUMN_ORDER,
    result_column_order,
    split_compression_suffix,
)
from leopard_em.pydantic_models.results.match_template_result import (
    check_file_path_and_permissions,
)
from leopard_em.utils.backend_setup import (
    _setup_correlation_stacks_from_micrographs,
    astigmatism_angle_tensor,
    resolve_particle_image_source,
    setup_images_filters_particle_stack,
)
from leopard_em.utils.ctf_utils import _setup_ctf_kwargs_from_particle_stack
from leopard_em.utils.data_io import load_mrc_volume, load_template_tensor


def _sibling_output_paths(output_dataframe_path: str) -> tuple[str, str]:
    """The "_parameters" and "_above_threshold" CSV paths next to the main output."""
    uncompressed_path, _ = split_compression_suffix(output_dataframe_path)
    output_base, _ = os.path.splitext(uncompressed_path)
    return f"{output_base}_parameters.csv", f"{output_base}_above_threshold.csv"


def center_vector_lab_offsets(
    euler_angles: torch.Tensor,
    center_vector: torch.Tensor | list[float],
) -> torch.Tensor:
    """Lab-frame displacement of a template-frame vector for each particle orientation.

    Leopard-EM's rotation matrix ``R`` (ZYZ Euler angles in degrees, as the backends
    build it) maps lab coordinates into the template frame. A template-frame vector
    ``c`` therefore lands in the lab at ``R^T c``: its projection is shifted by
    ``((R^T c)_x, (R^T c)_y) / pixel_size`` pixels and it sits ``(R^T c)_z`` above
    the reference along the beam.

    Parameters
    ----------
    euler_angles : torch.Tensor
        Shape ``(N, 3)`` ZYZ Euler angles ``(phi, theta, psi)`` in degrees.
    center_vector : torch.Tensor | list[float]
        Template-frame ``(x, y, z)`` vector in Angstroms.

    Returns
    -------
    torch.Tensor
        Shape ``(N, 3)`` float64 lab-frame ``(x, y, z)`` displacements in Angstroms.
    """
    angles = torch.as_tensor(euler_angles, dtype=torch.float64)
    vector = torch.as_tensor(center_vector, dtype=torch.float64, device=angles.device)
    rotation_matrices = roma.euler_to_rotmat(
        EULER_ANGLE_FMT, angles, degrees=True, device=angles.device
    ).to(torch.float64)
    # (R^T v)_i = sum_j R_ji v_j
    return torch.einsum("nji,j->ni", rotation_matrices, vector)


def _shift_crop_positions(
    particle_stack: ParticleStackCSV | ParticleStackHDF5, shifts_yx: torch.Tensor
) -> ParticleStackCSV | ParticleStackHDF5:
    """Copy of a particle stack whose crop positions are moved by whole pixels.

    The copy's ``refined_pos_y`` / ``refined_pos_x`` are the original crop positions
    (see ``position_columns``) plus ``shifts_yx``; the original stack is unchanged.
    Any stored image stack or local statistics are dropped from the copy, since they
    were extracted at the original positions.

    Parameters
    ----------
    particle_stack : ParticleStackCSV | ParticleStackHDF5
        The particle stack to copy.
    shifts_yx : torch.Tensor
        Shape ``(N, 2)`` integer ``(y, x)`` shifts in pixels.

    Returns
    -------
    ParticleStackCSV | ParticleStackHDF5
        The shifted copy, of the same back-end.
    """
    df = particle_stack.get_dataframe_copy()
    pos_y, pos_x = pixel_positions(df)
    shifts = shifts_yx.cpu().numpy().astype(np.int64)
    df["refined_pos_y"] = pos_y + shifts[:, 0]
    df["refined_pos_x"] = pos_x + shifts[:, 1]
    shifted: ParticleStackCSV | ParticleStackHDF5 = particle_stack.model_copy()
    shifted._set_dataframe(df)  # pylint: disable=protected-access
    return shifted


class ConstrainedSearchManager(BaseModel2DTM):
    """Model holding parameters necessary for running the constrained search program.

    NOTE: The constrained search program should only be run on data from a single
    reference micrograph. That is, if you have data from two or more micrographs, that
    data from each micrograph needs processed separately. This restriction may be lifted
    in the future.

    Attributes
    ----------
    template_volume_path : str
        Path to the template volume MRC file.
    center_vector : list[float]
        Vector, in Angstroms, from the reference particle's centre to the constrained
        particle's centre in the template (model) frame, i.e. at Euler angles
        (0, 0, 0). With ``R`` the reference particle's rotation matrix, the
        constrained particle sits ``(R^T v)_z`` higher along the beam, so its
        defocus is searched around the reference defocus minus ``(R^T v)_z``.
        The vector does not move the search window: the constrained template is
        searched within ``extracted_box_size - original_template_size + 1`` pixels
        of the reference particle's (refined) position, so the two templates must
        share a box centre (e.g. simulated from models in one aligned frame without
        re-centring), or ``shift_search_window`` must be set, or the window must
        cover the projected offset ``((R^T v)_x, (R^T v)_y) / pixel_size``.
    shift_search_window : bool
        If True, centre each particle's search window on the constrained particle's
        projected centre: the reference particle's (refined) position plus
        ``((R^T v)_y, (R^T v)_x) / pixel_size``, rounded to whole pixels (pixel size
        from ``refined_pixel_size`` when present). Use it when each template is
        centred on its own model (e.g. simulated with its atoms centred), so the two
        box centres differ by ``center_vector``. Output positions are then relative
        to the moved window. Particle images are re-extracted from the micrographs.
        Default is False: the window stays on the reference particle's position,
        for templates that share a box centre.
    particle_stack_reference : ParticleStackCSV | ParticleStackHDF5
        Particle stack object containing particle data reference particles. Use
        ``ParticleStackCSV`` for a CSV-backed particle table or
        ``ParticleStackHDF5`` for an HDF5-backed one. Both expose the same in-memory
        API.
    particle_stack_constrained : ParticleStackCSV | ParticleStackHDF5
        Particle stack object containing particle data constrained particles.
    defocus_refinement_config : DefocusSearchConfig
        Configuration for defocus refinement.
    orientation_refinement_config : RefineOrientationConfig
        Configuration for orientation refinement.
    preprocessing_filters : PreprocessingFilters
        Filters to apply to the particle images.
    computational_config : ComputationalConfigRefine
        What computational resources to allocate for the program.
    apply_global_filtering : bool
        If True, apply filtering to the full micrograph before particle extraction.
        If False, filters are calculated and applied to the cropped particle images.
        Must be False when the reference particle stack's stored image stack is used.
        Default is True.
    template_volume : ExcludedTensor
        The template volume tensor (excluded from serialization).
    false_positives : float
        The number of false positives to allow per particle.

    Methods
    -------
    TODO serialization/import methods
    __init__(self, skip_mrc_preloads: bool = False, **data: Any)
        Initialize the constrained search manager.
    make_backend_core_function_kwargs(self) -> dict[str, Any]
        Create the kwargs for the backend refine_template core function.
    run_constrained_search(self, orientation_batch_size: int = 64) -> None
        Run the constrained search program.
    refine_result_to_dataframe(self, result) -> pd.DataFrame
        Build the refined particle DataFrame from a backend result (no I/O).
    export_results(self, output_dataframe_path: str, result, ...) -> None
        Build the refined DataFrame and write it (plus CSV parameter/
        above-threshold siblings) to disk, matching the input
        particle_stack_reference's back-end by default (override with
        `output_format`).
    """

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)

    template_volume_path: str  # In df per-particle, but ensure only one reference
    center_vector: list[float] = Field(default=[0.0, 0.0, 0.0])
    shift_search_window: bool = False

    particle_stack_reference: AnyParticleStack
    particle_stack_constrained: AnyParticleStack
    defocus_refinement_config: DefocusSearchConfig
    orientation_refinement_config: ConstrainedOrientationConfig
    preprocessing_filters: PreprocessingFilters
    computational_config: ComputationalConfigRefine
    apply_global_filtering: bool = True

    # Excluded tensors
    template_volume: ExcludedTensor
    zdiffs: ExcludedTensor = torch.tensor([0.0])
    # (y, x) pixels each search window was moved from the reference crop position
    window_shifts: ExcludedTensor = torch.zeros((1, 2), dtype=torch.int64)

    def __init__(self, skip_mrc_preloads: bool = False, **data: Any):
        super().__init__(**data)

        # Load the data from the MRC files
        if not skip_mrc_preloads:
            self.template_volume = load_mrc_volume(self.template_volume_path)

    # pylint: disable=too-many-locals
    def make_backend_core_function_kwargs(
        self, prefer_refined_angles: bool = True
    ) -> dict[str, Any]:
        """Create the kwargs for the backend constrained_template core function."""
        part_stk = self.particle_stack_reference

        # Checks to make sure manager is properly configured
        assert part_stk["micrograph_path"].nunique() == 1, (
            "Constrained search can only be run on data from a single micrograph. "
            "Please ensure that the particle stack contains particles from only one "
            "micrograph."
        )

        device_list = self.computational_config.gpu_devices

        template = load_template_tensor(
            template_volume=self.template_volume,
            template_volume_path=self.template_volume_path,
        )

        euler_angles = part_stk.get_euler_angles(prefer_refined_angles)
        # Lab-frame (x, y, z) of the constrained particle's centre relative to the
        # reference particle's centre, in Angstroms -> shape [num_particles, 3]
        lab_offsets = center_vector_lab_offsets(euler_angles, self.center_vector)

        # Optionally centre each search window on the constrained particle's
        # projected centre instead of the reference particle's position
        self.window_shifts = torch.zeros((part_stk.num_particles, 2), dtype=torch.int64)
        if self.shift_search_window:
            pixel_size = part_stk.get_pixel_size().to(torch.float64)
            self.window_shifts = torch.round(
                lab_offsets[:, [1, 0]] / pixel_size[:, None]
            ).to(torch.int64)
            part_stk = _shift_crop_positions(part_stk, self.window_shifts)

        # The relative Euler angle offsets to search over
        euler_angle_offsets, _ = self.orientation_refinement_config.euler_angles_offsets

        # No pixel size refinement
        pixel_size_offsets = torch.tensor([0.0])

        # Extract and preprocess images and filters
        stored_images, apply_global_filtering = resolve_particle_image_source(
            particle_stack=part_stk,
            apply_global_filtering=self.apply_global_filtering,
        )
        (
            particle_images_dft,
            template_dft,
            projective_filters,
        ) = setup_images_filters_particle_stack(
            part_stk,
            self.preprocessing_filters,
            template,
            apply_global_filtering=apply_global_filtering,
            image_stack=stored_images,
            images_are_particles=stored_images is not None,
        )

        # Height of the constrained particle's centre above the reference particle's
        # centre along the beam, per particle -> tensor shape [num_particles]
        defocus_u, defocus_v = part_stk.get_absolute_defocus()
        new_z_diffs = lab_offsets[:, 2].to(
            dtype=defocus_u.dtype, device=defocus_u.device
        )

        # The best defocus values for each particle (+ astigmatism)
        defocus_u = defocus_u - new_z_diffs
        defocus_v = defocus_v - new_z_diffs
        # Store defocus values as instance attributes for later access
        self.zdiffs = new_z_diffs
        defocus_angle = astigmatism_angle_tensor(part_stk, template.device)

        # The relative defocus values to search over
        defocus_offsets = self.defocus_refinement_config.defocus_values

        ctf_kwargs = _setup_ctf_kwargs_from_particle_stack(
            part_stk, (template.shape[-2], template.shape[-1])
        )

        # Ger corr mean and variance
        # The position of the extracted areas needs to be from the larger particle, but
        # the mean and variance must come from the initial match template on the
        # smaller constrained particle, so point the reference stack (and its shifted
        # copy) at the constrained stack's (single) correlation statistic maps.
        for column, path in self._constrained_correlation_map_paths().items():
            self.particle_stack_reference.set_column(column, path)
            if part_stk is not self.particle_stack_reference:
                part_stk.set_column(column, path)
        # Get correlation statistics, cropped where the particle images were
        extracted_box_size = part_stk.geometry.valid_size
        corr_mean_stack, corr_std_stack = _setup_correlation_stacks_from_micrographs(
            particle_stack=part_stk,
            mean_stack=None,
            std_stack=None,
            particle_indices=None,
            extracted_box_size=extracted_box_size,
            device=template.device,
            # The constrained stack's maps, cropped at the search windows, can
            # never come from the reference stack's stored local stats.
            use_stored_local_stats=False,
        )

        return {
            "particle_stack_dft": particle_images_dft,
            "template_dft": template_dft,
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
            "projective_filters": projective_filters,
            "device": device_list,  # Pass all devices to core_refine_template
        }

    def _constrained_correlation_map_paths(self) -> dict[str, str]:
        """Return the constrained stack's correlation average/variance map paths.

        Raises
        ------
        ValueError
            If the constrained particle stack does not reference exactly one
            correlation average and one correlation variance map.
        """
        paths = {}
        for column in ("correlation_average_path", "correlation_variance_path"):
            unique_paths = self.particle_stack_constrained[column].dropna().unique()
            if len(unique_paths) != 1:
                raise ValueError(
                    f"Constrained search requires the constrained particle stack to "
                    f"reference exactly one '{column}' file, found {len(unique_paths)}."
                )
            paths[column] = str(unique_paths[0])
        return paths

    def run_constrained_search(
        self,
        output_dataframe_path: str,
        false_positives: float = 0.005,
        orientation_batch_size: int = 64,
        output_format: Literal["csv", "hdf5"] | None = None,
        allow_file_overwrite: bool | None = None,
    ) -> None:
        """Run the constrained search program and export the resultant DataFrame.

        Parameters
        ----------
        output_dataframe_path : str
            Path to save the constrained search results.
        false_positives : float
            The number of false positives to allow per particle.
        orientation_batch_size : int
            Number of orientations to process at once. Defaults to 64.
        output_format : Literal["csv", "hdf5"] | None
            Output back-end for the main refined table. Defaults to None, which infers
            it from the extension of ``output_dataframe_path`` (``.csv`` / ``.h5``,
            ``.hdf5``) and otherwise matches the back-end of
            ``self.particle_stack_reference``. The accompanying "_parameters" and
            "_above_threshold" sibling tables are always written as CSV regardless of
            this setting.
        allow_file_overwrite : bool | None
            Deprecated and ignored; existing output files are always overwritten
            (atomically), unless one is the input particle stack's file, which raises
            ``ValueError``.
        """
        if allow_file_overwrite is not None:
            _warn_allow_file_overwrite_deprecated()
        output_paths = (
            output_dataframe_path,
            *_sibling_output_paths(output_dataframe_path),
        )
        # Fail before the run if an output would replace the input stack or an output
        # directory is not writable
        check_output_not_input(
            output_paths, self.particle_stack_reference, self.particle_stack_constrained
        )
        for path in output_paths:
            check_file_path_and_permissions(path, allow_overwrite=True)

        backend_kwargs = self.make_backend_core_function_kwargs()

        result = self.get_refine_result(backend_kwargs, orientation_batch_size)

        self.export_results(
            output_dataframe_path=output_dataframe_path,
            result=result,
            false_positives=false_positives,
            output_format=output_format,
        )

    def get_refine_result(
        self, backend_kwargs: dict, orientation_batch_size: int = 64
    ) -> dict[str, np.ndarray]:
        """Get refine template result.

        Parameters
        ----------
        backend_kwargs : dict
            Keyword arguments for the backend processing
        orientation_batch_size : int
            Number of orientations to process at once. Defaults to 64.

        Returns
        -------
        dict[str, np.ndarray]
            The result of the refine template program.
        """
        # Adjust batch size if orientation search is disabled
        if not self.orientation_refinement_config.enabled:
            orientation_batch_size = 1
        elif (
            self.orientation_refinement_config.euler_angles_offsets[0].shape[0]
            < orientation_batch_size
        ):
            orientation_batch_size = (
                self.orientation_refinement_config.euler_angles_offsets[0].shape[0]
            )

        result: dict[str, np.ndarray] = {}
        result = core_refine_template(
            batch_size=orientation_batch_size, **backend_kwargs
        )
        result = {k: v.cpu().numpy() for k, v in result.items()}
        return result

    # pylint: disable=too-many-locals
    def refine_result_to_dataframe(
        self,
        result: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Convert constrained search result to a DataFrame.

        Parameters
        ----------
        result : dict[str, np.ndarray]
            The result of the constrained search program.

        Returns
        -------
        pd.DataFrame
            The refined particle data. Not written to disk; use ``export_results`` to do
            both in one call.
        """
        df_refined = self.particle_stack_reference.get_dataframe_copy()

        # x and y positions, offset from where the particles were cropped (the
        # reference positions, moved by window_shifts when shift_search_window is set)
        window_shifts = self.window_shifts.cpu().numpy()
        apply_position_offsets(
            df_refined,
            result["refined_pos_y"] + window_shifts[:, 0],
            result["refined_pos_x"] + window_shifts[:, 1],
            cropped_at=self.particle_stack_reference.position_columns,
        )

        # Euler angles
        angle_idx = result["angle_idx"]
        df_refined["refined_psi"] = result["refined_euler_angles"][:, 2]
        df_refined["refined_theta"] = result["refined_euler_angles"][:, 1]
        df_refined["refined_phi"] = result["refined_euler_angles"][:, 0]

        _, euler_angle_offsets = self.orientation_refinement_config.euler_angles_offsets
        euler_angle_offsets_np = euler_angle_offsets.cpu().numpy()
        # Store the matched original offsets in the dataframe
        df_refined["original_offset_phi"] = euler_angle_offsets_np[angle_idx, 0]
        df_refined["original_offset_theta"] = euler_angle_offsets_np[angle_idx, 1]
        df_refined["original_offset_psi"] = euler_angle_offsets_np[angle_idx, 2]

        # Defocus
        df_refined["refined_relative_defocus"] = (
            result["refined_defocus_offset"]
            + self.particle_stack_reference.get_relative_defocus().cpu().numpy()
            - self.zdiffs.cpu().numpy()
        )

        # Pixel size
        df_refined["refined_pixel_size"] = (
            result["refined_pixel_size_offset"]
            + self.particle_stack_reference.get_pixel_size().cpu().numpy()
        )

        # Cross-correlation statistics
        refined_mip = result["refined_cross_correlation"]
        refined_scaled_mip = result["refined_z_score"]
        df_refined["refined_mip"] = refined_mip
        df_refined["refined_scaled_mip"] = refined_scaled_mip

        # Reorder the columns
        df_refined = df_refined.reindex(
            columns=result_column_order(CONSTRAINED_DF_COLUMN_ORDER, df_refined.columns)
        )

        return df_refined

    # pylint: disable=too-many-locals
    def export_results(
        self,
        output_dataframe_path: str,
        result: dict[str, np.ndarray],
        false_positives: float = 0.005,
        output_format: Literal["csv", "hdf5"] | None = None,
        allow_file_overwrite: bool | None = None,
    ) -> ParticleStackCSV | ParticleStackHDF5:
        """Build the refined DataFrame and write it, plus two CSV siblings, to disk.

        Parameters
        ----------
        output_dataframe_path : str
            Path to save the refined particle data.
        result : dict[str, np.ndarray]
            The result of the constrained search program.
        false_positives : float
            The number of false positives to allow per particle.
        output_format : Literal["csv", "hdf5"] | None
            Output back-end for the main refined table. Defaults to None, which infers
            it from the extension of ``output_dataframe_path`` and otherwise matches
            the back-end of ``self.particle_stack_reference``.
        allow_file_overwrite : bool | None
            Deprecated and ignored; existing output files are always overwritten
            (atomically), unless one is the input particle stack's file, which raises
            ``ValueError``.

        Returns
        -------
        ParticleStackCSV | ParticleStackHDF5
            The refined particle stack (main table only), already written to
            ``output_dataframe_path``.
        """
        if allow_file_overwrite is not None:
            _warn_allow_file_overwrite_deprecated()

        parameters_path, above_threshold_path = _sibling_output_paths(
            output_dataframe_path
        )
        check_output_not_input(
            [output_dataframe_path, parameters_path, above_threshold_path],
            self.particle_stack_reference,
            self.particle_stack_constrained,
        )
        df_refined = self.refine_result_to_dataframe(result=result)

        # Save the main refined DataFrame, matching the input back-end by default
        result_stack = export_particle_stack(
            df=df_refined,
            output_path=output_dataframe_path,
            source_particle_stack=self.particle_stack_reference,
            output_format=output_format,
        )

        # Save a second dataframe
        # I also want the original user input offsets back somewhere
        # This one will have only those above threshold
        num_projections = (
            self.defocus_refinement_config.defocus_values.shape[0]
            * self.orientation_refinement_config.euler_angles_offsets[0].shape[0]
        )
        num_px = (
            self.particle_stack_reference.extracted_box_size[0]
            - self.particle_stack_reference.original_template_size[0]
            + 1
        ) * (
            self.particle_stack_reference.extracted_box_size[1]
            - self.particle_stack_reference.original_template_size[1]
            + 1
        )
        num_correlations = num_projections * num_px
        threshold = gaussian_noise_zscore_cutoff(
            num_correlations, float(false_positives)
        )

        # Save all parameters to CSV including false-positives
        params_df = pd.DataFrame(
            {
                "num_projections": [num_projections],
                "num_px": [num_px],
                "num_correlations": [num_correlations],
                "false_positives": [false_positives],
                "threshold": [threshold],
            }
        )
        params_df.to_csv(parameters_path)

        print(
            f"Threshold: {threshold} which gives {false_positives} "
            "false positives per particle"
        )
        df_refined_above_threshold = df_refined[
            df_refined["refined_scaled_mip"] > threshold
        ]
        # Also remove if refined_scaled_mip is inf or nan
        df_refined_above_threshold = df_refined_above_threshold[
            df_refined_above_threshold["refined_scaled_mip"] != np.inf
        ]
        df_refined_above_threshold = df_refined_above_threshold[
            df_refined_above_threshold["refined_scaled_mip"].notna()
        ]
        # Save the above threshold dataframe
        df_refined_above_threshold.to_csv(above_threshold_path)

        return result_stack
