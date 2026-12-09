"""Geometry of the constrained search: ``center_vector`` and output positions.

Leopard-EM's rotation matrix ``R`` (ZYZ Euler angles in degrees) maps lab coordinates
into the template frame, so a template-frame vector ``v`` lands in the lab at
``R^T v``. The constrained particle's defocus is the reference defocus minus
``(R^T v)_z``. Expected values are computed here from explicit rotation matrices,
independently of roma.
"""

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch
from torch_fourier_slice import extract_central_slices_rfft_3d

from leopard_em.pydantic_models.config import (
    ComputationalConfigRefine,
    ConstrainedOrientationConfig,
    DefocusSearchConfig,
    PreprocessingFilters,
)
from leopard_em.pydantic_models.data_structures import ParticleStackCSV
from leopard_em.pydantic_models.formats import MATCH_TEMPLATE_DF_COLUMN_ORDER
from leopard_em.pydantic_models.managers import ConstrainedSearchManager
from leopard_em.pydantic_models.managers.constrained_search_manager import (
    center_vector_lab_offsets,
)
from leopard_em.pydantic_models.results.match_template_result import (
    MatchTemplateResultHDF5,
)
from leopard_em.utils.ctf_utils import (
    _setup_ctf_kwargs_from_particle_stack,
    calculate_ctf_filter_stack_full_args,
)
from leopard_em.utils.fourier_slice import (
    get_real_space_projections_from_volume,
    volume_to_rfft_fourier_slice,
)


def _rot_z(angle_deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(angle_deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _zyz(phi: float, theta: float, psi: float) -> np.ndarray:
    """Intrinsic ZYZ rotation matrix, angles in degrees."""
    return _rot_z(phi) @ _rot_y(theta) @ _rot_z(psi)


EULER_ANGLES = np.array(
    [
        [0.0, 90.0, 0.0],
        [40.0, 70.0, 110.0],
        [123.0, 17.0, 301.0],
        [250.0, 145.0, 30.0],
    ]
)


######################################
### Lab-frame offset of the vector ###
######################################


def test_lab_offsets_read_angles_in_degrees():
    """(0, 90, 0) turns the template x axis onto the beam axis."""
    offsets = center_vector_lab_offsets(
        torch.tensor([[0.0, 90.0, 0.0]]), [100.0, 0.0, 0.0]
    )
    torch.testing.assert_close(
        offsets, torch.tensor([[0.0, 0.0, 100.0]], dtype=torch.float64)
    )


def test_lab_offsets_are_transpose_rotation():
    """The offset is R^T v, not R v (they differ for a general orientation)."""
    vector = np.array([88.0, 52.0, 45.5])
    offsets = center_vector_lab_offsets(torch.tensor(EULER_ANGLES), vector.tolist())

    expected = np.stack([_zyz(*angles).T @ vector for angles in EULER_ANGLES])
    np.testing.assert_allclose(offsets.numpy(), expected, atol=1e-9)

    not_transposed = np.stack([_zyz(*angles) @ vector for angles in EULER_ANGLES])
    assert np.linalg.norm(not_transposed - expected, axis=1)[1:].min() > 10.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lab_offsets_accept_tensor_vector(dtype):
    angles = torch.tensor(EULER_ANGLES, dtype=dtype)
    vector = torch.tensor([1.0, -2.0, 3.0], dtype=dtype)
    offsets = center_vector_lab_offsets(angles, vector)
    assert offsets.shape == (len(EULER_ANGLES), 3)
    assert offsets.dtype == torch.float64
    # A rotation keeps the length
    torch.testing.assert_close(
        offsets.norm(dim=1),
        torch.full(
            (len(EULER_ANGLES),), float(vector.double().norm()), dtype=torch.float64
        ),
        rtol=1e-6,
        atol=1e-6,
    )


def test_projection_of_offset_point_lands_at_transpose_rotation():
    """A blob at template offset c projects to ((R^T c)_y, (R^T c)_x) pixels.

    This is the convention the lab offsets follow: the projection code and
    ``center_vector_lab_offsets`` agree on where a template-frame vector lands.
    """
    size = 48
    c_xyz = np.array([5.0, -3.0, 7.0])
    grid = torch.arange(size, dtype=torch.float32) - size // 2
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    volume = torch.exp(
        -((x - c_xyz[0]) ** 2 + (y - c_xyz[1]) ** 2 + (z - c_xyz[2]) ** 2) / 2.0
    )
    angles = torch.tensor(EULER_ANGLES, dtype=torch.float32)
    projections = -get_real_space_projections_from_volume(
        volume, angles[:, 0], angles[:, 1], angles[:, 2]
    )

    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    weights = projections.clamp(min=0)
    weights = torch.where(
        weights > 0.2 * weights.amax(dim=(-2, -1), keepdim=True), weights, 0.0
    )
    total = weights.sum(dim=(-2, -1))
    centroid_y = (weights * yy).sum(dim=(-2, -1)) / total
    centroid_x = (weights * xx).sum(dim=(-2, -1)) / total

    lab = center_vector_lab_offsets(angles, c_xyz.tolist())
    np.testing.assert_allclose(centroid_y.numpy(), lab[:, 1].numpy(), atol=0.1)
    np.testing.assert_allclose(centroid_x.numpy(), lab[:, 0].numpy(), atol=0.1)


#############################################
### Synthetic constrained search, on CPU  ###
#############################################

PIXEL_SIZE = 1.25
TEMPLATE_SIZE = 32
BOX_SIZE = 38  # 7 x 7 search window
MICROGRAPH_SIZE = 96
DEFOCUS = 10000.0  # reference particle, before its refined offset
REFERENCE_REFINED_DEFOCUS = 50.0
REFERENCE_EULER = (230.0, 80.0, 150.0)
REFERENCE_POS = (40, 40)  # (y, x) from match template
REFERENCE_REFINED_POS = (42, 39)  # (y, x) after a previous refinement
HEIGHT = 300.0  # constrained particle above the reference along the beam, A
DEFOCUS_GRID = (-300.0, 300.0, 100.0)

# The constrained particle's centre relative to the reference's, in the lab: (y, x)
# px of the box centres, plus where the particle sits within the moved window.
SCENARIOS = {
    # Templates sharing a box centre: the window stays on the reference particle,
    # which the constrained particle lies within.
    "shared_box_centre": {
        "lateral_px": (1.0, -2.0),
        "shift_search_window": False,
        "window_shift": (0, 0),
        "particle_px": (1, -2),
    },
    # Templates centred on their own models: the box centres are 9, -14 px apart
    # (rounded); the particle sits a further (1, -2) px away (e.g. flexibility).
    "centred_templates": {
        "lateral_px": (8.8, -14.3),
        "shift_search_window": True,
        "window_shift": (9, -14),
        "particle_px": (10, -16),
    },
}


def _lab_offset_xyz(scenario: dict) -> np.ndarray:
    """Lab-frame (x, y, z) of the constrained particle's centre, in Angstroms."""
    dy, dx = scenario["lateral_px"]
    return np.array([dx * PIXEL_SIZE, dy * PIXEL_SIZE, HEIGHT])


def _write_mrc(path, data):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        mrc.voxel_size = PIXEL_SIZE


def _template_volume() -> torch.Tensor:
    """A few sharp, asymmetric blobs around the box centre."""
    grid = torch.arange(TEMPLATE_SIZE, dtype=torch.float32) - TEMPLATE_SIZE // 2
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    volume = torch.zeros((TEMPLATE_SIZE,) * 3)
    for bx, by, bz, amp in (
        (0, 0, 0, 1.0),
        (4, -2, 1, 0.8),
        (-3, 5, -2, 0.6),
        (2, 3, 6, 0.7),
        (-5, -4, 3, 0.5),
    ):
        volume += amp * torch.exp(
            -((x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2) / (2 * 0.8**2)
        )
    return volume


def _particle_table(micrograph_path, template_path, result_path) -> pd.DataFrame:
    df = pd.DataFrame({col: [0.0] for col in MATCH_TEMPLATE_DF_COLUMN_ORDER})
    df["particle_index"] = [0]
    df["total_correlations"] = [1]
    df["pos_y"], df["pos_x"] = [REFERENCE_POS[0]], [REFERENCE_POS[1]]
    df["pos_y_img"] = df["pos_y"] + TEMPLATE_SIZE // 2
    df["pos_x_img"] = df["pos_x"] + TEMPLATE_SIZE // 2
    df["pos_y_img_angstrom"] = df["pos_y_img"] * PIXEL_SIZE
    df["pos_x_img_angstrom"] = df["pos_x_img"] * PIXEL_SIZE
    df["phi"], df["theta"], df["psi"] = ([a] for a in REFERENCE_EULER)
    df["defocus_u"] = [DEFOCUS]
    df["defocus_v"] = [DEFOCUS]
    df["astigmatism_angle"] = [0.0]
    df["pixel_size"] = [PIXEL_SIZE]
    df["refined_pixel_size"] = [PIXEL_SIZE]
    df["voltage"] = [300.0]
    df["spherical_aberration"] = [2.7]
    df["amplitude_contrast_ratio"] = [0.07]
    df["mag_matrix"] = [[1.0, 0.0, 0.0, 1.0]]
    df["even_zernikes"] = [None]
    df["odd_zernikes"] = [None]
    df["micrograph_path"] = [str(micrograph_path)]
    df["template_path"] = [str(template_path)]
    for column in (
        "mip_path",
        "scaled_mip_path",
        "psi_path",
        "theta_path",
        "phi_path",
        "defocus_path",
        "correlation_average_path",
        "correlation_variance_path",
    ):
        df[column] = [str(result_path)]
    return df


def _simulated_projection(volume, stack, defocus) -> torch.Tensor:
    """The template projected at the reference orientation with the given CTF.

    Same steps as the refine backend (central slice, contrast flip, CTF).
    """
    rotation = torch.tensor(_zyz(*REFERENCE_EULER), dtype=torch.float32)[None]
    fourier_slice = extract_central_slices_rfft_3d(
        volume_rfft=volume_to_rfft_fourier_slice(volume), rotation_matrices=rotation
    )
    fourier_slice = torch.fft.ifftshift(fourier_slice, dim=(-2,))
    fourier_slice[..., 0, 0] = 0
    ctf = calculate_ctf_filter_stack_full_args(
        defocus_u=torch.tensor([defocus]),
        defocus_v=torch.tensor([defocus]),
        astigmatism_angle=torch.tensor([0.0]),
        defocus_offsets=torch.tensor([0.0]),
        pixel_size_offsets=torch.tensor([0.0]),
        **_setup_ctf_kwargs_from_particle_stack(stack, (TEMPLATE_SIZE, TEMPLATE_SIZE)),
    )
    projection = torch.fft.irfftn(-fourier_slice * ctf.reshape(fourier_slice.shape))
    return torch.fft.ifftshift(projection, dim=(-2, -1))[0]


def _build_synthetic_search(tmp_path, scenario_name):
    """One reference particle and a constrained particle at a known lab offset.

    The constrained template is the volume above; its particle's centre sits
    ``_lab_offset_xyz(scenario)`` from the reference particle's centre in the lab, so
    the center vector is ``R`` times that in the template frame. The particle is drawn
    ``scenario["particle_px"]`` from the reference's refined position.
    """
    scenario = SCENARIOS[scenario_name]
    volume = _template_volume()
    template_path = tmp_path / "template.mrc"
    _write_mrc(template_path, volume.numpy())

    micrograph_path = tmp_path / "micrograph.mrc"
    _write_mrc(micrograph_path, np.zeros((MICROGRAPH_SIZE, MICROGRAPH_SIZE)))
    valid = MICROGRAPH_SIZE - TEMPLATE_SIZE + 1
    result_path = tmp_path / "result.h5"
    MatchTemplateResultHDF5(
        hdf5_path=str(result_path),
        allow_file_overwrite=True,
        total_projections=1,
        total_orientations=1,
        total_defocus=1,
        **{
            name: torch.full((valid, valid), fill)
            for name, fill in (
                ("mip", 1.0),
                ("scaled_mip", 1.0),
                ("orientation_psi", 0.0),
                ("orientation_theta", 0.0),
                ("orientation_phi", 0.0),
                ("relative_defocus", 0.0),
                ("correlation_average", 0.0),
                ("correlation_variance", 1.0),
            )
        },
    ).to_hdf5()

    df = _particle_table(micrograph_path, template_path, result_path)
    constrained_csv = tmp_path / "constrained.csv"
    df.to_csv(constrained_csv)

    # The reference particle was refined before: moved and given a defocus offset
    df["refined_pos_y"], df["refined_pos_x"] = ([p] for p in REFERENCE_REFINED_POS)
    for axis, index in (("y", 0), ("x", 1)):
        shift = REFERENCE_REFINED_POS[index] - REFERENCE_POS[index]
        df[f"refined_pos_{axis}_img"] = df[f"pos_{axis}_img"] + shift
        df[f"refined_pos_{axis}_img_angstrom"] = (
            df[f"pos_{axis}_img_angstrom"] + shift * PIXEL_SIZE
        )
    df["refined_phi"], df["refined_theta"], df["refined_psi"] = (
        [a] for a in REFERENCE_EULER
    )
    df["refined_relative_defocus"] = [REFERENCE_REFINED_DEFOCUS]
    reference_csv = tmp_path / "reference.csv"
    df.to_csv(reference_csv)

    stack_kwargs = {
        "extracted_box_size": (BOX_SIZE, BOX_SIZE),
        "original_template_size": (TEMPLATE_SIZE, TEMPLATE_SIZE),
    }
    reference = ParticleStackCSV(df_path=str(reference_csv), **stack_kwargs)

    # The constrained particle: HEIGHT higher than the reference, so its defocus is
    # that much lower
    true_defocus = DEFOCUS + REFERENCE_REFINED_DEFOCUS - HEIGHT
    true_y = REFERENCE_REFINED_POS[0] + scenario["particle_px"][0]
    true_x = REFERENCE_REFINED_POS[1] + scenario["particle_px"][1]
    micrograph = np.random.default_rng(0).normal(
        scale=1e-3, size=(MICROGRAPH_SIZE, MICROGRAPH_SIZE)
    )
    micrograph[true_y : true_y + TEMPLATE_SIZE, true_x : true_x + TEMPLATE_SIZE] += (
        _simulated_projection(volume, reference, true_defocus).numpy()
    )
    _write_mrc(micrograph_path, micrograph)

    manager = ConstrainedSearchManager(
        template_volume_path=str(template_path),
        center_vector=(_zyz(*REFERENCE_EULER) @ _lab_offset_xyz(scenario)).tolist(),
        shift_search_window=scenario["shift_search_window"],
        particle_stack_reference=reference,
        particle_stack_constrained=ParticleStackCSV(
            df_path=str(constrained_csv), **stack_kwargs
        ),
        defocus_refinement_config=DefocusSearchConfig(
            enabled=True,
            defocus_min=DEFOCUS_GRID[0],
            defocus_max=DEFOCUS_GRID[1],
            defocus_step=DEFOCUS_GRID[2],
        ),
        orientation_refinement_config=ConstrainedOrientationConfig(enabled=False),
        preprocessing_filters=PreprocessingFilters(whitening_filter={"enabled": False}),
        computational_config=ComputationalConfigRefine(gpu_ids="cpu"),
        apply_global_filtering=False,
    )
    return manager, scenario, true_defocus, (true_y, true_x)


@pytest.fixture(params=list(SCENARIOS))
def synthetic_constrained_search(request, tmp_path):
    """See ``_build_synthetic_search``; one per scenario."""
    return _build_synthetic_search(tmp_path, request.param)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_synthetic_search_test_discriminates_old_formula(scenario):
    """Each wrong formula puts the true defocus off the searched grid.

    So the synthetic search below fails if either fix is undone: R v instead of
    R^T v, or the degrees read as radians (the previous code had both).
    """
    vector = _zyz(*REFERENCE_EULER) @ _lab_offset_xyz(SCENARIOS[scenario])
    degrees_as_radians = _zyz(*np.degrees(REFERENCE_EULER))
    for wrong_matrix in (
        degrees_as_radians,  # previous code
        _zyz(*REFERENCE_EULER),
        degrees_as_radians.T,
    ):
        wrong_z = (wrong_matrix @ vector)[2]
        assert abs(wrong_z - HEIGHT) > DEFOCUS_GRID[1] + DEFOCUS_GRID[2]


def test_synthetic_constrained_search_finds_defocus_and_position(
    synthetic_constrained_search,
):
    """The search finds the constrained particle at its true defocus and position."""
    manager, scenario, true_defocus, (true_y, true_x) = synthetic_constrained_search
    reference_before = manager.particle_stack_reference.get_dataframe_copy()

    backend_kwargs = manager.make_backend_core_function_kwargs()
    expected_searched = DEFOCUS + REFERENCE_REFINED_DEFOCUS - HEIGHT
    np.testing.assert_allclose(backend_kwargs["defocus_u"], [expected_searched])
    np.testing.assert_allclose(backend_kwargs["defocus_v"], [expected_searched])
    # The window moves only when asked, by the rounded projected center vector
    np.testing.assert_array_equal(
        manager.window_shifts.numpy(), [scenario["window_shift"]]
    )
    # ... without changing the reference stack's positions
    reference_after = manager.particle_stack_reference.get_dataframe_copy()
    for column in ("pos_y", "pos_x", "refined_pos_y", "refined_pos_x"):
        pd.testing.assert_series_equal(
            reference_after[column], reference_before[column]
        )

    result = manager.get_refine_result(backend_kwargs)
    np.testing.assert_allclose(result["refined_defocus_offset"], [0.0])

    df = manager.refine_result_to_dataframe(result)
    np.testing.assert_allclose(
        df["refined_relative_defocus"] + df["defocus_u"], [true_defocus]
    )
    # Output position = crop position (the reference's refined position, moved by
    # the window shift) + offset
    np.testing.assert_array_equal(df["refined_pos_y"], [true_y])
    np.testing.assert_array_equal(df["refined_pos_x"], [true_x])
    shift_y, shift_x = true_y - REFERENCE_POS[0], true_x - REFERENCE_POS[1]
    np.testing.assert_allclose(df["refined_pos_y_img"], df["pos_y_img"] + shift_y)
    np.testing.assert_allclose(df["refined_pos_x_img"], df["pos_x_img"] + shift_x)
    np.testing.assert_allclose(
        df["refined_pos_x_img_angstrom"],
        df["pos_x_img_angstrom"] + shift_x * PIXEL_SIZE,
    )


def test_unshifted_window_misses_a_far_constrained_particle(tmp_path):
    """Without shift_search_window, a particle outside the window is not found.

    Same setup as the centred-templates case, but the window stays on the reference.
    """
    manager, _, _, (true_y, true_x) = _build_synthetic_search(
        tmp_path, "centred_templates"
    )
    manager.shift_search_window = False
    result = manager.get_refine_result(manager.make_backend_core_function_kwargs())
    df = manager.refine_result_to_dataframe(result)
    assert (int(df["refined_pos_y"].iloc[0]), int(df["refined_pos_x"].iloc[0])) != (
        true_y,
        true_x,
    )
