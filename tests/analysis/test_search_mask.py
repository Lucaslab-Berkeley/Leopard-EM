"""Tests for restricting match template peaks with a search mask."""

import pytest
import torch

from leopard_em.analysis.utils import search_mask_to_result_frame
from leopard_em.analysis.zscore_metric import (
    extract_peaks_and_statistics_zscore,
    gaussian_noise_zscore_cutoff,
)


def _maps(h=64, w=64):
    scaled = torch.zeros(h, w)
    scaled[10, 10] = 12.0  # inside the mask
    scaled[50, 50] = 15.0  # outside the mask
    zeros = torch.zeros(h, w)
    return {
        "mip": scaled.clone(),
        "scaled_mip": scaled,
        "best_psi": zeros,
        "best_theta": zeros,
        "best_phi": zeros,
        "best_defocus": zeros,
        "correlation_average": zeros,
        "correlation_variance": zeros,
        "total_correlation_positions": 1000,
    }


def test_peaks_outside_the_mask_are_not_picked():
    maps = _maps()
    mask = torch.zeros(64, 64, dtype=torch.bool)
    mask[:32, :32] = True
    peaks = extract_peaks_and_statistics_zscore(**maps, search_mask=mask)
    assert peaks.pos_y.tolist() == [10] and peaks.pos_x.tolist() == [10]
    everything = extract_peaks_and_statistics_zscore(**maps)
    assert sorted(everything.pos_y.tolist()) == [10, 50]


def test_cutoff_counts_only_masked_positions():
    maps = _maps()
    mask = torch.zeros(64, 64, dtype=torch.bool)
    mask[:16, :16] = True
    full = gaussian_noise_zscore_cutoff(64 * 64 * 1000)
    masked = gaussian_noise_zscore_cutoff(16 * 16 * 1000)
    assert masked < full
    # a peak between the two cutoffs is called only with the mask
    maps["scaled_mip"] = torch.zeros(64, 64)
    maps["scaled_mip"][5, 5] = 0.5 * (masked + full)
    with pytest.warns(UserWarning, match="No peaks found"):
        assert len(extract_peaks_and_statistics_zscore(**maps).pos_y) == 0
    assert len(extract_peaks_and_statistics_zscore(**maps, search_mask=mask).pos_y) == 1


def test_mask_shape_and_emptiness_are_checked():
    maps = _maps()
    with pytest.raises(ValueError, match="does not match"):
        extract_peaks_and_statistics_zscore(**maps, search_mask=torch.ones(10, 10))
    with pytest.raises(ValueError, match="no position"):
        extract_peaks_and_statistics_zscore(
            **maps, search_mask=torch.zeros(64, 64, dtype=torch.bool)
        )


def test_micrograph_mask_maps_to_template_corner_frame():
    """A particle centre allowed at (y, x) is the result position (y, x) - size // 2."""
    template_size = 16
    micrograph = torch.zeros(100, 120)
    micrograph[40, 70] = 1
    result_shape = (100 - template_size + 1, 120 - template_size + 1)
    mask = search_mask_to_result_frame(micrograph, result_shape, template_size)
    assert mask.shape == result_shape and mask.dtype == torch.bool
    assert torch.nonzero(mask).tolist() == [[40 - 8, 70 - 8]]


def test_centres_outside_the_micrograph_are_not_allowed():
    mask = search_mask_to_result_frame(torch.ones(20, 20), (20, 20), 8)
    assert bool(mask[:16, :16].all()) and not bool(mask[16:].any())


def test_manager_maps_search_mask_path(tmp_path):
    """MatchTemplateManager reads search_mask_path and maps it to the result frame."""
    from types import SimpleNamespace

    import mrcfile
    import numpy as np

    from leopard_em.pydantic_models.managers import MatchTemplateManager

    micrograph = tmp_path / "micrograph.mrc"
    template = tmp_path / "template.mrc"
    with mrcfile.new(micrograph) as mrc:
        mrc.set_data(np.zeros((100, 120), dtype=np.float32))
    with mrcfile.new(template) as mrc:
        mrc.set_data(np.zeros((16, 16, 16), dtype=np.float32))
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[40, 70] = 1
    np.save(tmp_path / "mask.npy", mask)
    result = SimpleNamespace(mip=torch.zeros(85, 105))
    manager = MatchTemplateManager.model_construct(
        micrograph_path=str(micrograph),
        template_volume_path=str(template),
        search_mask_path=str(tmp_path / "mask.npy"),
        match_template_result=result,
    )
    mapped = manager.search_mask_in_result_frame()
    assert torch.nonzero(mapped).tolist() == [[32, 62]]
    np.save(tmp_path / "bad.npy", np.zeros((10, 10)))
    manager.search_mask_path = str(tmp_path / "bad.npy")
    with pytest.raises(ValueError, match="the micrograph"):
        manager.search_mask_in_result_frame()
