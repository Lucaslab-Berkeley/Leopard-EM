"""Tests for the cross-correlation helpers on odd-sized (square) particle images."""

import pytest
import torch
import torch.nn.functional as F

from leopard_em.backend.cross_correlation import (
    do_batched_orientation_cross_correlate,
    do_batched_orientation_cross_correlate_cpu,
    square_image_shape_from_rfft,
)
from leopard_em.utils.fourier_slice import volume_to_rfft_fourier_slice

TEMPLATE_SIZE = 16


@pytest.mark.parametrize("size", [20, 21])
def test_square_image_shape_from_rfft(size):
    image_dft = torch.fft.rfftn(torch.zeros(3, size, size), dim=(-2, -1))
    assert square_image_shape_from_rfft(image_dft) == (size, size)


def test_square_image_shape_from_rfft_rejects_non_square():
    image_dft = torch.fft.rfftn(torch.zeros(20, 24), dim=(-2, -1))
    with pytest.raises(ValueError, match="must be square"):
        square_image_shape_from_rfft(image_dft)


@pytest.mark.parametrize(
    "correlate",
    [
        do_batched_orientation_cross_correlate,
        do_batched_orientation_cross_correlate_cpu,
    ],
)
def test_odd_image_correlation_matches_zero_padded_even_image(correlate):
    """An odd box correlates like the same box zero-padded to even size.

    Over the valid region the template never reaches the padding, so the two must
    agree; inverting the odd RFFT to an even width breaks this.
    """
    torch.manual_seed(0)
    size = 21
    template_dft = volume_to_rfft_fourier_slice(
        torch.randn(TEMPLATE_SIZE, TEMPLATE_SIZE, TEMPLATE_SIZE)
    )
    image = torch.randn(size, size)
    padded = F.pad(image, (0, 1, 0, 1))  # zeros below and to the right
    common = {
        "template_dft": template_dft,
        "rotation_matrices": torch.eye(3)[None],
        "projective_filters": torch.ones(1, 1, TEMPLATE_SIZE, TEMPLATE_SIZE // 2 + 1),
        "apply_normalization": False,
    }

    odd = correlate(
        image_dft=torch.fft.rfftn(image), image_shape_real=(size, size), **common
    )
    even = correlate(image_dft=torch.fft.rfftn(padded), **common)

    assert odd.shape[-2:] == (size, size)
    valid = size - TEMPLATE_SIZE + 1
    expected = even[..., :valid, :valid]
    torch.testing.assert_close(
        odd[..., :valid, :valid],
        expected,
        rtol=1e-4,
        atol=1e-4 * float(expected.abs().max()),
    )
