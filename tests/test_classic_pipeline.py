
import numpy as np
import pytest

from ISP import ClassicPipeline as cp


# RGGB CFA pattern
PATTERN = np.array([
    ["R", "G"],
    ["G", "B"],
])

# Known, constant linear RGB scene
RGB = np.array([0.20, 0.40, 0.70], dtype=np.float64)


def make_constant_rgb_mosaic(rgb, height=32, width=40):
    """Create an RGGB mosaic from a spatially constant RGB image."""
    mosaic = np.empty((height, width), dtype=np.float64)

    mosaic[0::2, 0::2] = rgb[0]  # R
    mosaic[0::2, 1::2] = rgb[1]  # G1
    mosaic[1::2, 0::2] = rgb[1]  # G2
    mosaic[1::2, 1::2] = rgb[2]  # B

    return mosaic


def test_split_planes_reconstructs_mosaic():
    mosaic = np.arange(32 * 40).reshape(32, 40)

    planes = cp.split_planes(mosaic)

    reconstructed = np.empty_like(mosaic)
    reconstructed[0::2, 0::2] = planes["R"]
    reconstructed[0::2, 1::2] = planes["G1"]
    reconstructed[1::2, 0::2] = planes["G2"]
    reconstructed[1::2, 1::2] = planes["B"]

    np.testing.assert_array_equal(reconstructed, mosaic)


def test_bilinear_demosaic_reproduces_constant_rgb():
    mosaic = make_constant_rgb_mosaic(RGB)

    result = cp.bilinear_demosaic(mosaic, PATTERN)

    expected = np.broadcast_to(RGB, result.shape)

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-12,
        rtol=0
    )


def test_mhc_demosaic_reproduces_constant_rgb():
    mosaic = make_constant_rgb_mosaic(RGB)

    result = cp.mhc_demosaic(mosaic, PATTERN)

    expected = np.broadcast_to(RGB, result.shape)

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-12,
        rtol=0
    )


def test_lens_shading_identity_gain():
    mosaic = make_constant_rgb_mosaic(
        np.array([100.0, 200.0, 300.0])
    )

    black = np.array([10.0, 20.0, 30.0, 40.0])
    gain = np.ones_like(mosaic)

    result = cp.apply_lens_shading(
        mosaic,
        gain,
        black,
        white=None
    )

    expected = mosaic.copy()
    expected[0::2, 0::2] -= black[0]
    expected[0::2, 1::2] -= black[1]
    expected[1::2, 0::2] -= black[2]
    expected[1::2, 1::2] -= black[3]

    np.testing.assert_allclose(result, expected)


def test_defect_correction_repairs_flagged_pixel():
    mosaic = np.full((20, 20), 100, dtype=np.uint16)

    # Introduce one defective red pixel
    mosaic[8, 8] = 1000

    mask = np.zeros_like(mosaic, dtype=bool)
    mask[8, 8] = True

    corrected = cp.correct_defective_pixels(mosaic, mask)

    assert corrected[8, 8] == 100

    # All unflagged pixels should remain unchanged
    np.testing.assert_array_equal(
        corrected[~mask],
        mosaic[~mask]
    )


def test_defect_correction_is_idempotent():
    mosaic = np.full((20, 20), 100, dtype=np.uint16)
    mosaic[8, 8] = 1000

    mask = np.zeros_like(mosaic, dtype=bool)
    mask[8, 8] = True

    first = cp.correct_defective_pixels(mosaic, mask)
    second = cp.correct_defective_pixels(first, mask)

    np.testing.assert_array_equal(second, first)


def test_white_balance_unit_gains_are_identity():
    mosaic = make_constant_rgb_mosaic(RGB).astype(np.float32)

    result = cp.apply_white_balance_mosaic(
        mosaic,
        gains=np.ones(3)
    )

    np.testing.assert_array_equal(result, mosaic)


def test_gamma_one_is_identity():
    image = np.linspace(0, 1, 100).reshape(10, 10)

    result = cp.apply_gamma_curve(image, gamma=1.0)

    np.testing.assert_allclose(result, image)


def test_gamma_rejects_nonpositive_value():
    image = np.ones((10, 10))

    with pytest.raises(ValueError):
        cp.apply_gamma_curve(image, gamma=0)
