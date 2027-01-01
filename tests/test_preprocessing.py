import numpy as np
import pytest

from app.preprocessing import preprocess_image


def test_preprocess_image_output_shape_and_range():
    image = np.random.randint(
        0, 256, (100, 100, 3), dtype=np.uint8
    )

    result = preprocess_image(image)

    assert result.shape == (1, 32, 32, 1)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_preprocess_image_rejects_none():
    with pytest.raises(ValueError, match="Image cannot be empty"):
        preprocess_image(None)