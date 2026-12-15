import inspect
import pytest

from luna_xai.methods.dsa_method import DSAMethod
from luna_xai.utils.normalization import arctan_normalize


@pytest.mark.unit
def test_default_hyperparameters():
    """Validate experimentally optimized LUNA defaults."""

    method = DSAMethod()

    assert method.n_neighbors == 5
    assert method.n_samples == 750

    signature = inspect.signature(arctan_normalize)

    assert signature.parameters["scale_factor"].default == 1000.0