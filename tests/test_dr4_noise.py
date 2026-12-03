from pathlib import Path
import numpy as np
import pytest
from gaiamock.dr4_noise import DR4NoiseModel

BUNDLE=Path(__file__).resolve().parents[2]/'dr4_orbit_selection_function_20261202'
pytestmark=pytest.mark.skipif(not BUNDLE.exists(), reason='Local DR4 reference bundle required')


def test_noise_contract():
    model=DR4NoiseModel(BUNDLE)
    a=model.draw(15.55,1.,100,np.random.default_rng(1))
    b=model.draw(15.55,1.,100,np.random.default_rng(1))
    np.testing.assert_array_equal(a.noise_mas,b.noise_mas)
    np.testing.assert_allclose(a.scaled_error_mas,a.formal_error_mas*a.metadata['k'])
    assert model.parameters(15.55,np.nan)[1:] == (1.,True)
    assert len(model.draw(15.55,1.,0,np.random.default_rng(1)).noise_mas)==0
    with pytest.raises(ValueError): model.parameters(30.,1.)
    with pytest.raises(ValueError): model.draw(15.55,1.,-1,np.random.default_rng(1))
    with pytest.raises(TypeError): model.draw(15.55,1.,10,None)


def test_add_to_signal():
    model=DR4NoiseModel(BUNDLE)
    signal=np.array([0.1, -0.2, 0.3, 0.05, -0.1])
    rng=np.random.default_rng(42)
    y, formal, k=model.add_to_signal(signal, 15.55, 1., rng)
    assert len(y) == len(signal)
    assert len(formal) == len(signal)
    assert k > 0
    assert np.isfinite(y).all()
    assert np.isfinite(formal).all()
    # Noise should not be identical to signal
    assert not np.allclose(y, signal)


def test_rejects_multidimensional_signal():
    model = DR4NoiseModel(BUNDLE)
    with pytest.raises(ValueError, match='one-dimensional'):
        model.add_to_signal(np.zeros((4, 1)), 15.55, 1., np.random.default_rng(1))
