"""Tests for integrated DR4 mock source generation."""
from pathlib import Path
import numpy as np
import pytest

from gaiamock.dr4_mock_sources import (
    DR4MockSourceGenerator, thiele_innes, DR4MockSource
)

BUNDLE = Path(__file__).resolve().parents[2] / 'dr4_orbit_selection_function_20261202'
RETENTION = BUNDLE / 'tables' / 'acceptance_coverage_vs_G.csv'

pytestmark = pytest.mark.skipif(not (BUNDLE.exists() and RETENTION.exists()),
                                reason='Local DR4 reference bundle required')


class TestThieleInnes:
    def test_known_orientations(self):
        a0 = 0.5
        A, B, F, G = thiele_innes(a0, np.pi/4, 0., 0.)
        np.testing.assert_allclose([A, B, F, G], [a0, 0., 0., a0*np.cos(np.pi/4)], atol=1e-12)
        A, B, F, G = thiele_innes(a0, 0., 0., 0.)
        np.testing.assert_allclose([A, B, F, G], [a0, 0., 0., a0], atol=1e-12)

    def test_scaling(self):
        """Thiele-Innes constants scale linearly with a0."""
        inc, Omega, omega = np.pi/3, 0.5, 1.2
        A1, B1, F1, G1 = thiele_innes(1.0, inc, Omega, omega)
        A2, B2, F2, G2 = thiele_innes(2.0, inc, Omega, omega)
        np.testing.assert_allclose([A2, B2, F2, G2], [2*A1, 2*B1, 2*F1, 2*G1])


class TestMockSourceGenerator:
    @pytest.fixture
    def generator(self):
        return DR4MockSourceGenerator(RETENTION, BUNDLE)

    def test_init(self, generator):
        """Generator initializes with valid retention and noise models."""
        assert generator.retention is not None
        assert generator.noise_model is not None
        assert generator.c_funcs is not None

    def test_generate_strong_signal(self, generator):
        """Generate mock source with strong 220-day signal."""
        rng = np.random.default_rng(42)
        source = generator.generate(
            ra=150., dec=30., G=15.5, bp_rp=1.0,
            parallax=10., pmra=0., pmdec=0.,
            period_days=220., ecc=0.3, a0_mas=0.5,
            inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
            density_class='3e3-1e4', rng=rng
        )
        assert isinstance(source, DR4MockSource)
        assert source.n_epochs == len(source.t_ast_yr)
        assert len(source.psi) == source.n_epochs
        assert len(source.plx_factor) == source.n_epochs
        assert len(source.y_obs) == source.n_epochs
        assert len(source.formal_error_mas) == source.n_epochs
        assert np.all(np.isfinite(source.y_obs))

    def test_magnitude_outside_support(self, generator):
        """Generator raises error for unsupported magnitudes."""
        rng = np.random.default_rng(1)
        with pytest.raises(ValueError):
            generator.generate(
                ra=150., dec=30., G=30., bp_rp=1.0,  # Out of support
                parallax=10., pmra=0., pmdec=0.,
                period_days=220., ecc=0.3, a0_mas=0.5,
                inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
                density_class='3e3-1e4', rng=rng
            )

    def test_rng_type_check(self, generator):
        """Generator requires numpy Generator."""
        with pytest.raises(TypeError):
            generator.generate(
                ra=150., dec=30., G=15.5, bp_rp=1.0,
                parallax=10., pmra=0., pmdec=0.,
                period_days=220., ecc=0.3, a0_mas=0.5,
                inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
                density_class='3e3-1e4', rng=None
            )

    def test_metadata_completeness(self, generator):
        """Mock source contains complete metadata."""
        rng = np.random.default_rng(42)
        source = generator.generate(
            ra=150., dec=30., G=15.5, bp_rp=1.0,
            parallax=10., pmra=0., pmdec=0.,
            period_days=220., ecc=0.3, a0_mas=0.5,
            inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
            density_class='3e3-1e4', rng=rng
        )
        meta = source.metadata
        assert 'model' in meta
        assert 'position' in meta
        assert 'magnitude' in meta
        assert 'orbit' in meta
        assert 'noise' in meta
        assert 'epochs' in meta
        assert 'coverage' in meta
        assert meta['noise']['k_scale'] > 0
        assert meta["coverage"]["covered"] == (meta["epochs"]["n_accepted"] >= 13 and meta["epochs"]["vis_accepted"] >= 12)

    def test_to_fitter_arrays(self, generator):
        """Mock source can be converted to fitter input format."""
        rng = np.random.default_rng(42)
        source = generator.generate(
            ra=150., dec=30., G=15.5, bp_rp=1.0,
            parallax=10., pmra=0., pmdec=0.,
            period_days=220., ecc=0.3, a0_mas=0.5,
            inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
            density_class='3e3-1e4', rng=rng
        )
        arrays = tuple(source.to_fitter_arrays())
        assert isinstance(source.to_fitter_arrays(), tuple)
        assert source.metadata['epoch_error_scale'] == source.metadata['noise']['k_scale']
        np.testing.assert_allclose(source.scaled_error_mas, arrays[-1]*source.metadata['epoch_error_scale'])
        assert len(arrays) == 5
        assert all(isinstance(a, np.ndarray) for a in arrays)
        assert all(a.flags['C_CONTIGUOUS'] for a in arrays)

    def test_reproducibility(self, generator):
        """Same seed produces identical results."""
        rng1 = np.random.default_rng(42)
        source1 = generator.generate(
            ra=150., dec=30., G=15.5, bp_rp=1.0,
            parallax=10., pmra=0., pmdec=0.,
            period_days=220., ecc=0.3, a0_mas=0.5,
            inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
            density_class='3e3-1e4', rng=rng1
        )
        rng2 = np.random.default_rng(42)
        source2 = generator.generate(
            ra=150., dec=30., G=15.5, bp_rp=1.0,
            parallax=10., pmra=0., pmdec=0.,
            period_days=220., ecc=0.3, a0_mas=0.5,
            inc=np.pi/4, Omega=0.5, omega=1.3, phi_peri=1.1,
            density_class='3e3-1e4', rng=rng2
        )
        np.testing.assert_array_equal(source1.y_obs, source2.y_obs)
        np.testing.assert_array_equal(source1.formal_error_mas, source2.formal_error_mas)
