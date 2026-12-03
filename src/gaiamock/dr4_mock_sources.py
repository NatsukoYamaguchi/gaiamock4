"""Integrated DR4 mock source generation: epochs + noise + signal.

Combines epoch sampling (dr4_epochs.py) with noise calibration (dr4_noise.py) to
generate realistic mock binary observations matching the DR4 production pipeline.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dr4_epochs import DR4Retention, sample_dr4_epochs
from .dr4_noise import DR4NoiseModel
from .gaiamock import get_astrometric_residuals_12par, read_in_C_functions


@dataclass
class DR4MockSource:
    """Complete mock binary observation with signal and noise.

    Attributes:
        t_ast_yr: Astrometric times (years, relative to reference)
        psi: Scan angles (radians)
        plx_factor: Parallax factors
        y_obs: Observed residuals (signal + noise), mas
        formal_error_mas: Formal epoch errors (before scaling), mas
        scaled_error_mas: Formal errors multiplied by k scale factor, mas
        metadata: Provenance, configuration, fit parameters
    """
    t_ast_yr: np.ndarray
    psi: np.ndarray
    plx_factor: np.ndarray
    y_obs: np.ndarray
    formal_error_mas: np.ndarray
    scaled_error_mas: np.ndarray
    metadata: dict

    @property
    def n_epochs(self):
        return len(self.t_ast_yr)

    def to_fitter_arrays(self):
        """Return tuple (t, psi, pf, y, formal_errors) for orbit fitting.

        The production wrapper applies k via metadata['epoch_error_scale'].
        """
        # Direct fit_full_astrometric_cascade callers must use scaled_error_mas.
        return tuple(np.ascontiguousarray(x) for x in
                (self.t_ast_yr, self.psi, self.plx_factor,
                 self.y_obs, self.formal_error_mas))


def thiele_innes(a0, inc, Omega, omega):
    """Convert orbital elements to Thiele-Innes constants (gaiamock convention).

    Args:
        a0: Semi-major axis (mas)
        inc: Inclination (radians)
        Omega: Longitude of ascending node (radians)
        omega: Argument of periapsis (radians)

    Returns:
        (A, B, F, G): Thiele-Innes constants
    """
    A = a0 * (np.cos(omega)*np.cos(Omega) - np.sin(omega)*np.sin(Omega)*np.cos(inc))
    B = a0 * (np.cos(omega)*np.sin(Omega) + np.sin(omega)*np.cos(Omega)*np.cos(inc))
    F = -a0 * (np.sin(omega)*np.cos(Omega) + np.cos(omega)*np.sin(Omega)*np.cos(inc))
    G = -a0 * (np.sin(omega)*np.sin(Omega) - np.cos(omega)*np.cos(Omega)*np.cos(inc))
    return A, B, F, G


class DR4MockSourceGenerator:
    """Generate mock binary observations with DR4 characteristics.

    Integrates epoch sampling, formal errors, scale factors, signal generation,
    and noise, matching the reference pipeline's behavior.
    """
    def __init__(self, retention_table, reference_bundle=None, epoch_astrometry_grid=None):
        """Initialize generator with calibration data.

        Args:
            retention_table: Path to acceptance_coverage_vs_G.csv
            reference_bundle: Path to reference DR4 bundle (for noise calibration)
        """
        self.retention = DR4Retention(retention_table)
        self.noise_model = DR4NoiseModel(reference_bundle, epoch_astrometry_grid)
        self.c_funcs = read_in_C_functions()

    def generate(self, ra, dec, G, bp_rp, parallax, pmra, pmdec,
                 period_days, ecc, a0_mas, inc, Omega, omega, phi_peri,
                 density_class, rng):
        """Generate a mock binary observation.

        Args:
            ra, dec: Position (degrees)
            G: G magnitude
            bp_rp: BP-RP color (for scale factor lookup)
            parallax: Parallax (mas)
            pmra, pmdec: Proper motion (mas/yr)
            period_days: Orbital period (days)
            ecc: Eccentricity [0, 1)
            a0_mas: Semi-major axis (mas)
            inc, Omega, omega, phi_peri: Orbital angles (radians)
            density_class: Local source density class
            rng: numpy.random.Generator

        Returns:
            DR4MockSource with complete mock observation

        Raises:
            ValueError: If inputs are invalid or outside supported ranges
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError('rng must be a numpy.random.Generator')

        values = [parallax, pmra, pmdec, period_days, ecc, a0_mas, inc, Omega, omega, phi_peri]
        if not np.all(np.isfinite(values)) or period_days <= 0 or not 0 <= ecc < 1 or a0_mas < 0:
            raise ValueError("Invalid orbital or astrometric parameters")

        # Step 1: Sample DR4 epochs at this position
        try:
            epochs = sample_dr4_epochs(ra, dec, G, density_class=density_class,
                                      retention=self.retention, rng=rng)
        except ValueError as e:
            raise ValueError(f"Epoch sampling failed: {e}")

        t = epochs.t_ast_yr
        psi = epochs.psi
        pf = epochs.plx_factor
        n = len(t)

        # Step 2: Get formal errors and scale factor
        try:
            formal, k, k_fallback = self.noise_model.parameters(G, bp_rp)
        except ValueError as e:
            raise ValueError(f"Noise model failed: {e}")

        # Step 3: Generate orbital signal using 12-parameter model
        # Construct theta vector: [ra_offset, dec_offset, parallax, pmra, pmdec,
        #                          P, ecc, phi_peri, A, B, F, G]
        A, B, F, G_ti = thiele_innes(a0_mas, inc, Omega, omega)
        theta = np.array([0., 0., parallax, pmra, pmdec, period_days, ecc, phi_peri,
                         A, B, F, G_ti])

        # Compute orbital residuals (model - 0) / 1
        signal = (get_astrometric_residuals_12par(t, psi, pf, np.zeros(n), np.ones(n),
                                                  theta, self.c_funcs) if n else np.zeros(0))

        # Step 4: Add noise with sigma = k * formal_error
        noise_obj = self.noise_model.draw(G, bp_rp, n, rng)
        y_obs = signal + noise_obj.noise_mas

        # Assemble metadata
        metadata = {
            'model': 'dr4-mock-source-integrated-v1',
            'epoch_error_scale': k,
            'position': {'ra': float(ra), 'dec': float(dec)},
            'magnitude': {'G': float(G), 'bp_rp': float(bp_rp)},
            'astrometry': {'parallax': float(parallax), 'pmra': float(pmra),
                          'pmdec': float(pmdec)},
            'orbit': {'period_days': float(period_days), 'ecc': float(ecc),
                     'a0_mas': float(a0_mas), 'inc': float(inc), 'Omega': float(Omega),
                     'omega': float(omega), 'phi_peri': float(phi_peri)},
            'noise': {
                'k_scale': k,
                'k_fallback': k_fallback,
                'formal_error_mas': float(formal),
                'ccd_mask': 0x50,
                'noise_model_provenance': self.noise_model.provenance.copy(),
            },
            'epochs': {
                'n_accepted': epochs.metadata['n_accepted'],
                'n_predicted': epochs.metadata['n_predicted'],
                'vis_accepted': epochs.metadata['vis_accepted'],
                'vis_predicted': epochs.metadata['vis_predicted'],
                'density_class': density_class,
                'retention_probability': epochs.metadata['retention_probability'],
                'retention_table_sha256': epochs.metadata['calibration_sha256'],
            },
            'coverage': {
                'covered': epochs.metadata['covered'],
                'n_epochs_min': 13,
                'n_visibility_periods_min': 12,
            },
        }

        return DR4MockSource(
            t_ast_yr=t,
            psi=psi,
            plx_factor=pf,
            y_obs=np.ascontiguousarray(y_obs),
            formal_error_mas=np.ascontiguousarray(noise_obj.formal_error_mas),
            scaled_error_mas=np.ascontiguousarray(noise_obj.scaled_error_mas),
            metadata=metadata,
        )
