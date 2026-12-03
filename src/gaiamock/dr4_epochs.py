"""DR4 accepted epochs from raw GOST transits, without signal or noise.

Independent Bernoulli thinning is an approximation to the empirical v2 CCD
filters. Supply the local calibration table explicitly; it is not bundled.
Density means gaia_source rows per square degree, not binary density.
"""
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .gaiamock import get_gost_one_position, rescale_times_astrometry

JD_COLUMN = 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'
ANGLE_COLUMN = 'scanAngle[rad]'
PARALLAX_COLUMN = 'parallaxFactorAlongScan'
DENSITY_CLASSES = ('<3e3', '3e3-1e4', '1e4-3e4', '3e4-1e5', '1e5-3e5', '>3e5', 'all')


def visibility_periods(jd):
    """Number of groups separated by gaps strictly greater than four days."""
    jd = np.sort(np.asarray(jd, dtype=float))
    if jd.ndim != 1 or not np.all(np.isfinite(jd)):
        raise ValueError('Times must be a finite one-dimensional array')
    return int(1 + np.count_nonzero(np.diff(jd) > 4.)) if jd.size else 0


class DR4Retention:
    """Load the measured mean accepted/predicted fraction, not archive retention.

    Interpolate at G-bin centers after requiring at least min_sources sources
    per bin (50 matches the supplied example). Out-of-support magnitudes raise
    rather than silently extrapolating. The aggregate 'all' class is explicit;
    it is not a sky-averaged default. Interpolation can bridge missing bins.
    """
    def __init__(self, table_path, min_sources=50):
        if not isinstance(min_sources, int) or min_sources < 1:
            raise ValueError('min_sources must be a positive integer')
        self.path = Path(table_path).resolve()
        raw = self.path.read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        self.min_sources = min_sources
        self.grids = {}
        rows = list(csv.DictReader(raw.decode().splitlines()))
        for label in DENSITY_CLASSES:
            pairs = sorted((float(r['G_lo']) + .05, float(r['ratio_accepted_over_gost_mean']))
                           for r in rows if r['density_class'] == label and float(r['n_sources']) >= min_sources)
            if not pairs:
                continue
            grid = np.asarray(pairs)
            if (not np.isfinite(grid).all() or np.any(np.diff(grid[:, 0]) <= 0)
                    or np.any((grid[:, 1] < 0) | (grid[:, 1] > 1))):
                raise ValueError(f'Invalid retention calibration for {label}')
            self.grids[label] = grid

    def probability(self, G, density_class):
        if density_class not in self.grids:
            raise ValueError(f'No supported density class {density_class!r}')
        grid = self.grids[density_class]
        if not np.isfinite(G) or G < grid[0, 0] or G > grid[-1, 0]:
            raise ValueError(f'G must be within [{grid[0,0]}, {grid[-1,0]}] for {density_class}')
        return float(np.interp(G, grid[:, 0], grid[:, 1]))


@dataclass
class DR4Epochs:
    jd: np.ndarray
    t_ast_yr: np.ndarray
    psi: np.ndarray
    plx_factor: np.ndarray
    predicted_indices: np.ndarray
    metadata: dict


def retain_dr4_transits(predicted, G, density_class, retention, rng):
    """Thin an unthinned GOST table exactly once; return chronologically sorted epochs.

    This explicitly enforces the DR4 window, even if the supplied table spans
    other releases. It does not apply the legacy 90% retention or draw noise.
    rng must be a numpy Generator, owned and seeded by the caller.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a numpy.random.Generator')
    arrays = [np.asarray(predicted[c], dtype=float) for c in (JD_COLUMN, ANGLE_COLUMN, PARALLAX_COLUMN)]
    if any(a.ndim != 1 or not np.isfinite(a).all() for a in arrays) or len({len(a) for a in arrays}) != 1:
        raise ValueError('GOST columns must be finite aligned one-dimensional arrays')
    jd, psi, pf = arrays
    idx = np.flatnonzero((jd > 2456891.5) & (jd < 2458868.5))
    idx = idx[np.argsort(jd[idx], kind='stable')]
    p = retention.probability(G, density_class)
    kept = idx[rng.random(len(idx)) < p]
    accepted_jd = jd[kept].copy()
    vis = visibility_periods(accepted_jd)
    return DR4Epochs(accepted_jd, rescale_times_astrometry(accepted_jd, 'dr4'),
                     psi[kept].copy(), pf[kept].copy(), kept,
                     dict(model='dr4-independent-retention-v1', data_release='dr4',
                          reference_jd=2457936.875, G=float(G), density_class=density_class,
                          retention_probability=p, n_predicted=len(idx), n_accepted=len(kept),
                          vis_predicted=visibility_periods(jd[idx]), vis_accepted=vis,
                          covered=bool(len(kept) >= 13 and vis >= 12),
                          calibration_path=str(retention.path), calibration_sha256=retention.sha256,
                          min_sources=retention.min_sources))


def sample_dr4_epochs(ra, dec, G, *, density_class, retention, rng):
    """Read raw binned DR4 GOST scans and apply empirical accepted-epoch retention.

    RA/Dec are degrees. Requires the existing healpix_scans data, located via
    GAIAMOCK_DATA_DIR. This standalone API does not change legacy predictors.
    """
    if not np.isfinite(ra) or not np.isfinite(dec) or not -90 <= dec <= 90:
        raise ValueError('RA/Dec must be finite with Dec in [-90, 90]')
    predicted = get_gost_one_position(ra % 360, dec, 'dr4', binned=True)
    return retain_dr4_transits(predicted, G, density_class, retention, rng)
