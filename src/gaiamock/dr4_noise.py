"""Opt-in DR4 median formal errors and production 0x50 noise calibration.

Integrates epoch sampling with noise generation for mock binary observations.
Noise is applied with standard deviation k*sigma_formal; k is applied exactly
once during both noise generation and orbit fitting.
"""
import csv
import importlib.util
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np
from astropy.io import fits


@dataclass
class DR4Noise:
    noise_mas: np.ndarray
    formal_error_mas: np.ndarray
    scaled_error_mas: np.ndarray
    metadata: dict


class DR4NoiseModel:
    """Explicit local reference bundle; no approximate interpolation of the k grid.

    Formal errors interpolate all finite positive median rows as in the reference
    example, but reject extrapolation. Sparse bins remain part of that recipe.
    The unchanged production lookup supplies k; missing support uses k=1.
    """
    def __init__(self, reference_bundle=None, epoch_astrometry_grid=None):
        package_data = Path(__file__).resolve().parents[2] / 'data'
        root = Path(reference_bundle).resolve() if reference_bundle is not None else package_data
        if epoch_astrometry_grid is None and reference_bundle is None:
            epoch_astrometry_grid = package_data
        table = root / 'tables/epoch_error_vs_G.csv'
        lookup = root / 'code/reference/epoch_refit_20261117/lookup.py'
        if not table.exists():
            table = root / 'epoch_error_vs_G.csv'
        with table.open() as f:
            rows = list(csv.DictReader(f))
        pairs = sorted((float(r['G_lo'])+.05, float(r['sigma_formal_p50']))
                       for r in rows if r['sigma_formal_p50'] and
                       np.isfinite(float(r['sigma_formal_p50'])) and float(r['sigma_formal_p50']) > 0)
        self.grid = np.asarray(pairs)
        if not len(pairs) or np.any(np.diff(self.grid[:, 0]) <= 0):
            raise ValueError('Invalid formal-error calibration grid')
        self.lookup = None
        if lookup.exists():
            spec = importlib.util.spec_from_file_location('_gaiamock_dr4_noise_lookup', lookup)
            self.lookup = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.lookup)
        provenance_paths = [table] + [p for p in
            (lookup, lookup.parent/'epoch_scales.fits', lookup.parent/'dr4_rc3_fig6_u0_bins.csv') if p.exists()]
        self.provenance = {str(p): sha256(p.read_bytes()).hexdigest() for p in provenance_paths}
        # The DR4 v2 epoch release supersedes the older lookup.py scale grid.
        # Keep the reference-bundle path for formal-error compatibility, while
        # allowing the new grid to be supplied independently.
        if epoch_astrometry_grid is not None:
            grid_path = Path(epoch_astrometry_grid).resolve()
            if grid_path.is_dir():
                grid_path = grid_path / 'k_grid.fits'
            err_path = grid_path.with_name('epoch_err_grid.fits')
            if err_path.exists():
                with fits.open(err_path, memmap=False) as hdul:
                    ed = hdul[1].data
                    en = {n.lower() for n in hdul[1].columns.names}
                    if {'g', 'sigma_formal_med_mas'} <= en:
                        eg = np.asarray(ed['g'], dtype=float)
                        es = np.asarray(ed['sigma_formal_med_mas'], dtype=float)
                        ok = np.isfinite(eg) & np.isfinite(es) & (es > 0)
                        self.grid = np.column_stack((eg[ok], es[ok]))
                        self.provenance[str(err_path)] = sha256(err_path.read_bytes()).hexdigest()
            with fits.open(grid_path, memmap=False) as hdul:
                data = hdul[1].data
                names = {n.lower() for n in hdul[1].columns.names}
                required = {'g', 'k_sel', 'n_sel', 'has_color'}
                if not required <= names:
                    raise ValueError('Invalid DR4 v2 k grid columns')
                self.k_grid = {n.lower(): np.asarray(data[n]) for n in hdul[1].columns.names}
            self.k_grid_path = grid_path
            self.provenance[str(grid_path)] = sha256(grid_path.read_bytes()).hexdigest()
        else:
            self.k_grid = None

    def _k_from_v2_grid(self, G, bp_rp):
        d = self.k_grid
        color = np.isfinite(bp_rp)
        mask = (d['has_color'] == color) & (d['n_sel'] >= 20) & np.isfinite(d['k_sel']) & (d['k_sel'] > 0)
        if color:
            mask &= np.isfinite(d['bp_rp'])
            x, y = d['g'][mask], d['bp_rp'][mask]
            # Bilinear interpolation over the four nearest supported centers,
            # with weights renormalized when a neighboring cell is absent.
            dist = np.hypot(x - G, y - bp_rp)
            ii = np.argsort(dist)[:4]
        else:
            x, y = d['g'][mask], np.zeros(np.count_nonzero(mask))
            dist = np.abs(x - G)
            ii = np.argsort(dist)[:2]
        if len(ii) == 0:
            return np.nan
        w = 1.0 / np.maximum(dist[ii], 1e-12)
        return float(np.exp(np.sum(w * np.log(d['k_sel'][mask][ii])) / np.sum(w)))

    def parameters(self, G, bp_rp):
        """Return scalar (formal sigma in mas, k, fallback flag)."""
        if not np.isfinite(G) or not self.grid[0, 0] <= G <= self.grid[-1, 0]:
            raise ValueError('G outside formal-error calibration support')
        formal = float(np.interp(G, self.grid[:, 0], self.grid[:, 1]))
        raw = (self._k_from_v2_grid(G, bp_rp) if self.k_grid is not None
               else float(self.lookup.epoch_error_scale(G, bp_rp, ccd_mask=0x50)))
        fallback = not np.isfinite(raw)
        k = 1. if fallback else raw
        if k <= 0:
            raise ValueError('Nonpositive production error scale')
        return formal, k, fallback

    def draw(self, G, bp_rp, n_epochs, rng):
        """Draw noise; direct fitter uses scaled_error_mas exactly once.

        Production wrappers instead receive formal_error_mas and metadata['k'].
        Never give a scaling wrapper scaled_error_mas together with k.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError('rng must be a numpy Generator')
        if not isinstance(n_epochs, (int, np.integer)) or n_epochs < 0:
            raise ValueError('n_epochs must be a nonnegative integer')
        formal, k, fallback = self.parameters(G, bp_rp)
        errors = np.full(n_epochs, formal)
        scaled = errors*k
        return DR4Noise(rng.normal(size=n_epochs)*scaled, errors, scaled,
                        dict(G=float(G), bp_rp=float(bp_rp), k=k, k_fallback=fallback,
                             ccd_mask=0x50, model='dr4-median-formal-gaussian-v1',
                             calibration_sha256=self.provenance.copy()))

    def add_to_signal(self, signal_mas, G, bp_rp, rng):
        """Add noise to an orbital signal; return (y, formal_errors, k).

        signal_mas: observed residuals to which noise is added
        Returns: (observations, formal_error_mas, k_scale_factor)
        """
        signal_mas = np.asarray(signal_mas, dtype=float)
        if signal_mas.ndim != 1 or not np.all(np.isfinite(signal_mas)):
            raise ValueError("signal_mas must be a finite one-dimensional array")
        n = len(signal_mas)
        noise = self.draw(G, bp_rp, n, rng)
        return (signal_mas + noise.noise_mas, noise.formal_error_mas,
                noise.metadata['k'])
