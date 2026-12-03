#!/usr/bin/env python3
"""Example: Generate mock binary observations with integrated DR4 pipeline.

This reproduces the workflow from dr4_orbit_selection_function_20261202/code/example_mock_source.py
but using the gaiamock_dr4 integrated API.
"""
import numpy as np
import pandas as pd
from pathlib import Path

# Configuration
BUNDLE = Path(__file__).resolve().parents[1] / 'dr4_orbit_selection_function_20261202'
RETENTION = BUNDLE / 'tables' / 'acceptance_coverage_vs_G.csv'

# Import after configuration
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gaiamock.dr4_mock_sources import DR4MockSourceGenerator


def run_example(n_sources=10, seed=1, density_class='3e3-1e4'):
    """Generate and report mock binary observations."""

    # Initialize generator
    print("Initializing mock source generator...")
    generator = DR4MockSourceGenerator(RETENTION, BUNDLE)

    rng = np.random.default_rng(seed)
    results = []

    print(f"\nGenerating {n_sources} mock sources...")
    for i in range(n_sources):
        try:
            # Random source parameters (illustrative only, not a physical population)
            src = dict(
                ra=rng.uniform(0, 360),
                dec=np.degrees(np.arcsin(rng.uniform(-1, 1))),
                G=rng.uniform(12, 19),
                bp_rp=rng.uniform(0.5, 2.0),
                parallax=10 ** rng.uniform(-0.5, 1),
                pmra=rng.normal(0, 10),
                pmdec=rng.normal(0, 10),
                period_days=10 ** rng.uniform(1.5, 3.5),
                ecc=rng.uniform(0, 0.8),
                a0_mas=10 ** rng.uniform(-1, 0.5),
                inc=np.arccos(rng.uniform(-1, 1)),
                Omega=rng.uniform(0, np.pi),
                omega=rng.uniform(0, 2*np.pi),
                phi_peri=rng.uniform(0, 2*np.pi),
                density_class=density_class,
            )

            # Generate mock observation
            mock = generator.generate(rng=rng, **src)

            # Extract result
            result = dict(
                id=i,
                n_epochs=mock.n_epochs,
                vis_periods=mock.metadata['epochs']['vis_accepted'],
                covered=mock.metadata['coverage']['covered'],
                G=round(src['G'], 2),
                P_true_days=round(src['period_days'], 1),
                a0_true_mas=round(src['a0_mas'], 3),
                k_applied=round(mock.metadata['noise']['k_scale'], 3),
            )
            results.append(result)
            print(f"  [{i+1:2d}] {result['id']:3d}: {result['n_epochs']:2d} epochs, "
                  f"P={result['P_true_days']:7.1f}d, a0={result['a0_true_mas']:.3f}mas")

        except ValueError as e:
            print(f"  [{i+1:2d}] SKIP: {e}")
            result = dict(id=i, error=str(e))
            results.append(result)

    # Print summary table
    print("\n" + "="*110)
    df = pd.DataFrame(results)
    with pd.option_context('display.width', None, 'display.max_columns', None):
        print(df.to_string(index=False))

    n_success = len([r for r in results if 'n_epochs' in r])
    n_skip = len([r for r in results if 'error' in r])
    print(f"\nSummary: {n_success} successful, {n_skip} skipped")


if __name__ == '__main__':
    run_example(n_sources=15, seed=42)
