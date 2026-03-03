#!/usr/bin/env python3
"""
CRUCIBLE: Gini Coefficient Calibration Example

This script demonstrates how to tune MU and ALPHA parameters to match a target
Gini coefficient using a simple grid search.

IMPORTANT: This is a synthetic fit exercise, not empirical forecasting.
The model is a parameterized toy model useful for exploring boundary conditions.
It is not predictive of any real-world system.

Usage:
    python calibration_examples/gini_match.py --target 0.45
    python calibration_examples/gini_match.py --target 0.45 --quick

Output:
    Prints parameter combinations that produce Gini coefficients near target.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Dict
from dataclasses import dataclass

import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from crucible.config.config import ImmutableConfig
from crucible.core.model import Model
from crucible.analysis.advanced import AdvancedAnalyzer


@dataclass
class CalibrationResult:
    """Result from a single calibration run."""
    mu: float
    alpha: float
    gini: float
    gini_std: float
    n_trials: int


def calculate_gini(capitals: np.ndarray) -> float:
    """
    Calculate Gini coefficient from capital distribution.

    Formula:
        G = (2 * Σ(i * x_i) - (n + 1) * Σx_i) / (n * Σx_i)

    where x_i are sorted capitals and i is rank index.
    """
    if len(capitals) == 0 or np.sum(capitals) == 0:
        return 0.0

    sorted_capitals = np.sort(capitals)
    n = len(sorted_capitals)
    index = np.arange(1, n + 1)

    gini = (2 * np.sum(index * sorted_capitals) - (n + 1) * np.sum(sorted_capitals))
    gini = gini / (n * np.sum(sorted_capitals))

    return np.clip(gini, 0, 1)


def run_calibration_trial(mu: float, alpha: float,
                          n_ticks: int = 1000,
                          seed: int = None) -> float:
    """
    Run single trial and return final Gini coefficient.

    Args:
        mu: Contagion probability
        alpha: Merit weight
        n_ticks: Simulation length
        seed: Random seed

    Returns:
        Final Gini coefficient
    """
    cfg = ImmutableConfig(
        MU=mu,
        ALPHA=alpha,
        NOISE=0.05,
        N_TICKS=n_ticks,
        N_FACTIONS=60,
        N_POSITIONS=25,
        EARLY_STOP=True,
        RESOURCE_MODEL_ENABLED=True,
    )

    model = Model(cfg, seed=seed)
    results = model.run()

    # Extract final capital distribution
    final_capitals = results.get('final_capitals', [])

    if len(final_capitals) == 0:
        return 0.0

    gini = calculate_gini(np.array(final_capitals))
    return gini


def grid_search(target_gini: float,
                mu_range: List[float] = None,
                alpha_range: List[float] = None,
                n_trials: int = 10,
                n_ticks: int = 1000,
                tolerance: float = 0.05,
                verbose: bool = True) -> List[CalibrationResult]:
    """
    Grid search for parameters matching target Gini.

    Args:
        target_gini: Target Gini coefficient
        mu_range: List of MU values to try
        alpha_range: List of ALPHA values to try
        n_trials: Trials per configuration
        n_ticks: Ticks per trial
        tolerance: Acceptable deviation from target
        verbose: Print progress

    Returns:
        List of CalibrationResult objects matching target
    """
    if mu_range is None:
        mu_range = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    if alpha_range is None:
        alpha_range = [0.3, 0.5, 0.7, 0.9]

    if verbose:
        print(f"=== Gini Calibration Grid Search ===")
        print(f"  Target Gini: {target_gini}")
        print(f"  Tolerance: ±{tolerance}")
        print(f"  MU values: {mu_range}")
        print(f"  ALPHA values: {alpha_range}")
        print(f"  Trials per config: {n_trials}")
        print()

    matching_configs = []
    total_configs = len(mu_range) * len(alpha_range)
    config_idx = 0

    for mu in mu_range:
        for alpha in alpha_range:
            config_idx += 1

            if verbose:
                print(f"  [{config_idx}/{total_configs}] MU={mu}, ALPHA={alpha}...")

            # Run multiple trials
            ginis = []
            for trial in range(n_trials):
                seed = config_idx * 1000 + trial
                gini = run_calibration_trial(mu, alpha, n_ticks, seed)
                ginis.append(gini)

            mean_gini = np.mean(ginis)
            std_gini = np.std(ginis)

            # Check if within tolerance
            if abs(mean_gini - target_gini) <= tolerance:
                result = CalibrationResult(
                    mu=mu,
                    alpha=alpha,
                    gini=mean_gini,
                    gini_std=std_gini,
                    n_trials=n_trials,
                )
                matching_configs.append(result)

                if verbose:
                    print(f"    MATCH: Gini={mean_gini:.3f} (±{std_gini:.3f})")

    return matching_configs


def print_results(results: List[CalibrationResult], target_gini: float):
    """Print calibration results in table format."""
    print()
    print("=" * 60)
    print(f"Calibration Results (Target Gini = {target_gini})")
    print("=" * 60)

    if len(results) == 0:
        print("No configurations found within tolerance.")
        print("Try increasing tolerance or expanding parameter range.")
        return

    print(f"{'MU':<8} {'ALPHA':<8} {'Gini':<10} {'Std':<10} {'Trials':<8}")
    print("-" * 60)

    # Sort by distance from target
    results_sorted = sorted(results, key=lambda r: abs(r.gini - target_gini))

    for r in results_sorted:
        print(f"{r.mu:<8.2f} {r.alpha:<8.2f} {r.gini:<10.3f} {r.gini_std:<10.3f} {r.n_trials:<8}")

    print()
    print(f"Found {len(results)} matching configuration(s).")
    print()
    print("NOTE: These are synthetic fits, not empirical forecasts.")
    print("      The model is a toy model for exploring boundary conditions.")


def main():
    parser = argparse.ArgumentParser(
        description='Calibrate MU and ALPHA to match target Gini coefficient'
    )
    parser.add_argument(
        '--target', '-t',
        type=float,
        default=0.45,
        help='Target Gini coefficient (default: 0.45)'
    )
    parser.add_argument(
        '--tolerance',
        type=float,
        default=0.05,
        help='Acceptable deviation from target (default: 0.05)'
    )
    parser.add_argument(
        '--trials', '-n',
        type=int,
        default=10,
        help='Trials per configuration (default: 10)'
    )
    parser.add_argument(
        '--ticks',
        type=int,
        default=1000,
        help='Ticks per trial (default: 1000)'
    )
    parser.add_argument(
        '--quick', '-q',
        action='store_true',
        help='Quick mode: fewer trials and coarser grid'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        default=True,
        help='Print progress (default: True)'
    )

    args = parser.parse_args()

    # Define parameter ranges
    if args.quick:
        mu_range = [0.0, 0.2, 0.4]
        alpha_range = [0.3, 0.7]
        n_trials = 5
    else:
        mu_range = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        alpha_range = [0.3, 0.5, 0.7, 0.9]
        n_trials = args.trials

    # Run grid search
    results = grid_search(
        target_gini=args.target,
        mu_range=mu_range,
        alpha_range=alpha_range,
        n_trials=n_trials,
        n_ticks=args.ticks,
        tolerance=args.tolerance,
        verbose=args.verbose,
    )

    # Print results
    print_results(results, args.target)


if __name__ == '__main__':
    main()
