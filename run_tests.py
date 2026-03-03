#!/usr/bin/env python3
"""
CRUCIBLE: Individual Hypothesis Test Runner

Run specific hypothesis tests from the experimental roadmap.
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crucible.config.config import Config
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner
from crucible.analysis.analyzer import Analyzer, analyze_experiment


def test_merit_baseline(n_trials=30, seed=42):
    """
    Test: Pure meritocratic selection prevents entrenchment.
    
    Hypothesis: With ALPHA=1.0 and MU=0, no entrenchment occurs.
    """
    print("\n" + "="*60)
    print("HYPOTHESIS 1: Pure Merit Prevents Entrenchment")
    print("="*60)
    
    cfg = Config(ALPHA=1.0, MU=0.0, N_TICKS=3000, RANDOM_SEED=seed)
    runner = ExperimentRunner(cfg, "data/tests/merit_baseline")
    results = runner.run_multiple(n_trials=n_trials)
    
    analysis = analyze_experiment(results, confidence_level=0.99)
    
    print(f"\nOutcome distribution: {analysis['outcome_distribution']}")
    
    healthy_rate = (analysis['outcome_distribution'].get('healthy', 0) + 
                   analysis['outcome_distribution'].get('convergence', 0))
    
    supported = healthy_rate > 0.5
    print(f"\n{'✓ SUPPORTED' if supported else '✗ NOT SUPPORTED'}: "
          f"Healthy/convergence rate = {healthy_rate:.1%}")
    
    return supported


def test_contagion_monoculture(n_trials=30, seed=42):
    """
    Test: High contagion produces monoculture.
    
    Hypothesis: There exists MU* above which monoculture is unique.
    """
    print("\n" + "="*60)
    print("HYPOTHESIS 2: High Contagion Produces Monoculture")
    print("="*60)
    
    # Compare low vs high contagion
    cfg_low = Config(MU=0.0, N_TICKS=3000, RANDOM_SEED=seed)
    cfg_high = Config(MU=0.8, N_TICKS=3000, RANDOM_SEED=seed+100)
    
    runner_low = ExperimentRunner(cfg_low, "data/tests/contagion_low")
    runner_high = ExperimentRunner(cfg_high, "data/tests/contagion_high")
    
    results_low = runner_low.run_multiple(n_trials=n_trials)
    results_high = runner_high.run_multiple(n_trials=n_trials)
    
    # Count monocultures
    mono_low = sum(1 for r in results_low if r['outcome'] == 'monoculture') / n_trials
    mono_high = sum(1 for r in results_high if r['outcome'] == 'monoculture') / n_trials
    
    print(f"\nLow contagion (MU=0):   {mono_low:.1%} monoculture")
    print(f"High contagion (MU=0.8): {mono_high:.1%} monoculture")
    
    supported = mono_high > mono_low
    print(f"\n{'✓ SUPPORTED' if supported else '✗ NOT SUPPORTED'}: "
          f"High MU produces more monoculture")
    
    return supported


def test_drift_displacement(n_trials=30, seed=42):
    """
    Test: Environmental drift displaces entrenched incumbents.
    
    Hypothesis: High drift rate neutralizes capital advantages.
    """
    print("\n" + "="*60)
    print("HYPOTHESIS 3: Drift Displaces Incumbents")
    print("="*60)
    
    cfg_low = Config(REQ_DRIFT_VAR=0.0, INCUMBENT_SHARE=0.7, INIT_MODE='adversarial',
                     N_TICKS=3000, RANDOM_SEED=seed)
    cfg_high = Config(REQ_DRIFT_VAR=0.001, INCUMBENT_SHARE=0.7, INIT_MODE='adversarial',
                      N_TICKS=3000, RANDOM_SEED=seed)
    
    runner_low = ExperimentRunner(cfg_low, "data/tests/drift_low")
    runner_high = ExperimentRunner(cfg_high, "data/tests/drift_high")
    
    results_low = runner_low.run_multiple(n_trials=n_trials)
    results_high = runner_high.run_multiple(n_trials=n_trials)
    
    # Compare Gini (lower = less entrenchment)
    gini_low = sum(r['final_gini'] for r in results_low) / n_trials
    gini_high = sum(r['final_gini'] for r in results_high) / n_trials
    
    print(f"\nLow drift Gini:  {gini_low:.3f}")
    print(f"High drift Gini: {gini_high:.3f}")
    
    supported = gini_high < gini_low  # Lower Gini = less inequality
    print(f"\n{'✓ SUPPORTED' if supported else '✗ NOT SUPPORTED'}: "
          f"High drift reduces inequality")
    
    return supported


def test_optimal_noise(n_trials=30, seed=42):
    """
    Test: Optimal perceptual noise exists.
    
    Hypothesis: There exists σ* > 0 that maximizes fit.
    """
    print("\n" + "="*60)
    print("HYPOTHESIS 4: Optimal Noise Exists")
    print("="*60)
    
    noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2]
    best_noise = 0
    best_fit = 0
    
    for noise in noise_levels:
        cfg = Config(NOISE=noise, N_TICKS=3000, RANDOM_SEED=seed)
        runner = ExperimentRunner(cfg, f"data/tests/noise_{noise}")
        results = runner.run_multiple(n_trials=n_trials//5)  # Fewer trials per noise level
        
        mean_fit = sum(r['final_mean_fit'] for r in results) / len(results)
        print(f"  Noise σ={noise:.2f}: mean fit = {mean_fit:.4f}")
        
        if mean_fit > best_fit:
            best_fit = mean_fit
            best_noise = noise
    
    supported = best_noise > 0
    print(f"\n{'✓ SUPPORTED' if supported else '✗ NOT SUPPORTED'}: "
          f"Optimal noise σ* = {best_noise:.2f} (fit = {best_fit:.4f})")
    
    return supported


def test_capital_vs_fit(n_trials=30, seed=42):
    """
    Test: ALPHA threshold for capital dominance.
    
    Hypothesis: Below critical ALPHA, capital compounds irreversibly.
    """
    print("\n" + "="*60)
    print("HYPOTHESIS 5: Capital Dominance Threshold")
    print("="*60)
    
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    gini_by_alpha = {}
    
    for alpha in alphas:
        cfg = Config(ALPHA=alpha, N_TICKS=3000, RANDOM_SEED=seed)
        runner = ExperimentRunner(cfg, f"data/tests/alpha_{alpha}")
        results = runner.run_multiple(n_trials=n_trials//len(alphas))
        
        mean_gini = sum(r['final_gini'] for r in results) / len(results)
        gini_by_alpha[alpha] = mean_gini
        print(f"  ALPHA={alpha:.1f}: Gini = {mean_gini:.4f}")
    
    # Check if Gini decreases with ALPHA
    ginis = [gini_by_alpha[a] for a in alphas]
    supported = ginis[0] > ginis[-1]  # High Gini at alpha=0, low at alpha=1
    
    print(f"\n{'✓ SUPPORTED' if supported else '✗ NOT SUPPORTED'}: "
          f"Gini decreases as ALPHA increases")
    
    return supported


def main():
    parser = argparse.ArgumentParser(
        description="Run individual CRUCIBLE hypothesis tests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all tests
  python run_tests.py --all

  # Run specific test
  python run_tests.py --test merit

  # Custom number of trials
  python run_tests.py --test contagion --trials 50

Available tests:
  merit      - Pure merit prevents entrenchment
  contagion  - High contagion produces monoculture
  drift      - Drift displaces incumbents
  noise      - Optimal noise exists
  capital    - Capital dominance threshold
        """
    )
    
    parser.add_argument('--test', '-t', type=str, 
                        choices=['merit', 'contagion', 'drift', 'noise', 'capital', 'all'],
                        help='Specific test to run')
    parser.add_argument('--trials', '-n', type=int, default=30,
                        help='Number of trials per condition')
    parser.add_argument('--seed', '-s', type=int, default=42,
                        help='Base random seed')
    
    args = parser.parse_args()
    
    tests = {
        'merit': test_merit_baseline,
        'contagion': test_contagion_monoculture,
        'drift': test_drift_displacement,
        'noise': test_optimal_noise,
        'capital': test_capital_vs_fit,
    }
    
    if args.test == 'all' or args.test is None:
        results = {}
        for name, func in tests.items():
            results[name] = func(n_trials=args.trials, seed=args.seed)
        
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        
        for name, supported in results.items():
            status = "✓" if supported else "✗"
            print(f"  {status} {name}")
    else:
        tests[args.test](n_trials=args.trials, seed=args.seed)


if __name__ == '__main__':
    main()
