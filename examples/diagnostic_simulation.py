#!/usr/bin/env python3
"""
CRUCIBLE: Diagnostic Simulation

Run a single diagnostic simulation to investigate model behavior.
Useful for troubleshooting high extinction rates or unexpected outcomes.

Usage:
    python diagnostic_simulation.py                    # Default diagnostic
    python diagnostic_simulation.py --preset meritocratic_democracy
    python diagnostic_simulation.py --ticks 5000 --verbose
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from crucible import Config, Model, ExperimentRunner
from crucible.config.presets import get_preset


def run_diagnostic(cfg, verbose=False):
    """Run diagnostic simulation and print detailed output."""
    
    print("\n" + "="*60)
    print("CRUCIBLE Diagnostic Simulation")
    print("="*60)
    
    print("\nConfiguration:")
    print(f"  ALPHA (merit weight): {cfg.ALPHA}")
    print(f"  MU (contagion): {cfg.MU}")
    print(f"  NOISE: {cfg.NOISE}")
    print(f"  INCUMBENT_SHARE: {cfg.INCUMBENT_SHARE}")
    print(f"  N_FACTIONS: {cfg.N_FACTIONS}")
    print(f"  N_TICKS: {cfg.N_TICKS}")
    print(f"  RESOURCE_MODEL_ENABLED: {cfg.RESOURCE_MODEL_ENABLED}")
    print(f"  EARLY_STOP: {cfg.EARLY_STOP}")
    
    print("\nRunning simulation...")
    
    model = Model(cfg, seed=42)
    summary = model.run()
    
    print("\n" + "="*60)
    print("Results")
    print("="*60)
    
    # Outcome
    outcome = summary.get('outcome', 'unknown')
    print(f"\nOutcome: {outcome.upper()}")
    
    # Population
    initial_factions = cfg.N_FACTIONS
    final_active = summary.get('final_active', 0)
    survival_rate = final_active / initial_factions * 100
    print(f"\nPopulation:")
    print(f"  Initial factions: {initial_factions}")
    print(f"  Final active: {final_active}")
    print(f"  Survival rate: {survival_rate:.1f}%")
    
    # Fit metrics
    mean_fit = summary.get('final_mean_fit', 0)
    std_fit = summary.get('final_std_fit', 0)
    print(f"\nFit Metrics:")
    print(f"  Mean fit: {mean_fit:.3f}")
    print(f"  Std fit: {std_fit:.3f}")
    
    # Inequality
    gini = summary.get('final_gini', 0)
    print(f"\nInequality:")
    print(f"  Gini coefficient: {gini:.3f}")
    
    # Time series analysis
    snapshots = summary.get('snapshots', [])
    if snapshots and verbose:
        print("\n" + "="*60)
        print("Time Series (sampled)")
        print("="*60)
        
        # Print every 10th snapshot
        for i, snap in enumerate(snapshots):
            if i % 10 == 0:
                print(f"  Tick {snap['tick']:5d}: "
                      f"Active={snap.get('active_factions', 'N/A'):3d}, "
                      f"Fit={snap.get('mean_fit', 0):.3f}, "
                      f"Gini={snap.get('gini', 0):.3f}")
    
    # Check for potential issues
    print("\n" + "="*60)
    print("Diagnostic Checks")
    print("="*60)
    
    issues = []
    
    if survival_rate < 50:
        issues.append("⚠️  HIGH EXTINCTION: <50% survival rate")
        issues.append("   → Try: Increase YIELD, reduce OVERHEAD/DRAW")
        issues.append("   → Try: Increase N_TICKS for stabilization")
    
    if mean_fit < 0.3:
        issues.append("⚠️  LOW FIT: Mean fit < 0.3")
        issues.append("   → Try: Reduce REQ_DRIFT_VAR")
        issues.append("   → Try: Adjust ALPHA for better selection")
    
    if gini > 0.7:
        issues.append("⚠️  HIGH INEQUALITY: Gini > 0.7")
        issues.append("   → Try: Reduce INCUMBENT_SHARE")
        issues.append("   → Try: Increase ALPHA (more meritocratic)")
    
    if final_active < 10:
        issues.append("⚠️  POPULATION CRASH: <10 factions remaining")
        issues.append("   → Try: Increase N_FACTIONS")
        issues.append("   → Try: Reduce economic stress (OVERHEAD, DRAW)")
    
    if not issues:
        print("✅ All checks passed - system appears healthy")
    else:
        print("\n".join(issues))
    
    # Save detailed results
    output_dir = Path("data/diagnostics")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    results_file = output_dir / f"diagnostic_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump({
            'config': cfg.to_dict(),
            'summary': summary,
            'outcome': outcome,
            'survival_rate': survival_rate,
            'mean_fit': mean_fit,
            'gini': gini,
        }, f, indent=2)
    
    print(f"\nDetailed results saved to: {results_file}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='Run diagnostic simulation')
    parser.add_argument('--preset', '-p', default='meritocratic_democracy',
                        help='Preset configuration to use')
    parser.add_argument('--ticks', '-t', type=int, default=3000,
                        help='Number of simulation ticks')
    parser.add_argument('--factions', '-f', type=int, default=60,
                        help='Number of factions')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output with time series')
    parser.add_argument('--no-resources', action='store_true',
                        help='Disable resource model')
    
    args = parser.parse_args()
    
    # Load preset
    try:
        cfg = get_preset(args.preset)
    except ValueError:
        print(f"Preset '{args.preset}' not found, using defaults")
        cfg = Config()
    
    # Override with command line args
    cfg.N_TICKS = args.ticks
    cfg.N_FACTIONS = args.factions
    cfg.RESOURCE_MODEL_ENABLED = not args.no_resources
    cfg.EARLY_STOP = True
    
    # Run diagnostic
    run_diagnostic(cfg, verbose=args.verbose)
    
    print("\n" + "="*60)
    print("Diagnostic Complete")
    print("="*60)


if __name__ == '__main__':
    main()
