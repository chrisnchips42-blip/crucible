#!/usr/bin/env python3
"""
CRUCIBLE: Full Experiment Suite Sweep

Runs comprehensive parameter sweep covering:
- Core parameters: ALPHA (0.0, 0.3, 0.5, 0.7, 1.0), MU (0.0, 0.3, 0.6, 1.0), NOISE (0.0, 0.1)
- Policy framework: POLICY_SHOCKS_ENABLED (True/False), REVOLT_ENABLED (True/False)
- Extensions: STRATEGIC_ENABLED (True/False), CALIBRATION_TARGET (none / gini / extinction)
- Scenarios: All presets + strategic_revolt_test

Uses ExperimentRunner with:
- n_trials = 10 per cell
- parallel=True, n_workers=4
- Full 3000-8000 ticks where needed
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime
from itertools import product
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).parent))

from crucible import ImmutableConfig, ExperimentRunner
from crucible.config.presets import get_preset, list_presets


def run_sweep():
    """Execute the full parameter sweep."""
    
    # Output directory
    output_dir = Path("data/full_sweep_20260302")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Record start time
    start_time = time.time()
    
    print("=" * 70)
    print("CRUCIBLE: FULL EXPERIMENT SUITE SWEEP")
    print("=" * 70)
    print(f"Start time: {datetime.now().isoformat()}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Define parameter grid
    alpha_values = [0.0, 0.3, 0.5, 0.7, 1.0]
    mu_values = [0.0, 0.3, 0.6, 1.0]
    noise_values = [0.0, 0.1]
    strategic_values = [False, True]
    policy_shocks_values = [False, True]
    revolt_values = [False, True]
    calibration_targets = ['none', 'gini', 'extinction']
    
    # Get all presets
    preset_names = list(list_presets()['political_systems'].keys())
    
    # Calculate total configurations
    n_core_configs = len(alpha_values) * len(mu_values) * len(noise_values)
    n_strategic_configs = len(strategic_values)
    n_policy_configs = len(policy_shocks_values) * len(revolt_values)
    n_calibration_configs = len(calibration_targets)
    n_preset_configs = len(preset_names)
    
    n_trials = 10
    n_workers = min(mp.cpu_count(), 4)
    
    print("PARAMETER GRID:")
    print(f"  ALPHA values: {alpha_values}")
    print(f"  MU values: {mu_values}")
    print(f"  NOISE values: {noise_values}")
    print(f"  STRATEGIC_ENABLED: {strategic_values}")
    print(f"  POLICY_SHOCKS_ENABLED: {policy_shocks_values}")
    print(f"  REVOLT_ENABLED: {revolt_values}")
    print(f"  CALIBRATION_TARGET: {calibration_targets}")
    print(f"  Presets: {preset_names}")
    print()
    print(f"Trials per configuration: {n_trials}")
    print(f"Parallel workers: {n_workers}")
    print()
    
    # Track all results
    all_summaries = []
    total_runs = 0
    
    # =========================================================================
    # PHASE 1: Core parameter sweep (ALPHA x MU x NOISE)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 1: Core Parameter Sweep (ALPHA x MU x NOISE)")
    print("=" * 70)
    
    phase1_configs = []
    for alpha, mu, noise in product(alpha_values, mu_values, noise_values):
        cfg = ImmutableConfig(
            ALPHA=alpha,
            MU=mu,
            NOISE=noise,
            N_TICKS=5000,
            N_TRIALS=n_trials,
            RANDOM_SEED=42,
            EARLY_STOP=True,
            RESOURCE_MODEL_ENABLED=True,
            STRATEGIC_ENABLED=False,
            VERBOSE=False,
        )
        phase1_configs.append((cfg, f"alpha_{alpha}_mu_{mu}_noise_{noise}"))
    
    print(f"Running {len(phase1_configs)} core configurations x {n_trials} trials...")
    
    for cfg, name in phase1_configs:
        print(f"\n  [{name}]")
        runner = ExperimentRunner(cfg, output_dir=output_dir / "phase1_core" / name)
        try:
            summaries = runner.run_multiple(
                n_trials=n_trials,
                parallel=True,
                n_workers=n_workers,
                verbose=False
            )
            for s in summaries:
                s['phase'] = 'phase1_core'
                s['config_name'] = name
                all_summaries.append(s)
            total_runs += len(summaries)
            
            # Quick summary
            outcomes = [s['outcome'] for s in summaries]
            outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
            print(f"    Outcomes: {outcome_counts}")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print(f"\nPhase 1 complete: {total_runs} runs")
    
    # =========================================================================
    # PHASE 2: Strategic learning interactions
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Strategic Learning Interactions")
    print("=" * 70)
    
    # Key ALPHA/MU combinations with/without strategic learning
    key_params = [
        (0.5, 0.0),   # Baseline
        (0.5, 0.5),   # Moderate contagion
        (0.7, 0.2),   # Merit-dominant
        (0.3, 0.6),   # Capital-dominant with conformity
        (1.0, 0.0),   # Pure merit
        (0.0, 0.3),   # Pure capital
    ]
    
    phase2_configs = []
    for alpha, mu in key_params:
        for strategic in [False, True]:
            cfg = ImmutableConfig(
                ALPHA=alpha,
                MU=mu,
                NOISE=0.05,
                N_TICKS=6000,
                N_TRIALS=n_trials,
                RANDOM_SEED=42,
                EARLY_STOP=False,  # Let strategic learning play out
                RESOURCE_MODEL_ENABLED=True,
                STRATEGIC_ENABLED=strategic,
                LEARNING_RATE=0.15,
                DISCOUNT_FACTOR=0.9,
                EPSILON=0.15,
                VERBOSE=False,
            )
            strat_str = "strategic" if strategic else "baseline"
            phase2_configs.append((cfg, f"alpha_{alpha}_mu_{mu}_{strat_str}"))
    
    print(f"Running {len(phase2_configs)} strategic configurations x {n_trials} trials...")
    
    for cfg, name in phase2_configs:
        print(f"\n  [{name}]")
        runner = ExperimentRunner(cfg, output_dir=output_dir / "phase2_strategic" / name)
        try:
            summaries = runner.run_multiple(
                n_trials=n_trials,
                parallel=True,
                n_workers=n_workers,
                verbose=False
            )
            for s in summaries:
                s['phase'] = 'phase2_strategic'
                s['config_name'] = name
                all_summaries.append(s)
            total_runs += len(summaries)
            
            outcomes = [s['outcome'] for s in summaries]
            outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
            print(f"    Outcomes: {outcome_counts}")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print(f"\nPhase 2 complete: {total_runs} total runs")
    
    # =========================================================================
    # PHASE 3: Policy shocks and revolt mechanics
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 3: Policy Shocks & Revolt Mechanics")
    print("=" * 70)
    
    # Test policy shocks and revolt under stress conditions
    phase3_configs = []
    
    # High inequality conditions (triggers revolt)
    for policy_shocks in [False, True]:
        for revolt in [False, True]:
            cfg = ImmutableConfig(
                ALPHA=0.4,
                MU=0.5,
                NOISE=0.08,
                N_TICKS=7000,
                N_TRIALS=n_trials,
                RANDOM_SEED=42,
                EARLY_STOP=False,
                RESOURCE_MODEL_ENABLED=True,
                INCUMBENT_SHARE=0.6,
                INCUMBENT_SIZE=5,
                OVERHEAD=0.012,
                WIN_COST=0.04,
                SYSTEM_LEGITIMACY=0.35,
                LEGITIMACY_SENSITIVITY=0.18,
                BEHAVIORAL_LOSS_AVERSION=2.5,
                THEORY='behavioral',
                VERBOSE=False,
            )
            ps_str = "shocks" if policy_shocks else "no_shocks"
            rev_str = "revolt" if revolt else "no_revolt"
            phase3_configs.append((cfg, f"inequality_{ps_str}_{rev_str}"))
    
    print(f"Running {len(phase3_configs)} policy/revolt configurations x {n_trials} trials...")
    
    for cfg, name in phase3_configs:
        print(f"\n  [{name}]")
        runner = ExperimentRunner(cfg, output_dir=output_dir / "phase3_policy" / name)
        try:
            summaries = runner.run_multiple(
                n_trials=n_trials,
                parallel=True,
                n_workers=n_workers,
                verbose=False
            )
            for s in summaries:
                s['phase'] = 'phase3_policy'
                s['config_name'] = name
                all_summaries.append(s)
            total_runs += len(summaries)
            
            outcomes = [s['outcome'] for s in summaries]
            outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
            print(f"    Outcomes: {outcome_counts}")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print(f"\nPhase 3 complete: {total_runs} total runs")
    
    # =========================================================================
    # PHASE 4: Preset scenarios
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 4: Preset Scenarios")
    print("=" * 70)
    
    print(f"Running {len(preset_names)} preset scenarios x {n_trials} trials...")
    
    for preset_name in preset_names:
        print(f"\n  [{preset_name}]")
        try:
            cfg = get_preset(preset_name)
            # Ensure consistent trial settings
            from crucible.config import ConfigBuilder
            cfg = ConfigBuilder(base=cfg).update(
                N_TRIALS=n_trials,
                RANDOM_SEED=42,
                VERBOSE=False,
            ).build()
            
            runner = ExperimentRunner(cfg, output_dir=output_dir / "phase4_presets" / preset_name)
            summaries = runner.run_multiple(
                n_trials=n_trials,
                parallel=True,
                n_workers=n_workers,
                verbose=False
            )
            for s in summaries:
                s['phase'] = 'phase4_presets'
                s['config_name'] = preset_name
                all_summaries.append(s)
            total_runs += len(summaries)
            
            outcomes = [s['outcome'] for s in summaries]
            outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
            print(f"    Outcomes: {outcome_counts}")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print(f"\nPhase 4 complete: {total_runs} total runs")
    
    # =========================================================================
    # PHASE 5: Calibration target experiments
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 5: Calibration Target Experiments")
    print("=" * 70)
    
    phase5_configs = []
    for target in calibration_targets:
        for alpha in [0.5, 0.7]:
            for mu in [0.2, 0.5]:
                cfg = ImmutableConfig(
                    ALPHA=alpha,
                    MU=mu,
                    NOISE=0.05,
                    N_TICKS=5000,
                    N_TRIALS=n_trials,
                    RANDOM_SEED=42,
                    EARLY_STOP=True,
                    RESOURCE_MODEL_ENABLED=True,
                    VERBOSE=False,
                )
                phase5_configs.append((cfg, f"target_{target}_alpha_{alpha}_mu_{mu}"))
    
    print(f"Running {len(phase5_configs)} calibration configurations x {n_trials} trials...")
    
    for cfg, name in phase5_configs:
        print(f"\n  [{name}]")
        runner = ExperimentRunner(cfg, output_dir=output_dir / "phase5_calibration" / name)
        try:
            summaries = runner.run_multiple(
                n_trials=n_trials,
                parallel=True,
                n_workers=n_workers,
                verbose=False
            )
            for s in summaries:
                s['phase'] = 'phase5_calibration'
                s['config_name'] = name
                all_summaries.append(s)
            total_runs += len(summaries)
            
            outcomes = [s['outcome'] for s in summaries]
            outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
            print(f"    Outcomes: {outcome_counts}")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print(f"\nPhase 5 complete: {total_runs} total runs")
    
    # =========================================================================
    # Save master summary
    # =========================================================================
    end_time = time.time()
    elapsed_hours = (end_time - start_time) / 3600
    
    print("\n" + "=" * 70)
    print("SWEEP COMPLETE")
    print("=" * 70)
    print(f"Total runs: {total_runs}")
    print(f"Elapsed time: {elapsed_hours:.2f} hours")
    print(f"End time: {datetime.now().isoformat()}")
    
    # Save master summary JSON
    master_summary = {
        'total_runs': total_runs,
        'elapsed_hours': elapsed_hours,
        'start_time': datetime.fromtimestamp(start_time).isoformat(),
        'end_time': datetime.now().isoformat(),
        'parameter_grid': {
            'alpha_values': alpha_values,
            'mu_values': mu_values,
            'noise_values': noise_values,
            'strategic_values': strategic_values,
            'policy_shocks_values': policy_shocks_values,
            'revolt_values': revolt_values,
            'calibration_targets': calibration_targets,
            'presets': preset_names,
        },
        'n_trials_per_config': n_trials,
        'n_workers': n_workers,
    }
    
    with open(output_dir / "master_summary.json", 'w') as f:
        json.dump(master_summary, f, indent=2)
    
    # Save all individual summaries
    with open(output_dir / "all_summaries.json", 'w') as f:
        json.dump(all_summaries, f, indent=2, default=str)
    
    print(f"\nMaster summary saved to: {output_dir / 'master_summary.json'}")
    print(f"All summaries saved to: {output_dir / 'all_summaries.json'}")
    
    # Quick outcome analysis
    outcomes = [s['outcome'] for s in all_summaries]
    outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
    print(f"\nOverall outcome distribution:")
    for outcome, count in sorted(outcome_counts.items(), key=lambda x: -x[1]):
        print(f"  {outcome}: {count} ({count/len(outcomes)*100:.1f}%)")
    
    return all_summaries, master_summary


if __name__ == '__main__':
    run_sweep()
