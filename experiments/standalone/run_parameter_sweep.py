#!/usr/bin/env python3
"""
CRUCIBLE: Extended Parameter Sweep

Comprehensive parameter exploration for the heterogeneous framework.
Tests all major features: heterogeneous theories, position sectors, cultural currents.

Output: data/parameter_sweep/YYYYMMDD_HHMMSS/
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import numpy as np

# Add crucible to path
sys.path.insert(0, str(Path(__file__).parent))

from crucible.config.config import Config
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner


def run_parameter_sweep(output_dir: str = "data/parameter_sweep", 
                       n_trials: int = 30,
                       quick: bool = False) -> Dict[str, Any]:
    """
    Run comprehensive parameter sweep.
    
    Experiments:
    1. ALPHA sweep (merit weight) - baseline
    2. MU sweep (contagion) - baseline
    3. Heterogeneous theories vs homogeneous
    4. Position sectors enabled vs disabled
    5. Cultural currents enabled vs disabled
    6. Combined features (all enabled)
    7. Theory distribution variations
    8. Sector distribution variations
    """
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output = Path(output_dir) / timestamp
    base_output.mkdir(parents=True, exist_ok=True)
    
    if quick:
        n_trials = 5
        n_ticks = 1000
        n_factions = 60
    else:
        n_ticks = 5000
        n_factions = 100
    
    print(f"=== CRUCIBLE: Extended Parameter Sweep ===")
    print(f"  Output: {base_output}")
    print(f"  Trials: {n_trials}")
    print(f"  Ticks: {n_ticks}")
    print(f"  Factions: {n_factions}")
    print()
    
    all_results = {}
    
    # ========== Experiment 1: ALPHA Sweep (Baseline) ==========
    print("=" * 60)
    print("Experiment 1: ALPHA Sweep (Baseline)")
    print("=" * 60)
    
    alpha_results = []
    for alpha in [0.0, 0.2, 0.4, 0.6, 0.75, 0.8, 0.9, 1.0]:
        print(f"  ALPHA={alpha}...", end=" ", flush=True)
        cfg = Config(
            ALPHA=alpha,
            MU=0.15,
            NOISE=0.05,
            N_TICKS=n_ticks,
            N_FACTIONS=n_factions,
            HETEROGENEOUS_THEORIES=False,
            POSITION_SECTORS_ENABLED=False,
            CULTURAL_CURRENTS_ENABLED=False,
        )
        runner = ExperimentRunner(cfg)
        results = runner.run_multiple(n_trials=n_trials)
        
        summary = {
            'ALPHA': alpha,
            'mean_fit': np.mean([r['final_mean_fit'] for r in results]),
            'mean_gini': np.mean([r.get('final_gini', 0) for r in results]),
            'survival_rate': np.mean([r['final_active'] / n_factions for r in results]),
            'outcomes': summarize_outcomes(results),
        }
        alpha_results.append(summary)
        print(f"fit={summary['mean_fit']:.3f}, survival={summary['survival_rate']:.1%}")
    
    all_results['alpha_sweep'] = alpha_results
    
    # ========== Experiment 2: MU Sweep (Baseline) ==========
    print()
    print("=" * 60)
    print("Experiment 2: MU Sweep (Baseline)")
    print("=" * 60)
    
    mu_results = []
    for mu in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]:
        print(f"  MU={mu}...", end=" ", flush=True)
        cfg = Config(
            ALPHA=0.75,
            MU=mu,
            NOISE=0.05,
            N_TICKS=n_ticks,
            N_FACTIONS=n_factions,
        )
        runner = ExperimentRunner(cfg)
        results = runner.run_multiple(n_trials=n_trials)
        
        summary = {
            'MU': mu,
            'mean_fit': np.mean([r['final_mean_fit'] for r in results]),
            'monoculture_rate': np.mean([r.get('final_monoculture_fraction', 0) for r in results]),
            'survival_rate': np.mean([r['final_active'] / n_factions for r in results]),
            'outcomes': summarize_outcomes(results),
        }
        mu_results.append(summary)
        print(f"fit={summary['mean_fit']:.3f}, mono={summary['monoculture_rate']:.1%}")
    
    all_results['mu_sweep'] = mu_results
    
    # ========== Experiment 3: Heterogeneous Theories ==========
    print()
    print("=" * 60)
    print("Experiment 3: Heterogeneous Theories")
    print("=" * 60)
    
    het_results = []
    theory_configs = [
        ('homogeneous_classical', {'classical': 1.0}),
        ('homogeneous_marxist', {'marxist': 1.0}),
        ('homogeneous_behavioral', {'behavioral': 1.0}),
        ('heterogeneous_balanced', {'classical': 0.4, 'marxist': 0.2, 'behavioral': 0.3, 'institutionalist': 0.1}),
        ('heterogeneous_classical_dominant', {'classical': 0.7, 'marxist': 0.1, 'behavioral': 0.1, 'institutionalist': 0.1}),
        ('heterogeneous_diverse', {'classical': 0.25, 'marxist': 0.25, 'behavioral': 0.25, 'institutionalist': 0.25}),
    ]
    
    for name, weights in theory_configs:
        print(f"  {name}...", end=" ", flush=True)
        cfg = Config(
            ALPHA=0.75,
            MU=0.15,
            NOISE=0.05,
            N_TICKS=n_ticks,
            N_FACTIONS=n_factions,
            HETEROGENEOUS_THEORIES=True,
            THEORY_DISTRIBUTION='weighted',
            AGENT_THEORY_WEIGHTS=weights,
        )
        runner = ExperimentRunner(cfg)
        results = runner.run_multiple(n_trials=n_trials)
        
        summary = {
            'configuration': name,
            'weights': weights,
            'mean_fit': np.mean([r['final_mean_fit'] for r in results]),
            'mean_gini': np.mean([r.get('final_gini', 0) for r in results]),
            'survival_rate': np.mean([r['final_active'] / n_factions for r in results]),
            'outcomes': summarize_outcomes(results),
        }
        het_results.append(summary)
        print(f"fit={summary['mean_fit']:.3f}, survival={summary['survival_rate']:.1%}")
    
    all_results['heterogeneous_theories'] = het_results
    
    # ========== Experiment 4: Position Sectors ==========
    print()
    print("=" * 60)
    print("Experiment 4: Position Sectors")
    print("=" * 60)
    
    sector_results = []
    sector_configs = [
        ('sectors_disabled', False),
        ('sectors_enabled_realistic', True),
    ]
    
    for name, enabled in sector_configs:
        print(f"  {name}...", end=" ", flush=True)
        cfg = Config(
            ALPHA=0.75,
            MU=0.15,
            NOISE=0.05,
            N_TICKS=n_ticks,
            N_FACTIONS=n_factions,
            POSITION_SECTORS_ENABLED=enabled,
            SECTOR_DISTRIBUTION='realistic' if enabled else 'uniform',
        )
        runner = ExperimentRunner(cfg)
        results = runner.run_multiple(n_trials=n_trials)
        
        summary = {
            'configuration': name,
            'sectors_enabled': enabled,
            'mean_fit': np.mean([r['final_mean_fit'] for r in results]),
            'mean_gini': np.mean([r.get('final_gini', 0) for r in results]),
            'survival_rate': np.mean([r['final_active'] / n_factions for r in results]),
            'outcomes': summarize_outcomes(results),
        }
        sector_results.append(summary)
        print(f"fit={summary['mean_fit']:.3f}, survival={summary['survival_rate']:.1%}")
    
    all_results['position_sectors'] = sector_results
    
    # ========== Experiment 5: Cultural Currents ==========
    print()
    print("=" * 60)
    print("Experiment 5: Cultural Currents")
    print("=" * 60)
    
    current_results = []
    current_configs = [
        ('currents_disabled', False),
        ('currents_enabled', True),
    ]
    
    for name, enabled in current_configs:
        print(f"  {name}...", end=" ", flush=True)
        cfg = Config(
            ALPHA=0.75,
            MU=0.15,
            NOISE=0.05,
            N_TICKS=n_ticks,
            N_FACTIONS=n_factions,
            CULTURAL_CURRENTS_ENABLED=enabled,
            CULTURAL_CURRENTS={
                'populism': {'strength': 0.3, 'direction': 'anti_establishment'},
                'technocracy': {'strength': 0.5, 'direction': 'expertise'},
                'nationalism': {'strength': 0.4, 'direction': 'protectionist'},
                'globalism': {'strength': 0.6, 'direction': 'integration'},
            } if enabled else {},
        )
        runner = ExperimentRunner(cfg)
        results = runner.run_multiple(n_trials=n_trials)
        
        summary = {
            'configuration': name,
            'currents_enabled': enabled,
            'mean_fit': np.mean([r['final_mean_fit'] for r in results]),
            'agenda_std': np.mean([r.get('final_agenda_std', 0) for r in results]),
            'survival_rate': np.mean([r['final_active'] / n_factions for r in results]),
            'outcomes': summarize_outcomes(results),
        }
        current_results.append(summary)
        print(f"fit={summary['mean_fit']:.3f}, agenda_std={summary['agenda_std']:.3f}")
    
    all_results['cultural_currents'] = current_results
    
    # ========== Experiment 6: Combined Features ==========
    print()
    print("=" * 60)
    print("Experiment 6: Combined Features (All Enabled)")
    print("=" * 60)
    
    combined_results = []
    combined_configs = [
        ('baseline', False, False, False),
        ('heterogeneous_only', True, False, False),
        ('sectors_only', False, True, False),
        ('currents_only', False, False, True),
        ('all_features', True, True, True),
    ]
    
    for name, het, sec, cur in combined_configs:
        print(f"  {name}...", end=" ", flush=True)
        cfg = Config(
            ALPHA=0.75,
            MU=0.15,
            NOISE=0.05,
            N_TICKS=n_ticks,
            N_FACTIONS=n_factions,
            HETEROGENEOUS_THEORIES=het,
            AGENT_THEORY_WEIGHTS={'classical': 0.4, 'marxist': 0.2, 'behavioral': 0.3, 'institutionalist': 0.1},
            POSITION_SECTORS_ENABLED=sec,
            CULTURAL_CURRENTS_ENABLED=cur,
        )
        runner = ExperimentRunner(cfg)
        results = runner.run_multiple(n_trials=n_trials)
        
        summary = {
            'configuration': name,
            'heterogeneous': het,
            'sectors': sec,
            'currents': cur,
            'mean_fit': np.mean([r['final_mean_fit'] for r in results]),
            'mean_gini': np.mean([r.get('final_gini', 0) for r in results]),
            'agenda_std': np.mean([r.get('final_agenda_std', 0) for r in results]),
            'survival_rate': np.mean([r['final_active'] / n_factions for r in results]),
            'outcomes': summarize_outcomes(results),
        }
        combined_results.append(summary)
        print(f"fit={summary['mean_fit']:.3f}, survival={summary['survival_rate']:.1%}")
    
    all_results['combined_features'] = combined_results
    
    # ========== Save Results ==========
    print()
    print("=" * 60)
    print("Saving Results")
    print("=" * 60)
    
    # Save JSON
    json_path = base_output / "all_results.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  JSON: {json_path}")
    
    # Save summary README
    readme_path = base_output / "README.md"
    write_readme(readme_path, all_results, n_trials, n_ticks, n_factions)
    print(f"  README: {readme_path}")
    
    print()
    print(f"=== Complete ===")
    print(f"Results: {base_output}")
    
    return all_results


def summarize_outcomes(results: List[Dict]) -> Dict[str, int]:
    """Summarize outcome distribution."""
    outcomes = [r.get('outcome', 'unknown') for r in results]
    return {
        'healthy': outcomes.count('healthy'),
        'convergence': outcomes.count('convergence'),
        'monoculture': outcomes.count('monoculture'),
        'extinction': outcomes.count('extinction'),
    }


def write_readme(path: Path, results: Dict, n_trials: int, n_ticks: int, n_factions: int) -> None:
    """Write summary README."""
    
    # Find optimal values
    alpha_sweep = results.get('alpha_sweep', [])
    mu_sweep = results.get('mu_sweep', [])
    combined = results.get('combined_features', [])
    
    # Best ALPHA
    best_alpha = max(alpha_sweep, key=lambda x: x['mean_fit']) if alpha_sweep else None
    best_mu = max(mu_sweep, key=lambda x: x['mean_fit']) if mu_sweep else None
    best_combined = max(combined, key=lambda x: x['mean_fit']) if combined else None
    
    content = f"""# CRUCIBLE: Extended Parameter Sweep Results

**Generated:** {datetime.now().isoformat()}
**Trials per condition:** {n_trials}
**Ticks:** {n_ticks}
**Factions:** {n_factions}

---

## Key Findings

### Optimal ALPHA (Merit Weight)

"""
    
    if best_alpha:
        content += f"""
| ALPHA | Mean Fit | Survival Rate | Outcomes |
|-------|----------|---------------|----------|
| {best_alpha['ALPHA']} | {best_alpha['mean_fit']:.3f} | {best_alpha['survival_rate']:.1%} | {best_alpha['outcomes']} |

**Optimal ALPHA ≈ {best_alpha['ALPHA']}** for maximizing fit.

"""
    
    content += """
### Optimal MU (Contagion)

"""
    
    if best_mu:
        content += f"""
| MU | Mean Fit | Monoculture Rate | Outcomes |
|----|----------|------------------|----------|
| {best_mu['MU']} | {best_mu['mean_fit']:.3f} | {best_mu['monoculture_rate']:.1%} | {best_mu['outcomes']} |

**Optimal MU ≈ {best_mu['MU']}** for balancing fit and diversity.

"""
    
    content += """
### Heterogeneous Theories

"""
    
    het_results = results.get('heterogeneous_theories', [])
    if het_results:
        content += "| Configuration | Mean Fit | Survival | Outcomes |\n"
        content += "|---------------|----------|----------|----------|\n"
        for r in het_results:
            content += f"| {r['configuration']} | {r['mean_fit']:.3f} | {r['survival_rate']:.1%} | {r['outcomes']} |\n"
        content += "\n"
    
    content += """
### Position Sectors

"""
    
    sector_results = results.get('position_sectors', [])
    if sector_results:
        for r in sector_results:
            content += f"- **{r['configuration']}**: fit={r['mean_fit']:.3f}, survival={r['survival_rate']:.1%}\n"
        content += "\n"
    
    content += """
### Cultural Currents

"""
    
    current_results = results.get('cultural_currents', [])
    if current_results:
        for r in current_results:
            content += f"- **{r['configuration']}**: fit={r['mean_fit']:.3f}, agenda_std={r['agenda_std']:.3f}\n"
        content += "\n"
    
    content += """
### Combined Features

"""
    
    if combined:
        for r in combined:
            content += f"- **{r['configuration']}**: fit={r['mean_fit']:.3f}, survival={r['survival_rate']:.1%}, agenda_std={r['agenda_std']:.3f}\n"
    
    content += f"""

---

## Output Files

- `all_results.json` - Complete JSON data
- `README.md` - This summary

## Configuration

All experiments used:
- ALPHA=0.75 (except ALPHA sweep)
- MU=0.15 (except MU sweep)
- NOISE=0.05
- N_TICKS={n_ticks}
- N_FACTIONS={n_factions}
"""
    
    with open(path, 'w') as f:
        f.write(content)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CRUCIBLE Extended Parameter Sweep")
    parser.add_argument("--trials", type=int, default=30, help="Number of trials per condition")
    parser.add_argument("--quick", action="store_true", help="Quick mode (5 trials, 1000 ticks)")
    parser.add_argument("--output", type=str, default="data/parameter_sweep", help="Output directory")
    
    args = parser.parse_args()
    
    run_parameter_sweep(
        output_dir=args.output,
        n_trials=args.trials,
        quick=args.quick
    )
