#!/usr/bin/env python3
"""
CRUCIBLE Phase Diagram Heatmap Generator

Generates publication-quality 2D heatmaps of the (MU, ALPHA) phase space
with four regimes color-coded: healthy / convergence / monoculture / extinction.

Usage:
    python visualize_phase_diagram.py --output phase_diagram.png
    python visualize_phase_diagram.py --output phase_diagram.png --trials 50
    python visualize_phase_diagram.py --quick  # Quick preview (5 trials)
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from crucible import Config, Model, ExperimentRunner
from crucible.analysis.visualization import Visualization


def run_phase_space_sweep(mu_range=None, alpha_range=None, n_trials=30, quick=False):
    """
    Run MU x ALPHA phase space sweep.
    
    Args:
        mu_range: List of MU values (default: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        alpha_range: List of ALPHA values (default: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        n_trials: Number of trials per configuration
        quick: If True, use fewer trials and coarse grid
        
    Returns:
        Dictionary with phase diagram data
    """
    if quick:
        mu_range = [0.0, 0.5, 1.0]
        alpha_range = [0.0, 0.5, 1.0]
        n_trials = 5
    elif mu_range is None:
        mu_range = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        alpha_range = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    print(f"Running MU x ALPHA phase space sweep...")
    print(f"  MU values: {mu_range}")
    print(f"  ALPHA values: {alpha_range}")
    print(f"  Trials per configuration: {n_trials}")
    print(f"  Total runs: {len(mu_range) * len(alpha_range) * n_trials}")
    
    results = {}
    
    for mu in mu_range:
        for alpha in alpha_range:
            key = f"mu_{mu:.1f}_alpha_{alpha:.1f}"
            print(f"\n  Running {key}...")
            
            cfg = Config(
                MU=mu,
                ALPHA=alpha,
                N_TICKS=3000,
                N_TRIALS=n_trials,
                RANDOM_SEED=42,
                EARLY_STOP=True,
                RESOURCE_MODEL_ENABLED=True,
                RESOURCE_AVAILABILITY_MODE="infinite",
            )
            
            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=n_trials)
            
            # Count outcomes
            outcomes = {'healthy': 0, 'convergence': 0, 'monoculture': 0, 'extinction': 0}
            for r in trial_results:
                outcome = r.get('outcome', 'unknown')
                if outcome in outcomes:
                    outcomes[outcome] += 1
            
            # Determine dominant outcome
            dominant = max(outcomes, key=outcomes.get)
            results[key] = {
                'mu': mu,
                'alpha': alpha,
                'outcomes': outcomes,
                'dominant': dominant,
                'healthy_fraction': outcomes['healthy'] / n_trials,
            }
    
    return {
        'mu_range': mu_range,
        'alpha_range': alpha_range,
        'results': results,
        'n_trials': n_trials,
    }


def create_heatmap(sweep_data, output_path="phase_diagram.png"):
    """
    Create publication-quality heatmap from sweep data.
    
    Args:
        sweep_data: Dictionary from run_phase_space_sweep
        output_path: Output file path
    """
    viz = Visualization(output_dir="data/viz")
    
    mu_range = sweep_data['mu_range']
    alpha_range = sweep_data['alpha_range']
    results = sweep_data['results']
    
    # Create outcome matrix (alpha on y-axis, mu on x-axis)
    outcome_matrix = []
    healthy_matrix = []
    
    for alpha in reversed(alpha_range):  # Reverse for correct orientation
        row = []
        healthy_row = []
        for mu in mu_range:
            key = f"mu_{mu:.1f}_alpha_{alpha:.1f}"
            if key in results:
                row.append(results[key]['dominant'])
                healthy_row.append(results[key]['healthy_fraction'])
            else:
                row.append('unknown')
                healthy_row.append(0.0)
        outcome_matrix.append(row)
        healthy_matrix.append(healthy_row)
    
    # Create phase diagram data structure
    phase_data = {
        'x_values': mu_range,
        'y_values': alpha_range,
        'outcome_matrix': outcome_matrix,
    }
    
    # Generate phase diagram
    output_file = viz.phase_diagram(
        phase_data,
        x_param='MU (contagion probability)',
        y_param='ALPHA (merit weight)',
        title='CRUCIBLE Phase Diagram: (MU, ALPHA) Regimes',
        filename=output_path
    )
    
    print(f"\nPhase diagram saved to: {output_file}")
    return output_file


def create_dashboard(sweep_data, output_dir="data/phase_dashboard"):
    """
    Create comprehensive dashboard with multiple visualizations.
    
    Args:
        sweep_data: Dictionary from run_phase_space_sweep
        output_dir: Output directory for dashboard files
    """
    from crucible.analysis.visualization import Visualization
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save summary JSON
    summary_path = output_path / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(sweep_data, f, indent=2)
    print(f"Summary saved to: {summary_path}")
    
    # Create heatmap
    heatmap_path = output_path / "phase_heatmap.png"
    create_heatmap(sweep_data, str(heatmap_path))
    
    # Generate text summary
    summary_text = []
    summary_text.append("# CRUCIBLE Phase Diagram Summary")
    summary_text.append(f"\nGenerated: {datetime.now().isoformat()}")
    summary_text.append(f"\nMU range: {sweep_data['mu_range']}")
    summary_text.append(f"ALPHA range: {sweep_data['alpha_range']}")
    summary_text.append(f"Trials per config: {sweep_data['n_trials']}\n")
    
    summary_text.append("## Dominant Outcomes by Configuration\n")
    summary_text.append("| MU | ALPHA | Dominant Outcome | Healthy % |")
    summary_text.append("|-----|-------|------------------|-----------|")
    
    for result in sweep_data['results'].values():
        summary_text.append(
            f"| {result['mu']:.1f} | {result['alpha']:.1f} | "
            f"{result['dominant']:11s} | {result['healthy_fraction']*100:6.1f}% |"
        )
    
    readme_path = output_path / "README.md"
    with open(readme_path, 'w') as f:
        f.write('\n'.join(summary_text))
    
    print(f"Dashboard saved to: {output_dir}/")
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description='Generate CRUCIBLE phase diagram heatmap'
    )
    parser.add_argument(
        '--output', '-o',
        default='phase_diagram.png',
        help='Output file path (default: phase_diagram.png)'
    )
    parser.add_argument(
        '--trials', '-t',
        type=int,
        default=30,
        help='Number of trials per configuration (default: 30)'
    )
    parser.add_argument(
        '--quick', '-q',
        action='store_true',
        help='Quick mode: coarse grid, 5 trials'
    )
    parser.add_argument(
        '--dashboard', '-d',
        action='store_true',
        help='Generate full dashboard with summary'
    )
    parser.add_argument(
        '--mu-range',
        nargs='+',
        type=float,
        help='Custom MU values (space-separated)'
    )
    parser.add_argument(
        '--alpha-range',
        nargs='+',
        type=float,
        help='Custom ALPHA values (space-separated)'
    )
    
    args = parser.parse_args()
    
    # Run sweep
    sweep_data = run_phase_space_sweep(
        mu_range=args.mu_range,
        alpha_range=args.alpha_range,
        n_trials=args.trials,
        quick=args.quick,
    )
    
    # Generate output
    if args.dashboard:
        output_dir = Path(args.output).stem + "_dashboard"
        create_dashboard(sweep_data, output_dir)
    else:
        create_heatmap(sweep_data, args.output)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
