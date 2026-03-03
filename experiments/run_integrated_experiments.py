#!/usr/bin/env python3
"""
CRUCIBLE Integrated Extension Experiment Suite

Tests the interaction between:
- Market mechanisms
- Innovation/technology
- Geopolitical dynamics
- Policy shocks

Produces results for thesis and technical documentation.

Usage:
    python experiments/run_integrated_experiments.py [--quick]
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from crucible.config.config_new import ImmutableConfig
from crucible.core.model import Model
from crucible.extensions.innovation import (
    InnovationConfig,
    InnovationSystem,
    InnovationRegime,
)
from crucible.extensions.market_mechanisms import (
    MarketConfig,
    MarketSystem,
    MarketType,
)


# =============================================================================
# EXPERIMENT DEFINITIONS
# =============================================================================

@dataclass
class IntegratedExperiment:
    """Definition of an integrated extension experiment."""
    name: str
    description: str
    innovation_config: Dict[str, Any]
    market_config: Dict[str, Any]
    base_config: Dict[str, Any]
    n_ticks: int = 500
    n_trials: int = 20


INTEGRATED_EXPERIMENTS = {
    'innovation_productivity': IntegratedExperiment(
        name='innovation_productivity',
        description='Test innovation productivity effects on faction capital',
        innovation_config={
            'enabled': True,
            'innovation_regime': InnovationRegime.INCREMENTAL,
            'innovation_rate': 0.03,
            'spillover_strength': 0.3,
            'apply_to_yield': True,
        },
        market_config={
            'enabled': False,
        },
        base_config={
            'ALPHA': 0.5,
            'MU': 0.1,
            'N_FACTIONS': 40,
            'N_POSITIONS': 25,
        },
        n_ticks=500,
        n_trials=20,
    ),
    
    'market_oligopoly': IntegratedExperiment(
        name='market_oligopoly',
        description='Test oligopoly market structure effects',
        innovation_config={
            'enabled': False,
        },
        market_config={
            'enabled': True,
            'market_type': MarketType.OLIGOPOLY,
            'price_elasticity': 0.5,
            'custom_params': {
                'competition_type': 'cournot',
                'n_firms': 5,
            }
        },
        base_config={
            'ALPHA': 0.4,
            'MU': 0.05,
            'N_FACTIONS': 40,
            'N_POSITIONS': 25,
        },
        n_ticks=500,
        n_trials=20,
    ),
    
    'innovation_market_combined': IntegratedExperiment(
        name='innovation_market_combined',
        description='Test combined innovation + market effects',
        innovation_config={
            'enabled': True,
            'innovation_regime': InnovationRegime.RADICAL,
            'innovation_rate': 0.02,
            'spillover_strength': 0.2,
            'apply_to_yield': True,
            'affect_market_hhi': True,
        },
        market_config={
            'enabled': True,
            'market_type': MarketType.OLIGOPOLY,
            'price_elasticity': 0.5,
            'custom_params': {
                'competition_type': 'cournot',
                'n_firms': 5,
            }
        },
        base_config={
            'ALPHA': 0.5,
            'MU': 0.1,
            'N_FACTIONS': 40,
            'N_POSITIONS': 25,
        },
        n_ticks=500,
        n_trials=20,
    ),
    
    'ai_accelerated_innovation': IntegratedExperiment(
        name='ai_accelerated_innovation',
        description='Test AI-accelerated innovation regime',
        innovation_config={
            'enabled': True,
            'innovation_regime': InnovationRegime.AI_ACCELERATED,
            'innovation_rate': 0.02,
            'spillover_strength': 0.3,
            'ai_productivity_boost': 0.15,
            'ai_adoption_rate': 0.02,
            'apply_to_yield': True,
        },
        market_config={
            'enabled': False,
        },
        base_config={
            'ALPHA': 0.6,
            'MU': 0.05,
            'N_FACTIONS': 40,
            'N_POSITIONS': 25,
        },
        n_ticks=500,
        n_trials=20,
    ),
    
    'rnd_subsidy_policy': IntegratedExperiment(
        name='rnd_subsidy_policy',
        description='Test R&D subsidy policy effects',
        innovation_config={
            'enabled': True,
            'innovation_regime': InnovationRegime.INCREMENTAL,
            'innovation_rate': 0.02,
            'rnd_subsidy_rate': 0.15,  # 15% R&D subsidy
            'apply_to_yield': True,
        },
        market_config={
            'enabled': False,
        },
        base_config={
            'ALPHA': 0.5,
            'MU': 0.1,
            'N_FACTIONS': 40,
            'N_POSITIONS': 25,
        },
        n_ticks=500,
        n_trials=20,
    ),
}


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

class IntegratedExperimentRunner:
    """Runs integrated extension experiments."""
    
    def __init__(
        self,
        output_dir: str = "data/integrated_experiments",
        quick_mode: bool = False
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.quick_mode = quick_mode
        
        # Results storage
        self.all_results: List[Dict[str, Any]] = []
        self.innovation_snapshots: Dict[str, List[Dict]] = {}
        self.market_snapshots: Dict[str, List[Dict]] = {}
    
    def run_experiment(
        self,
        experiment: IntegratedExperiment
    ) -> Dict[str, Any]:
        """Run a single integrated experiment."""
        
        print(f"\n{'='*60}")
        print(f"Experiment: {experiment.name}")
        print(f"Description: {experiment.description}")
        print(f"{'='*60}")
        
        # Adjust for quick mode
        n_ticks = experiment.n_ticks
        n_trials = experiment.n_trials
        if self.quick_mode:
            n_ticks = min(n_ticks, 200)
            n_trials = min(n_trials, 5)
            print(f"[Quick Mode] Reduced to {n_ticks} ticks, {n_trials} trials")
        
        # Create config
        config_dict = {
            'N_TICKS': n_ticks,
            'RECORD_INTERVAL': max(1, n_ticks // 50),
            **experiment.base_config,
        }
        config = ImmutableConfig(**config_dict)
        
        # Initialize extensions
        innovation_config = InnovationConfig(**experiment.innovation_config)
        market_config = MarketConfig(**experiment.market_config)
        
        innovation_system = InnovationSystem(innovation_config)
        market_system = MarketSystem(market_config)
        
        # Run trials
        trial_results = []
        
        for trial_idx in range(n_trials):
            seed = 42 + trial_idx
            print(f"  Trial {trial_idx+1}/{n_trials} (seed={seed})...", end=" ")
            
            result = self._run_single_trial(
                config=config,
                innovation_system=innovation_system,
                market_system=market_system,
                seed=seed,
                trial_num=trial_idx,
                experiment_name=experiment.name,
            )
            
            trial_results.append(result)
            print(f"Done (final_capital={result['final_total_capital']:.1f})")
        
        # Aggregate results
        experiment_results = {
            'experiment': experiment.name,
            'description': experiment.description,
            'n_trials': len(trial_results),
            'n_ticks': n_ticks,
            'trials': trial_results,
        }
        
        # Save results
        self._save_experiment_results(experiment_results, experiment.name)
        
        return experiment_results
    
    def _run_single_trial(
        self,
        config: ImmutableConfig,
        innovation_system: InnovationSystem,
        market_system: MarketSystem,
        seed: int,
        trial_num: int,
        experiment_name: str
    ) -> Dict[str, Any]:
        """Run a single trial with integrated extensions."""
        
        # Create model
        model = Model(config, seed=seed)
        
        # Attach extensions to model
        model.innovation_system = innovation_system
        model.market_system = market_system
        
        # Initialize innovation states
        for faction_id in model.factions:
            innovation_system.initialize_faction(faction_id)
        
        # Run simulation
        innovation_snapshots = []
        market_snapshots = []
        
        for tick in range(config.N_TICKS):
            # Innovation step
            if innovation_system.config.enabled:
                innovation_summary = innovation_system.step(
                    tick,
                    list(model.factions.values()),
                    model.positions,
                    model.rng
                )
                if tick % config.RECORD_INTERVAL == 0:
                    innovation_snapshots.append({
                        'tick': tick,
                        **innovation_summary,
                    })
            
            # Market step
            if market_system.config.enabled:
                market_summary = market_system.step(
                    tick,
                    list(model.factions.values()),
                    model.positions,
                    model.rng
                )
                if tick % config.RECORD_INTERVAL == 0:
                    market_snapshots.append({
                        'tick': tick,
                        **market_summary,
                    })
            
            # Core model step (yield affected by extensions)
            model.step()
            
            # Apply R&D subsidies
            if innovation_system.config.enabled and innovation_system.config.rnd_subsidy_rate > 0:
                for faction_id in model.factions:
                    subsidy = innovation_system.calculate_rnd_subsidy(faction_id)
                    if subsidy > 0:
                        model.factions[faction_id].capital += subsidy
        
        # Get final summary
        model_summary = model.get_summary()
        
        # Calculate metrics
        active_factions = [f for f in model.factions.values() if not f.is_extinct]
        final_capitals = [f.capital for f in active_factions]
        final_technology = [
            innovation_system.faction_states.get(f.id).technology_stock
            for f in active_factions
            if f.id in innovation_system.faction_states
        ] if innovation_system.config.enabled else []
        
        # Calculate Gini
        gini = self._compute_gini(final_capitals) if len(final_capitals) > 1 else 0
        
        # Calculate HHI adjustment
        base_hhi = market_system.state.hhi if market_system.config.enabled else 0
        adjusted_hhi = innovation_system.get_market_hhi_adjustment(base_hhi)
        
        result = {
            'seed': seed,
            'trial': trial_num,
            'experiment': experiment_name,
            'final_tick': model_summary.get('final_tick', config.N_TICKS),
            'final_n_factions': len(active_factions),
            'final_total_capital': sum(final_capitals),
            'final_gini': gini,
            'final_avg_technology': np.mean(final_technology) if final_technology else 0,
            'final_innovation_rate': innovation_snapshots[-1]['avg_innovation_rate'] if innovation_snapshots else 0,
            'final_market_hhi': adjusted_hhi,
            'gpt_discovered': innovation_system.state.gpt_discovered,
            'singularity_approaching': innovation_system.state.singularity_approaching,
        }
        
        # Store snapshots
        self.innovation_snapshots[experiment_name] = innovation_snapshots
        self.market_snapshots[experiment_name] = market_snapshots
        
        return result
    
    def _compute_gini(self, values: List[float]) -> float:
        """Compute Gini coefficient."""
        if len(values) < 2:
            return 0.0
        
        values = sorted(values)
        n = len(values)
        cumulative = np.cumsum(values)
        return (n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n
    
    def _save_experiment_results(
        self,
        results: Dict[str, Any],
        experiment_name: str
    ) -> None:
        """Save experiment results."""
        
        exp_dir = self.output_dir / experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save trial results as JSON
        with open(exp_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save trial results as CSV
        trials_df = pd.DataFrame(results['trials'])
        trials_df.to_csv(exp_dir / 'trials.csv', index=False)
        
        # Save innovation snapshots
        if self.innovation_snapshots.get(experiment_name):
            innov_df = pd.DataFrame(self.innovation_snapshots[experiment_name])
            innov_df.to_csv(exp_dir / 'innovation_snapshots.csv', index=False)
        
        # Save market snapshots
        if self.market_snapshots.get(experiment_name):
            market_df = pd.DataFrame(self.market_snapshots[experiment_name])
            market_df.to_csv(exp_dir / 'market_snapshots.csv', index=False)
    
    def run_all_experiments(self) -> Dict[str, Any]:
        """Run all defined experiments."""
        
        print("\n" + "="*60)
        print("CRUCIBLE INTEGRATED EXTENSION EXPERIMENT SUITE")
        print(f"Started: {datetime.now().isoformat()}")
        print("="*60)
        
        all_results = {}
        
        for name, experiment in INTEGRATED_EXPERIMENTS.items():
            results = self.run_experiment(experiment)
            all_results[name] = results
        
        # Generate aggregate summary
        self._generate_summary(all_results)
        
        print("\n" + "="*60)
        print("EXPERIMENT SUITE COMPLETE")
        print(f"Finished: {datetime.now().isoformat()}")
        print("="*60)
        
        return all_results
    
    def _generate_summary(
        self,
        all_results: Dict[str, Any]
    ) -> None:
        """Generate aggregate summary."""
        
        # Create summary DataFrame
        summary_data = []
        
        for exp_name, exp_results in all_results.items():
            trials = exp_results['trials']
            
            summary = {
                'experiment': exp_name,
                'n_trials': exp_results['n_trials'],
                'mean_final_capital': np.mean([t['final_total_capital'] for t in trials]),
                'std_final_capital': np.std([t['final_total_capital'] for t in trials]),
                'mean_gini': np.mean([t['final_gini'] for t in trials]),
                'mean_technology': np.mean([t['final_avg_technology'] for t in trials]),
                'mean_innovation_rate': np.mean([t['final_innovation_rate'] for t in trials]),
                'mean_hhi': np.mean([t['final_market_hhi'] for t in trials]),
                'gpt_discovery_rate': sum(1 for t in trials if t['gpt_discovered']) / len(trials),
            }
            
            summary_data.append(summary)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Save summary
        summary_df.to_csv(self.output_dir / 'summary.csv', index=False)
        
        # Generate LaTeX table
        self._generate_latex_table(summary_df)
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY TABLE")
        print("="*60)
        print(summary_df.to_string(index=False))
    
    def _generate_latex_table(
        self,
        summary_df: pd.DataFrame
    ) -> None:
        """Generate LaTeX table for thesis."""
        
        latex_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Integrated Extension Experiment Results}",
            r"\label{tab:integrated_experiments}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Experiment} & \textbf{Trials} & \textbf{Capital} & \textbf{Gini} & \textbf{Technology} & \textbf{Innovation} & \textbf{HHI} \\\\",
            r"\midrule",
        ]
        
        for _, row in summary_df.iterrows():
            exp_name = row['experiment'].replace('_', ' ').title()
            latex_row = (
                f"{exp_name} & "
                f"{row['n_trials']:.0f} & "
                f"{row['mean_final_capital']:.1f} & "
                f"{row['mean_gini']:.3f} & "
                f"{row['mean_technology']:.3f} & "
                f"{row['mean_innovation_rate']:.4f} & "
                f"{row['mean_hhi']:.3f} \\\\"
            )
            latex_lines.append(latex_row)
        
        latex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])
        
        with open(self.output_dir / 'results_table.tex', 'w') as f:
            f.write('\n'.join(latex_lines))
        
        print(f"LaTeX table saved to: {self.output_dir / 'results_table.tex'}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='CRUCIBLE Integrated Extension Experiments'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick mode: fewer trials and ticks for testing'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/integrated_experiments',
        help='Output directory'
    )
    
    args = parser.parse_args()
    
    # Create runner
    runner = IntegratedExperimentRunner(
        output_dir=args.output,
        quick_mode=args.quick,
    )
    
    # Run experiments
    runner.run_all_experiments()
    
    print(f"\nResults exported to: {runner.output_dir.absolute()}")


if __name__ == '__main__':
    main()
