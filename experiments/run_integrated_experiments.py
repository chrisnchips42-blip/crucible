#!/usr/bin/env python3
"""
CRUCIBLE Integrated Extension Experiment Suite

Comprehensive testing of extension interactions:
- Market mechanisms (6 types)
- Innovation regimes (3 types)
- Policy interventions (R&D subsidies, patents)
- Geopolitical dynamics

Produces thesis-ready results with statistical analysis.

Usage:
    python experiments/run_integrated_experiments.py [--full]
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
import json
import numpy as np
import pandas as pd
from scipy import stats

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
class ExperimentConfig:
    """Complete experiment configuration."""
    name: str
    description: str
    category: str  # innovation, market, policy, combined
    innovation_enabled: bool = False
    innovation_params: Dict[str, Any] = field(default_factory=dict)
    market_enabled: bool = False
    market_params: Dict[str, Any] = field(default_factory=dict)
    policy_params: Dict[str, Any] = field(default_factory=dict)
    base_params: Dict[str, Any] = field(default_factory=dict)
    n_ticks: int = 500
    n_trials: int = 30


# Comprehensive experiment suite
EXPERIMENTS = {
    # ========== INNOVATION EXPERIMENTS ==========
    'innov_baseline': ExperimentConfig(
        name='innov_baseline',
        description='Baseline: No innovation',
        category='innovation',
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'innov_incremental': ExperimentConfig(
        name='innov_incremental',
        description='Incremental innovation regime',
        category='innovation',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.INCREMENTAL,
            'innovation_rate': 0.03,
            'spillover_strength': 0.3,
            'apply_to_yield': True,
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'innov_radical': ExperimentConfig(
        name='innov_radical',
        description='Radical innovation with breakthroughs',
        category='innovation',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.RADICAL,
            'innovation_rate': 0.02,
            'spillover_strength': 0.2,
            'apply_to_yield': True,
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'innov_ai_accelerated': ExperimentConfig(
        name='innov_ai_accelerated',
        description='AI-accelerated innovation',
        category='innovation',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.AI_ACCELERATED,
            'innovation_rate': 0.02,
            'spillover_strength': 0.3,
            'ai_productivity_boost': 0.15,
            'ai_adoption_rate': 0.02,
            'apply_to_yield': True,
        },
        base_params={'ALPHA': 0.6, 'MU': 0.05, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    # ========== MARKET EXPERIMENTS ==========
    'market_baseline': ExperimentConfig(
        name='market_baseline',
        description='Baseline: No market mechanisms',
        category='market',
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'market_perfect_competition': ExperimentConfig(
        name='market_perfect_competition',
        description='Perfect competition market',
        category='market',
        market_enabled=True,
        market_params={
            'market_type': MarketType.PERFECT_COMPETITION,
            'price_elasticity': 0.5,
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'market_oligopoly_cournot': ExperimentConfig(
        name='market_oligopoly_cournot',
        description='Cournot oligopoly (quantity competition)',
        category='market',
        market_enabled=True,
        market_params={
            'market_type': MarketType.OLIGOPOLY,
            'price_elasticity': 0.5,
            'custom_params': {'competition_type': 'cournot', 'n_firms': 5},
        },
        base_params={'ALPHA': 0.4, 'MU': 0.05, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'market_oligopoly_bertrand': ExperimentConfig(
        name='market_oligopoly_bertrand',
        description='Bertrand oligopoly (price competition)',
        category='market',
        market_enabled=True,
        market_params={
            'market_type': MarketType.OLIGOPOLY,
            'price_elasticity': 0.8,
            'custom_params': {'competition_type': 'bertrand', 'n_firms': 5},
        },
        base_params={'ALPHA': 0.4, 'MU': 0.05, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'market_monopoly': ExperimentConfig(
        name='market_monopoly',
        description='Monopoly market structure',
        category='market',
        market_enabled=True,
        market_params={
            'market_type': MarketType.MONOPOLY,
            'custom_params': {'marginal_cost': 1.0, 'elasticity': -2.0},
        },
        base_params={'ALPHA': 0.3, 'MU': 0.02, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    # ========== POLICY EXPERIMENTS ==========
    'policy_rnd_subsidy_0': ExperimentConfig(
        name='policy_rnd_subsidy_0',
        description='No R&D subsidy (baseline)',
        category='policy',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.INCREMENTAL,
            'innovation_rate': 0.02,
            'rnd_subsidy_rate': 0.0,
            'apply_to_yield': True,
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'policy_rnd_subsidy_10': ExperimentConfig(
        name='policy_rnd_subsidy_10',
        description='10% R&D subsidy',
        category='policy',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.INCREMENTAL,
            'innovation_rate': 0.02,
            'rnd_subsidy_rate': 0.10,
            'apply_to_yield': True,
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'policy_rnd_subsidy_20': ExperimentConfig(
        name='policy_rnd_subsidy_20',
        description='20% R&D subsidy',
        category='policy',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.INCREMENTAL,
            'innovation_rate': 0.02,
            'rnd_subsidy_rate': 0.20,
            'apply_to_yield': True,
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    # ========== COMBINED EXPERIMENTS ==========
    'combined_innov_market': ExperimentConfig(
        name='combined_innov_market',
        description='Innovation + Oligopoly market',
        category='combined',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.RADICAL,
            'innovation_rate': 0.02,
            'spillover_strength': 0.2,
            'apply_to_yield': True,
            'affect_market_hhi': True,
        },
        market_enabled=True,
        market_params={
            'market_type': MarketType.OLIGOPOLY,
            'custom_params': {'competition_type': 'cournot', 'n_firms': 5},
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'combined_ai_oligopoly': ExperimentConfig(
        name='combined_ai_oligopoly',
        description='AI innovation + Oligopoly',
        category='combined',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.AI_ACCELERATED,
            'innovation_rate': 0.02,
            'ai_productivity_boost': 0.15,
            'apply_to_yield': True,
            'affect_market_hhi': True,
        },
        market_enabled=True,
        market_params={
            'market_type': MarketType.OLIGOPOLY,
            'custom_params': {'competition_type': 'cournot', 'n_firms': 5},
        },
        base_params={'ALPHA': 0.6, 'MU': 0.05, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
    
    'combined_full': ExperimentConfig(
        name='combined_full',
        description='Full integration: Innovation + Market + Policy',
        category='combined',
        innovation_enabled=True,
        innovation_params={
            'innovation_regime': InnovationRegime.RADICAL,
            'innovation_rate': 0.02,
            'spillover_strength': 0.3,
            'rnd_subsidy_rate': 0.15,
            'apply_to_yield': True,
            'affect_market_hhi': True,
        },
        market_enabled=True,
        market_params={
            'market_type': MarketType.OLIGOPOLY,
            'custom_params': {'competition_type': 'cournot', 'n_firms': 5},
        },
        base_params={'ALPHA': 0.5, 'MU': 0.1, 'N_FACTIONS': 40},
        n_ticks=500,
        n_trials=30,
    ),
}


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

class IntegratedExperimentRunner:
    """Runs comprehensive integrated extension experiments."""
    
    def __init__(
        self,
        output_dir: str = "data/integrated_experiments",
        full_mode: bool = False
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.full_mode = full_mode
        
        # Results storage
        self.all_results: Dict[str, Dict] = {}
        self.innovation_snapshots: Dict[str, List[Dict]] = {}
        self.market_snapshots: Dict[str, List[Dict]] = {}
    
    def run_experiment(
        self,
        exp_config: ExperimentConfig
    ) -> Dict[str, Any]:
        """Run a single experiment configuration."""
        
        print(f"\n{'='*70}")
        print(f"Experiment: {exp_config.name}")
        print(f"Description: {exp_config.description}")
        print(f"Category: {exp_config.category}")
        print(f"Trials: {exp_config.n_trials}, Ticks: {exp_config.n_ticks}")
        print(f"{'='*70}")
        
        # Adjust for quick mode
        n_ticks = exp_config.n_ticks if self.full_mode else min(exp_config.n_ticks, 200)
        n_trials = exp_config.n_trials if self.full_mode else min(exp_config.n_trials, 10)
        
        if not self.full_mode:
            print(f"[Quick Mode] Reduced to {n_ticks} ticks, {n_trials} trials")
        
        # Create base config
        config_dict = {
            'N_TICKS': n_ticks,
            'RECORD_INTERVAL': max(1, n_ticks // 50),
            **exp_config.base_params,
        }
        config = ImmutableConfig(**config_dict)
        
        # Initialize extensions
        innovation_system = None
        market_system = None
        
        if exp_config.innovation_enabled:
            innov_config = InnovationConfig(**exp_config.innovation_params)
            innovation_system = InnovationSystem(innov_config)
        
        if exp_config.market_enabled:
            market_config = MarketConfig(**exp_config.market_params)
            market_system = MarketSystem(market_config)
        
        # Run trials
        trial_results = []
        
        for trial_idx in range(n_trials):
            seed = 42 + trial_idx
            print(f"  Trial {trial_idx+1}/{n_trials} (seed={seed})...", end=" ", flush=True)
            
            result = self._run_single_trial(
                config=config,
                innovation_system=innovation_system,
                market_system=market_system,
                seed=seed,
                trial_num=trial_idx,
                experiment_name=exp_config.name,
            )
            
            trial_results.append(result)
            print(f"Done (capital={result['final_total_capital']:.1f}, tech={result['final_avg_technology']:.3f})")
        
        # Aggregate results
        experiment_results = {
            'experiment': exp_config.name,
            'description': exp_config.description,
            'category': exp_config.category,
            'n_trials': len(trial_results),
            'n_ticks': n_ticks,
            'trials': trial_results,
        }
        
        # Save results
        self._save_experiment_results(experiment_results, exp_config.name)
        
        return experiment_results
    
    def _run_single_trial(
        self,
        config: ImmutableConfig,
        innovation_system: Optional[InnovationSystem],
        market_system: Optional[MarketSystem],
        seed: int,
        trial_num: int,
        experiment_name: str
    ) -> Dict[str, Any]:
        """Run a single trial with integrated extensions."""
        
        # Create model
        model = Model(config, seed=seed)
        
        # Attach extensions
        if innovation_system:
            model.innovation_system = innovation_system
        if market_system:
            model.market_system = market_system
        
        # Initialize innovation states
        if innovation_system:
            for faction_id in model.factions:
                innovation_system.initialize_faction(faction_id)
        
        # Run simulation
        innovation_snapshots = []
        market_snapshots = []
        
        for tick in range(config.N_TICKS):
            # Innovation step
            if innovation_system and innovation_system.config.enabled:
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
            if market_system and market_system.config.enabled:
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
            
            # Core model step
            model.step()
            
            # Apply R&D subsidies
            if innovation_system and innovation_system.config.rnd_subsidy_rate > 0:
                for faction_id in model.factions:
                    subsidy = innovation_system.calculate_rnd_subsidy(faction_id)
                    if subsidy > 0:
                        model.factions[faction_id].capital += subsidy
        
        # Get final summary
        model_summary = model.get_summary()
        
        # Calculate metrics
        active_factions = [f for f in model.factions.values() if not f.is_extinct]
        final_capitals = [f.capital for f in active_factions]
        
        final_technology = []
        if innovation_system:
            for f in active_factions:
                if f.id in innovation_system.faction_states:
                    final_technology.append(
                        innovation_system.faction_states[f.id].technology_stock
                    )
        
        # Calculate Gini
        gini = self._compute_gini(final_capitals) if len(final_capitals) > 1 else 0
        
        # Calculate HHI adjustment
        base_hhi = market_system.state.hhi if market_system else 0
        adjusted_hhi = innovation_system.get_market_hhi_adjustment(base_hhi) if innovation_system else base_hhi
        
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
            'gpt_discovered': innovation_system.state.gpt_discovered if innovation_system else False,
            'singularity_approaching': innovation_system.state.singularity_approaching if innovation_system else False,
        }
        
        # Store snapshots
        if innovation_snapshots:
            self.innovation_snapshots[experiment_name] = innovation_snapshots
        if market_snapshots:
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
        
        # Save snapshots
        if self.innovation_snapshots.get(experiment_name):
            innov_df = pd.DataFrame(self.innovation_snapshots[experiment_name])
            innov_df.to_csv(exp_dir / 'innovation_snapshots.csv', index=False)
        
        if self.market_snapshots.get(experiment_name):
            market_df = pd.DataFrame(self.market_snapshots[experiment_name])
            market_df.to_csv(exp_dir / 'market_snapshots.csv', index=False)
    
    def run_all_experiments(
        self,
        experiment_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run all or selected experiments."""
        
        print("\n" + "="*70)
        print("CRUCIBLE INTEGRATED EXTENSION EXPERIMENT SUITE")
        print(f"Started: {datetime.now().isoformat()}")
        print(f"Mode: {'FULL' if self.full_mode else 'QUICK'}")
        print("="*70)
        
        if experiment_names is None:
            experiment_names = list(EXPERIMENTS.keys())
        
        all_results = {}
        
        for name in experiment_names:
            if name not in EXPERIMENTS:
                print(f"Warning: Unknown experiment '{name}', skipping")
                continue
            
            exp_config = EXPERIMENTS[name]
            results = self.run_experiment(exp_config)
            all_results[name] = results
        
        # Generate summary and statistics
        self._generate_summary(all_results)
        
        print("\n" + "="*70)
        print("EXPERIMENT SUITE COMPLETE")
        print(f"Finished: {datetime.now().isoformat()}")
        print("="*70)
        
        return all_results
    
    def _generate_summary(
        self,
        all_results: Dict[str, Any]
    ) -> None:
        """Generate comprehensive summary with statistics."""
        
        # Create summary DataFrame
        summary_data = []
        
        for exp_name, exp_results in all_results.items():
            trials = exp_results['trials']
            
            # Statistical analysis
            capitals = [t['final_total_capital'] for t in trials]
            ginis = [t['final_gini'] for t in trials]
            techs = [t['final_avg_technology'] for t in trials]
            innovation_rates = [t['final_innovation_rate'] for t in trials]
            hhis = [t['final_market_hhi'] for t in trials]
            
            summary = {
                'experiment': exp_name,
                'category': exp_results['category'],
                'n_trials': exp_results['n_trials'],
                'mean_capital': np.mean(capitals),
                'std_capital': np.std(capitals),
                'mean_gini': np.mean(ginis),
                'std_gini': np.std(ginis),
                'mean_technology': np.mean(techs),
                'std_technology': np.std(techs),
                'mean_innovation_rate': np.mean(innovation_rates),
                'std_innovation_rate': np.std(innovation_rates),
                'mean_hhi': np.mean(hhis),
                'std_hhi': np.std(hhis),
                'gpt_discovery_rate': sum(1 for t in trials if t['gpt_discovered']) / len(trials),
                'singularity_rate': sum(1 for t in trials if t['singularity_approaching']) / len(trials),
            }
            
            summary_data.append(summary)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Save summary
        summary_df.to_csv(self.output_dir / 'summary.csv', index=False)
        
        # Generate LaTeX tables
        self._generate_latex_tables(summary_df)
        
        # Statistical comparisons
        self._generate_statistical_analysis(summary_df)
        
        # Print summary
        print("\n" + "="*70)
        print("SUMMARY TABLE")
        print("="*70)
        print(summary_df.to_string(index=False))
    
    def _generate_latex_tables(
        self,
        summary_df: pd.DataFrame
    ) -> None:
        """Generate LaTeX tables for thesis."""
        
        # Main results table
        latex_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Integrated Extension Experiment Results}",
            r"\label{tab:integrated_experiments}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Experiment} & \textbf{Category} & \textbf{Capital} & \textbf{Gini} & \textbf{Technology} & \textbf{Innovation} & \textbf{HHI} \\\\",
            r"\midrule",
        ]
        
        for _, row in summary_df.iterrows():
            exp_name = row['experiment'].replace('_', ' ').title()
            category = row['category'].replace('_', ' ').title()
            latex_row = (
                f"{exp_name} & "
                f"{category} & "
                f"{row['mean_capital']:.1f} & "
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
        
        # GPT discovery table
        gpt_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{GPT Discovery and Singularity Rates}",
            r"\label{tab:gpt_discovery}",
            r"\begin{tabular}{lcc}",
            r"\toprule",
            r"\textbf{Experiment} & \textbf{GPT Rate} & \textbf{Singularity Rate} \\\\",
            r"\midrule",
        ]
        
        for _, row in summary_df.iterrows():
            exp_name = row['experiment'].replace('_', ' ').title()
            gpt_row = (
                f"{exp_name} & "
                f"{row['gpt_discovery_rate']*100:.1f}\\% & "
                f"{row['singularity_rate']*100:.1f}\\% \\\\"
            )
            gpt_lines.append(gpt_row)
        
        gpt_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])
        
        with open(self.output_dir / 'gpt_discovery_table.tex', 'w') as f:
            f.write('\n'.join(gpt_lines))
        
        print(f"LaTeX tables saved to: {self.output_dir}/")
    
    def _generate_statistical_analysis(
        self,
        summary_df: pd.DataFrame
    ) -> None:
        """Generate statistical comparison analysis."""
        
        analysis = {
            'policy_effect': None,
            'innovation_effect': None,
            'market_effect': None,
        }
        
        # Policy effect: R&D subsidy comparison
        policy_exps = [r for r in summary_df['experiment'] if 'policy_rnd' in r]
        if len(policy_exps) >= 2:
            policy_data = summary_df[summary_df['experiment'].isin(policy_exps)]
            analysis['policy_effect'] = {
                'experiments': policy_exps,
                'capital_effect': policy_data['mean_capital'].max() - policy_data['mean_capital'].min(),
                'technology_effect': policy_data['mean_technology'].max() - policy_data['mean_technology'].min(),
            }
        
        # Innovation effect: Different regimes
        innov_exps = [r for r in summary_df['experiment'] if r.startswith('innov_')]
        if len(innov_exps) >= 2:
            innov_data = summary_df[summary_df['experiment'].isin(innov_exps)]
            analysis['innovation_effect'] = {
                'experiments': innov_exps,
                'capital_range': float(innov_data['mean_capital'].max() - innov_data['mean_capital'].min()),
                'technology_range': float(innov_data['mean_technology'].max() - innov_data['mean_technology'].min()),
            }
        
        # Market effect: Different structures
        market_exps = [r for r in summary_df['experiment'] if r.startswith('market_')]
        if len(market_exps) >= 2:
            market_data = summary_df[summary_df['experiment'].isin(market_exps)]
            analysis['market_effect'] = {
                'experiments': market_exps,
                'hhi_range': float(market_data['mean_hhi'].max() - market_data['mean_hhi'].min()),
            }
        
        # Save analysis
        with open(self.output_dir / 'statistical_analysis.json', 'w') as f:
            json.dump(analysis, f, indent=2)
        
        print(f"Statistical analysis saved to: {self.output_dir / 'statistical_analysis.json'}")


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
        '--full',
        action='store_true',
        help='Full mode: all trials and ticks (default: quick mode)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/integrated_experiments',
        help='Output directory'
    )
    parser.add_argument(
        '--experiments',
        nargs='+',
        default=None,
        help='Specific experiments to run (default: all)'
    )
    
    args = parser.parse_args()
    
    # Create runner
    runner = IntegratedExperimentRunner(
        output_dir=args.output,
        full_mode=args.full,
    )
    
    # Run experiments
    runner.run_all_experiments(args.experiments)
    
    print(f"\nResults exported to: {runner.output_dir.absolute()}")
    print(f"LaTeX tables: {runner.output_dir / 'results_table.tex'}")


if __name__ == '__main__':
    main()
