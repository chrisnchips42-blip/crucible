#!/usr/bin/env python3
"""
CRUCIBLE Geopolitical Experiment Suite

Runs full geopolitical simulation experiments across multiple scenarios
with comprehensive metrics, exports, and visualization.

Features:
- Faction template system
- Scenario loader
- Narrative engine
- Policy shock system (if scenario specifies)
- ImmutableConfig for reproducibility
- Fixed random seed range: 42-71 (30 trials per scenario)
- Multiple export formats: JSON, CSV, Parquet, LaTeX
- Automated figure generation

Usage:
    python experiments/run_geopolitical_suite.py [--scenarios SCENARIOS] [--quick]

Author: CRUCIBLE Project
Date: 2026-03-02
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import json
import warnings

# Suppress deprecation warnings for cleaner output
warnings.filterwarnings('ignore', category=DeprecationWarning)

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy import stats

# CRUCIBLE imports
from crucible.config.config_new import ImmutableConfig
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner
from crucible.extensions.geopolitical import (
    GeopoliticalModel,
    GeopoliticalConfig,
    GeopoliticalDimension,
)
from crucible.scenarios.scenario_loader import ScenarioLoader, ScenarioConfig
from crucible.data.faction_loader import FactionTemplateLoader
from crucible.analysis.analyzer import Analyzer
from crucible.analysis.export import ExportManager
from crucible.analysis.visualization import Visualization

# Optional imports for advanced features
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib/seaborn not available. Some figures will be skipped.")

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False


# =============================================================================
# SCENARIO DEFINITIONS
# =============================================================================

@dataclass
class GeopoliticalScenario:
    """Definition of a geopolitical scenario."""
    name: str
    description: str
    network_type: str  # barabasi_albert, watts_strogatz
    network_params: Dict[str, Any]
    faction_templates: List[str]
    config_overrides: Dict[str, Any] = field(default_factory=dict)
    policy_shocks: Optional[List[Dict[str, Any]]] = None
    n_ticks: int = 2000
    n_trials: int = 30


# Define the five required scenarios
GEOPOLITICAL_SCENARIOS = {
    'baseline_geopolitical': GeopoliticalScenario(
        name='baseline_geopolitical',
        description='Baseline geopolitical simulation with balanced parameters',
        network_type='barabasi_albert',
        network_params={'m': 2},
        faction_templates=[
            'united_states', 'china', 'russia', 'european_union',
            'japan', 'india', 'brazil', 'israel'
        ],
        config_overrides={
            'ALPHA': 0.5,
            'MU': 0.1,
            'NOISE': 0.05,
        },
        n_ticks=2000,
        n_trials=30,
    ),
    
    'multi_bloc_competition': GeopoliticalScenario(
        name='multi_bloc_competition',
        description='Multi-bloc competition with distinct ideological clusters',
        network_type='watts_strogatz',
        network_params={'k': 4, 'p': 0.1},
        faction_templates=[
            'united_states', 'european_union', 'japan', 'israel',
            'china', 'russia', 'iran', 'north_korea',
            'india', 'brazil', 'ukraine', 'nato'
        ],
        config_overrides={
            'ALPHA': 0.4,
            'MU': 0.3,  # Higher contagion for bloc formation
            'NOISE': 0.02,
            'N_FACTIONS': 80,
        },
        n_ticks=2500,
        n_trials=30,
    ),
    
    'asymmetric_resource_distribution': GeopoliticalScenario(
        name='asymmetric_resource_distribution',
        description='High inequality in initial capital distribution',
        network_type='barabasi_albert',
        network_params={'m': 3},
        faction_templates=[
            'united_states', 'china', 'european_union',
            'russia', 'japan', 'india',
            'brazil', 'israel', 'iran', 'ukraine'
        ],
        config_overrides={
            'ALPHA': 0.3,  # Lower meritocracy favors capital
            'MU': 0.05,
            'NOISE': 0.0,
            'INCUMBENT_SHARE': 0.6,  # High initial inequality
        },
        n_ticks=2000,
        n_trials=30,
    ),
    
    'high_legitimacy_order': GeopoliticalScenario(
        name='high_legitimacy_order',
        description='High system legitimacy promotes stability',
        network_type='watts_strogatz',
        network_params={'k': 6, 'p': 0.05},
        faction_templates=[
            'united_states', 'european_union', 'japan', 'israel',
            'nato', 'ukraine', 'brazil', 'india'
        ],
        config_overrides={
            'ALPHA': 0.7,  # High meritocracy
            'MU': 0.02,  # Low contagion
            'NOISE': 0.01,
            'SYSTEM_LEGITIMACY': 0.8,  # High legitimacy
        },
        n_ticks=2000,
        n_trials=30,
    ),
    
    'low_legitimacy_fragmentation': GeopoliticalScenario(
        name='low_legitimacy_fragmentation',
        description='Low system legitimacy leads to fragmentation',
        network_type='barabasi_albert',
        network_params={'m': 1},  # Sparse network
        faction_templates=[
            'united_states', 'china', 'russia', 'european_union',
            'india', 'brazil', 'iran', 'north_korea',
            'ukraine', 'israel', 'nato', 'taiwan'
        ],
        config_overrides={
            'ALPHA': 0.3,
            'MU': 0.4,  # High contagion
            'NOISE': 0.1,  # High uncertainty
            'SYSTEM_LEGITIMACY': 0.2,  # Low legitimacy
        },
        n_ticks=2500,
        n_trials=30,
    ),
}


# =============================================================================
# METRICS COMPUTATION
# =============================================================================

class GeopoliticalMetricsCalculator:
    """Computes comprehensive metrics for geopolitical simulations."""
    
    def __init__(self):
        self.metrics_history: List[Dict[str, Any]] = []
    
    def compute_trial_metrics(
        self,
        model: Any,
        summary: Dict[str, Any],
        snapshots: List[Dict[str, Any]],
        scenario_name: str,
        seed: int,
        trial_num: int
    ) -> Dict[str, Any]:
        """Compute comprehensive metrics for a single trial."""
        
        metrics = {
            'scenario': scenario_name,
            'seed': seed,
            'trial': trial_num,
            'final_tick': summary.get('final_tick', len(snapshots)),
        }
        
        # Outcome classification
        metrics.update(self._classify_outcome(summary, snapshots))
        
        # Inequality metrics
        metrics.update(self._compute_inequality_metrics(snapshots))
        
        # Agenda metrics
        metrics.update(self._compute_agenda_metrics(snapshots))
        
        # System metrics
        metrics.update(self._compute_system_metrics(summary, snapshots))
        
        # Bloc/network metrics
        metrics.update(self._compute_bloc_metrics(model, snapshots))
        
        # Temporal metrics
        metrics.update(self._compute_temporal_metrics(snapshots))
        
        return metrics
    
    def _classify_outcome(
        self,
        summary: Dict[str, Any],
        snapshots: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Classify the outcome regime."""
        if not snapshots:
            return {'outcome': 'unknown'}
        
        final = snapshots[-1]
        n_factions = final.get('n_factions', 0)
        n_active = final.get('n_active_factions', n_factions)
        
        # Check for extinction
        if n_active == 0:
            return {'outcome': 'extinction', 'extinction_rate': 1.0}
        
        # Check for monoculture
        agendas = final.get('agenda_values', [])
        if len(agendas) > 1:
            agenda_std = np.std(agendas)
            if agenda_std < 0.01:
                return {'outcome': 'monoculture', 'extinction_rate': 1.0 - n_active / n_factions}
        
        # Check for convergence
        if len(agendas) > 1:
            agenda_std = np.std(agendas)
            if agenda_std < 0.1:
                return {'outcome': 'convergence', 'extinction_rate': 1.0 - n_active / n_factions}
        
        # Healthy pluralism
        return {'outcome': 'healthy_pluralism', 'extinction_rate': 1.0 - n_active / n_factions}
    
    def _compute_inequality_metrics(
        self,
        snapshots: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute inequality metrics over time."""
        if not snapshots:
            return {'final_gini': np.nan, 'mean_gini': np.nan, 'gini_std': np.nan}
        
        gini_values = []
        for snap in snapshots:
            capitals = snap.get('capital_values', [])
            if len(capitals) > 1:
                gini = self._compute_gini(capitals)
                gini_values.append(gini)
        
        if not gini_values:
            return {'final_gini': np.nan, 'mean_gini': np.nan, 'gini_std': np.nan}
        
        return {
            'final_gini': gini_values[-1],
            'mean_gini': np.mean(gini_values),
            'gini_std': np.std(gini_values),
            'max_gini': np.max(gini_values),
            'min_gini': np.min(gini_values),
        }
    
    def _compute_gini(self, values: np.ndarray) -> float:
        """Compute Gini coefficient."""
        values = np.array(sorted(values))
        n = len(values)
        if n == 0 or np.sum(values) == 0:
            return 0.0
        
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n
    
    def _compute_agenda_metrics(
        self,
        snapshots: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute agenda clustering metrics."""
        if not snapshots:
            return {'final_agenda_std': np.nan, 'mean_agenda_std': np.nan}
        
        agenda_stds = []
        for snap in snapshots:
            agendas = snap.get('agenda_values', [])
            if len(agendas) > 1:
                agenda_stds.append(np.std(agendas))
        
        if not agenda_stds:
            return {'final_agenda_std': np.nan, 'mean_agenda_std': np.nan}
        
        return {
            'final_agenda_std': agenda_stds[-1],
            'mean_agenda_std': np.mean(agenda_stds),
            'agenda_std_change': agenda_stds[-1] - agenda_stds[0] if len(agenda_stds) > 1 else 0,
        }
    
    def _compute_system_metrics(
        self,
        summary: Dict[str, Any],
        snapshots: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute system-level metrics."""
        return {
            'final_n_factions': summary.get('n_factions', 0),
            'final_n_positions': summary.get('n_positions', 0),
            'total_contests': summary.get('total_contests', 0),
            'total_movements': summary.get('total_movements', 0),
            'system_legitimacy': summary.get('system_legitimacy', np.nan),
        }
    
    def _compute_bloc_metrics(
        self,
        model: Any,
        snapshots: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute bloc formation and network modularity."""
        metrics = {
            'bloc_formation': False,
            'n_blocs': 0,
            'network_modularity': np.nan,
        }
        
        if not hasattr(model, 'positions') or not NETWORKX_AVAILABLE:
            return metrics
        
        # Build network graph
        G = nx.Graph()
        for pos_id, pos in model.positions.items():
            G.add_node(pos_id)
            # Add edges based on shared occupants or proximity
            occupants = getattr(pos, 'occupants', [])
            for occ in occupants:
                if not G.has_node(occ):
                    G.add_node(occ)
                G.add_edge(pos_id, occ)
        
        if len(G.nodes()) < 2:
            return metrics
        
        # Compute modularity using greedy community detection
        try:
            communities = nx.algorithms.community.greedy_modularity_communities(G)
            metrics['n_blocs'] = len(communities)
            metrics['bloc_formation'] = len(communities) > 1
            
            # Compute modularity score
            modularity = nx.algorithms.community.modularity(G, communities)
            metrics['network_modularity'] = modularity
        except Exception:
            pass
        
        return metrics
    
    def _compute_temporal_metrics(
        self,
        snapshots: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute temporal metrics like time to regime lock-in."""
        metrics = {
            'time_to_lock_in': np.nan,
            'lock_in_detected': False,
        }
        
        if len(snapshots) < 10:
            return metrics
        
        # Detect regime lock-in (stable agenda std for 10% of simulation)
        agenda_stds = []
        for snap in snapshots:
            agendas = snap.get('agenda_values', [])
            if len(agendas) > 1:
                agenda_stds.append(np.std(agendas))
            else:
                agenda_stds.append(np.nan)
        
        # Look for stable period
        window_size = max(10, len(agenda_stds) // 10)
        for i in range(len(agenda_stds) - window_size):
            window = agenda_stds[i:i + window_size]
            if not np.any(np.isnan(window)):
                if np.std(window) < 0.01:  # Very stable
                    metrics['time_to_lock_in'] = i
                    metrics['lock_in_detected'] = True
                    break
        
        return metrics


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

class GeopoliticalExperimentSuite:
    """Main experiment runner for geopolitical simulations."""
    
    def __init__(
        self,
        output_base: str = "data/geopolitical_results",
        figures_dir: str = "figures/geopolitical",
        quick_mode: bool = False
    ):
        self.output_base = Path(output_base)
        self.figures_dir = Path(figures_dir)
        self.quick_mode = quick_mode
        
        # Create directories
        self.output_base.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.metrics_calculator = GeopoliticalMetricsCalculator()
        self.faction_loader = FactionTemplateLoader()
        self.scenario_loader = ScenarioLoader()
        
        # Results storage
        self.all_metrics: List[Dict[str, Any]] = []
        self.all_snapshots: Dict[str, List[Dict[str, Any]]] = {}
        
    def run_scenario(
        self,
        scenario: GeopoliticalScenario,
        seeds: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """Run a single scenario across all trials."""
        
        print(f"\n{'='*60}")
        print(f"Running Scenario: {scenario.name}")
        print(f"Description: {scenario.description}")
        print(f"Trials: {scenario.n_trials}")
        print(f"Ticks: {scenario.n_ticks}")
        print(f"Network: {scenario.network_type}")
        print(f"Factions: {len(scenario.faction_templates)}")
        print(f"{'='*60}")
        
        # Adjust for quick mode
        n_ticks = scenario.n_ticks
        n_trials = scenario.n_trials
        if self.quick_mode:
            n_ticks = min(n_ticks, 500)
            n_trials = min(n_trials, 5)
            print(f"[Quick Mode] Reduced to {n_ticks} ticks, {n_trials} trials")
        
        # Generate seeds (42-71 range)
        if seeds is None:
            seeds = list(range(42, 42 + n_trials))
        
        # Create scenario output directory
        scenario_dir = self.output_base / scenario.name
        scenario_dir.mkdir(parents=True, exist_ok=True)
        
        # Run trials
        scenario_metrics = []
        scenario_snapshots = []
        
        for trial_idx, seed in enumerate(seeds):
            print(f"  Trial {trial_idx + 1}/{len(seeds)} (seed={seed})...", end=" ")
            
            try:
                metrics, snapshots = self._run_single_trial(
                    scenario=scenario,
                    seed=seed,
                    trial_num=trial_idx + 1,
                )
                
                scenario_metrics.append(metrics)
                scenario_snapshots.append(snapshots)
                
                print(f"Done (outcome={metrics['outcome']})")
                
            except Exception as e:
                print(f"FAILED: {e}")
                import traceback
                traceback.print_exc()
        
        # Aggregate results
        results = {
            'scenario': scenario.name,
            'n_trials': len(scenario_metrics),
            'n_ticks': n_ticks,
            'metrics': scenario_metrics,
            'snapshots': scenario_snapshots,
        }
        
        # Save intermediate results
        self._save_scenario_results(results, scenario_dir)
        
        # Store for aggregation
        self.all_metrics.extend(scenario_metrics)
        self.all_snapshots[scenario.name] = scenario_snapshots
        
        return results
    
    def _run_single_trial(
        self,
        scenario: GeopoliticalScenario,
        seed: int,
        trial_num: int
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Run a single trial of a scenario."""
        
        # Build configuration
        config_dict = {
            'N_TICKS': scenario.n_ticks if not self.quick_mode else 500,
            'N_FACTIONS': len(scenario.faction_templates) * 5,  # Scale factions
            'RANDOM_SEED': seed,
            'RECORD_INTERVAL': max(1, scenario.n_ticks // 100),
            'GRAPH_TYPE': scenario.network_type,
        }
        
        # Map network params to config names
        if scenario.network_type == 'barabasi_albert':
            config_dict['GRAPH_M'] = scenario.network_params.get('m', 2)
        elif scenario.network_type == 'watts_strogatz':
            config_dict['GRAPH_K'] = scenario.network_params.get('k', 4)
            config_dict['GRAPH_P'] = scenario.network_params.get('p', 0.1)
        
        # Apply config overrides
        config_dict.update(scenario.config_overrides)
        
        config = ImmutableConfig(**config_dict)
        
        # Create model
        model = Model(config, seed=seed)
        
        # Initialize factions from templates
        self._initialize_factions(model, scenario.faction_templates, seed)
        
        # Apply policy shocks if specified
        if scenario.policy_shocks:
            self._apply_policy_shocks(model, scenario.policy_shocks)
        
        # Run simulation
        summary = model.run()
        
        # Get snapshots
        snapshots = getattr(model, 'snapshot_log', [])
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_trial_metrics(
            model=model,
            summary=summary,
            snapshots=snapshots,
            scenario_name=scenario.name,
            seed=seed,
            trial_num=trial_num,
        )
        
        return metrics, snapshots
    
    def _initialize_factions(
        self,
        model: Any,
        faction_templates: List[str],
        seed: int
    ) -> None:
        """Initialize model factions from templates."""
        rng = np.random.default_rng(seed)
        
        # Clear existing factions
        model.factions.clear()
        for pos in model.positions.values():
            pos._occupants = []
        
        # Create factions from templates
        templates = self.faction_loader.get_scenario_factions(faction_templates)
        
        for i, template in enumerate(templates):
            faction_config = template.to_faction_config(scale_capital=True)
            
            from crucible.core.entities import Faction
            
            faction = Faction(
                id=i,
                agenda=faction_config['agenda'],
                capital=faction_config['capital'],
            )
            
            faction.metadata = faction_config.get('metadata', {})
            
            # Place on random position
            position_id = rng.choice(list(model.positions.keys()))
            faction.position_id = position_id
            model.positions[position_id].add_occupant(i)
            
            model.factions[i] = faction
    
    def _apply_policy_shocks(
        self,
        model: Any,
        shocks: List[Dict[str, Any]]
    ) -> None:
        """Apply policy shocks to the model."""
        # Store shocks for later application during simulation
        model._scheduled_shocks = shocks
    
    def _save_scenario_results(
        self,
        results: Dict[str, Any],
        output_dir: Path
    ) -> None:
        """Save scenario results in multiple formats."""
        
        # Save JSON
        json_path = output_dir / "results.json"
        with open(json_path, 'w') as f:
            # Convert numpy types for JSON serialization
            def convert(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.int64, np.int32)):
                    return int(obj)
                elif isinstance(obj, (np.float64, np.float32)):
                    return float(obj)
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                return obj
            
            json.dump(results, f, indent=2, default=convert)
        
        # Save metrics CSV
        metrics_df = pd.DataFrame(results['metrics'])
        metrics_df.to_csv(output_dir / "metrics.csv", index=False)
        
        # Save snapshots as Parquet
        all_snapshots = []
        for trial_idx, snapshots in enumerate(results['snapshots']):
            for snap in snapshots:
                snap_copy = snap.copy()
                snap_copy['trial'] = trial_idx
                all_snapshots.append(snap_copy)
        
        if all_snapshots:
            snapshots_df = pd.DataFrame(all_snapshots)
            snapshots_df.to_parquet(output_dir / "snapshots.parquet", index=False)
    
    def run_all_scenarios(self) -> Dict[str, Any]:
        """Run all defined scenarios."""
        
        print("\n" + "="*60)
        print("CRUCIBLE GEOPOLITICAL EXPERIMENT SUITE")
        print(f"Started: {datetime.now().isoformat()}")
        print("="*60)
        
        all_results = {}
        
        for name, scenario in GEOPOLITICAL_SCENARIOS.items():
            results = self.run_scenario(scenario)
            all_results[name] = results
        
        # Aggregate and export final results
        self._export_aggregate_results(all_results)
        
        print("\n" + "="*60)
        print("EXPERIMENT SUITE COMPLETE")
        print(f"Finished: {datetime.now().isoformat()}")
        print("="*60)
        
        return all_results
    
    def _export_aggregate_results(
        self,
        all_results: Dict[str, Any]
    ) -> None:
        """Export aggregate results across all scenarios."""
        
        # Create aggregate metrics DataFrame
        metrics_df = pd.DataFrame(self.all_metrics)
        
        # Save aggregate CSV
        aggregate_dir = self.output_base / "aggregate"
        aggregate_dir.mkdir(parents=True, exist_ok=True)
        
        metrics_df.to_csv(aggregate_dir / "all_metrics.csv", index=False)
        
        # Generate summary statistics
        summary_stats = self._compute_summary_statistics(metrics_df)
        
        # Save summary JSON
        with open(aggregate_dir / "summary.json", 'w') as f:
            json.dump(summary_stats, f, indent=2, default=str)
        
        # Generate LaTeX table
        self._generate_latex_table(metrics_df, aggregate_dir / "results_table.tex")
        
        print(f"\nAggregate results saved to: {aggregate_dir}")
    
    def _compute_summary_statistics(
        self,
        metrics_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Compute summary statistics across all scenarios."""
        
        summary = {}
        
        for scenario in metrics_df['scenario'].unique():
            scenario_data = metrics_df[metrics_df['scenario'] == scenario]
            
            # Outcome distribution
            outcome_counts = scenario_data['outcome'].value_counts().to_dict()
            outcome_dist = {k: v / len(scenario_data) for k, v in outcome_counts.items()}
            
            # Mean metrics
            mean_metrics = {
                'mean_final_gini': scenario_data['final_gini'].mean(),
                'mean_agenda_std': scenario_data['final_agenda_std'].mean(),
                'mean_system_legitimacy': scenario_data.get('system_legitimacy', pd.Series([np.nan])).mean(),
                'mean_time_to_lock_in': scenario_data['time_to_lock_in'].mean(),
                'monoculture_rate': outcome_dist.get('monoculture', 0),
                'extinction_rate': outcome_dist.get('extinction', 0),
                'bloc_formation_rate': scenario_data['bloc_formation'].mean(),
                'mean_network_modularity': scenario_data['network_modularity'].mean(),
            }
            
            summary[scenario] = {
                'n_trials': len(scenario_data),
                'outcome_distribution': outcome_dist,
                'mean_metrics': mean_metrics,
            }
        
        return summary
    
    def _generate_latex_table(
        self,
        metrics_df: pd.DataFrame,
        output_path: Path
    ) -> None:
        """Generate LaTeX table of results."""
        
        summary_stats = self._compute_summary_statistics(metrics_df)
        
        latex_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Geopolitical Scenario Results Summary}",
            r"\label{tab:geopolitical_results}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Scenario} & \textbf{Trials} & \textbf{Mean Gini} & \textbf{Mean Agenda Std} & \textbf{Monoculture (\%)} & \textbf{Extinction (\%)} & \textbf{Bloc Rate} \\",
            r"\midrule",
        ]
        
        for scenario, stats in summary_stats.items():
            mm = stats['mean_metrics']
            od = stats['outcome_distribution']
            
            row = (
                f"{scenario.replace('_', ' ').title()} & "
                f"{stats['n_trials']} & "
                f"{mm['mean_final_gini']:.3f} & "
                f"{mm['mean_agenda_std']:.3f} & "
                f"{od.get('monoculture', 0)*100:.1f} & "
                f"{od.get('extinction', 0)*100:.1f} & "
                f"{mm['bloc_formation_rate']:.2f} \\"
            )
            latex_lines.append(row)
        
        latex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])
        
        with open(output_path, 'w') as f:
            f.write('\n'.join(latex_lines))
        
        print(f"LaTeX table saved to: {output_path}")


# =============================================================================
# VISUALIZATION
# =============================================================================

class GeopoliticalVisualizer:
    """Generate figures for geopolitical experiments."""
    
    def __init__(self, figures_dir: str = "figures/geopolitical"):
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        if MATPLOTLIB_AVAILABLE:
            plt.style.use('seaborn-v0_8-whitegrid')
    
    def generate_all_figures(
        self,
        metrics_df: pd.DataFrame,
        snapshots_dict: Dict[str, List[List[Dict[str, Any]]]]
    ) -> List[Path]:
        """Generate all standard figures."""
        
        if not MATPLOTLIB_AVAILABLE:
            print("matplotlib not available. Skipping figure generation.")
            return []
        
        figures = []
        
        # 1. Outcome distribution bar chart
        fig_path = self.plot_outcome_distribution(metrics_df)
        if fig_path:
            figures.append(fig_path)
        
        # 2. Gini over time
        fig_path = self.plot_gini_over_time(snapshots_dict)
        if fig_path:
            figures.append(fig_path)
        
        # 3. Agenda clustering evolution
        fig_path = self.plot_agenda_clustering(snapshots_dict)
        if fig_path:
            figures.append(fig_path)
        
        # 4. Phase diagram
        fig_path = self.plot_phase_diagram(metrics_df)
        if fig_path:
            figures.append(fig_path)
        
        # 5. Summary metrics comparison
        fig_path = self.plot_summary_comparison(metrics_df)
        if fig_path:
            figures.append(fig_path)
        
        return figures
    
    def plot_outcome_distribution(
        self,
        metrics_df: pd.DataFrame
    ) -> Optional[Path]:
        """Plot outcome distribution bar chart."""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Pivot for grouped bar chart
        outcome_pivot = metrics_df.groupby(['scenario', 'outcome']).size().unstack(fill_value=0)
        outcome_pivot = outcome_pivot.div(outcome_pivot.sum(axis=1), axis=0)
        
        outcome_pivot.plot(kind='bar', ax=ax, colormap='Set2')
        
        ax.set_xlabel('Scenario')
        ax.set_ylabel('Proportion')
        ax.set_title('Outcome Distribution by Scenario')
        ax.legend(title='Outcome', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "outcome_distribution.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {fig_path}")
        return fig_path
    
    def plot_gini_over_time(
        self,
        snapshots_dict: Dict[str, List[List[Dict[str, Any]]]]
    ) -> Optional[Path]:
        """Plot Gini coefficient over time."""
        
        if not snapshots_dict:
            print("No snapshot data available for Gini plot")
            return None
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(snapshots_dict)))
        
        for idx, (scenario, trials) in enumerate(snapshots_dict.items()):
            # Filter out empty trials
            valid_trials = [t for t in trials if t and len(t) > 0]
            if not valid_trials:
                continue
                
            # Aggregate Gini over time
            max_ticks = max(len(t) for t in valid_trials)
            gini_by_tick = [[] for _ in range(max_ticks)]
            
            for trial in valid_trials:
                for tick, snap in enumerate(trial):
                    capitals = snap.get('capital_values', [])
                    if len(capitals) > 1:
                        gini = self._compute_gini(capitals)
                        gini_by_tick[tick].append(gini)
            
            # Compute mean and std
            ticks = range(len(gini_by_tick))
            means = [np.mean(g) if g else np.nan for g in gini_by_tick]
            stds = [np.std(g) if g else 0 for g in gini_by_tick]
            
            ax.plot(ticks, means, label=scenario.replace('_', ' ').title(), color=colors[idx])
            ax.fill_between(ticks, 
                           np.array(means) - np.array(stds),
                           np.array(means) + np.array(stds),
                           alpha=0.2, color=colors[idx])
        
        ax.set_xlabel('Tick')
        ax.set_ylabel('Gini Coefficient')
        ax.set_title('Inequality Over Time (Mean ± Std)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "gini_over_time.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {fig_path}")
        return fig_path
    
    def plot_agenda_clustering(
        self,
        snapshots_dict: Dict[str, List[List[Dict[str, Any]]]]
    ) -> Optional[Path]:
        """Plot agenda standard deviation over time."""
        
        if not snapshots_dict:
            print("No snapshot data available for agenda clustering plot")
            return None
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(snapshots_dict)))
        
        for idx, (scenario, trials) in enumerate(snapshots_dict.items()):
            # Filter out empty trials
            valid_trials = [t for t in trials if t and len(t) > 0]
            if not valid_trials:
                continue
                
            # Aggregate agenda std over time
            max_ticks = max(len(t) for t in valid_trials)
            std_by_tick = [[] for _ in range(max_ticks)]
            
            for trial in valid_trials:
                for tick, snap in enumerate(trial):
                    agendas = snap.get('agenda_values', [])
                    if len(agendas) > 1:
                        std_by_tick[tick].append(np.std(agendas))
            
            # Compute mean
            ticks = range(len(std_by_tick))
            means = [np.mean(s) if s else np.nan for s in std_by_tick]
            
            ax.plot(ticks, means, label=scenario.replace('_', ' ').title(), color=colors[idx])
        
        ax.set_xlabel('Tick')
        ax.set_ylabel('Agenda Standard Deviation')
        ax.set_title('Agenda Clustering Evolution')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "agenda_clustering.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {fig_path}")
        return fig_path
    
    def plot_phase_diagram(
        self,
        metrics_df: pd.DataFrame
    ) -> Optional[Path]:
        """Plot phase diagram (ALPHA × MU)."""
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Map outcomes to colors
        outcome_colors = {
            'healthy_pluralism': 'green',
            'convergence': 'blue',
            'monoculture': 'orange',
            'extinction': 'red',
            'unknown': 'gray',
        }
        
        # Scatter plot with outcome colors
        for outcome, color in outcome_colors.items():
            subset = metrics_df[metrics_df['outcome'] == outcome]
            if len(subset) > 0:
                ax.scatter(
                    subset.get('ALPHA', pd.Series([0.5] * len(subset))),
                    subset.get('MU', pd.Series([0.1] * len(subset))),
                    c=color,
                    label=outcome.replace('_', ' ').title(),
                    alpha=0.6,
                    s=50
                )
        
        ax.set_xlabel('ALPHA (Merit Weight)')
        ax.set_ylabel('MU (Contagion Probability)')
        ax.set_title('Phase Diagram: ALPHA × MU')
        ax.legend()
        
        plt.tight_layout()
        
        fig_path = self.figures_dir / "phase_diagram.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {fig_path}")
        return fig_path
    
    def plot_summary_comparison(
        self,
        metrics_df: pd.DataFrame
    ) -> Optional[Path]:
        """Plot summary metrics comparison."""
        
        if metrics_df.empty or 'scenario' not in metrics_df.columns:
            print("No data available for summary comparison plot")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Aggregate by scenario with available columns
        agg_cols = {}
        if 'final_gini' in metrics_df.columns:
            agg_cols['final_gini'] = 'mean'
        if 'final_agenda_std' in metrics_df.columns:
            agg_cols['final_agenda_std'] = 'mean'
        if 'extinction_rate' in metrics_df.columns:
            agg_cols['extinction_rate'] = 'mean'
        if 'bloc_formation' in metrics_df.columns:
            agg_cols['bloc_formation'] = 'mean'
        
        if not agg_cols:
            print("No valid metrics for summary comparison")
            return None
        
        agg = metrics_df.groupby('scenario').agg(agg_cols).reset_index()
        
        scenarios = agg['scenario'].apply(lambda x: x.replace('_', ' ').title())
        
        # Gini comparison
        if 'final_gini' in agg.columns:
            axes[0, 0].bar(scenarios, agg['final_gini'], color='steelblue')
            axes[0, 0].set_ylabel('Mean Final Gini')
        axes[0, 0].set_title('Inequality Comparison')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Agenda std comparison
        if 'final_agenda_std' in agg.columns:
            axes[0, 1].bar(scenarios, agg['final_agenda_std'], color='coral')
            axes[0, 1].set_ylabel('Mean Final Agenda Std')
        axes[0, 1].set_title('Ideological Diversity')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Extinction rate
        if 'extinction_rate' in agg.columns:
            axes[1, 0].bar(scenarios, agg['extinction_rate'], color='crimson')
            axes[1, 0].set_ylabel('Mean Extinction Rate')
        else:
            axes[1, 0].text(0.5, 0.5, 'N/A', ha='center', va='center')
        axes[1, 0].set_title('Faction Extinction')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Bloc formation
        if 'bloc_formation' in agg.columns:
            axes[1, 1].bar(scenarios, agg['bloc_formation'], color='forestgreen')
            axes[1, 1].set_ylabel('Bloc Formation Rate')
        else:
            axes[1, 1].text(0.5, 0.5, 'N/A', ha='center', va='center')
        axes[1, 1].set_title('Network Clustering')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.suptitle('Summary Metrics by Scenario', fontsize=14)
        plt.tight_layout()
        
        fig_path = self.figures_dir / "summary_comparison.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {fig_path}")
        return fig_path
    
    def _compute_gini(self, values: np.ndarray) -> float:
        """Compute Gini coefficient."""
        values = np.array(sorted(values))
        n = len(values)
        if n == 0 or np.sum(values) == 0:
            return 0.0
        
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='CRUCIBLE Geopolitical Experiment Suite'
    )
    parser.add_argument(
        '--scenarios',
        nargs='+',
        choices=list(GEOPOLITICAL_SCENARIOS.keys()),
        default=None,
        help='Specific scenarios to run (default: all)'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick mode: fewer trials and ticks for testing'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/geopolitical_results',
        help='Output directory'
    )
    parser.add_argument(
        '--figures',
        type=str,
        default='figures/geopolitical',
        help='Figures directory'
    )
    
    args = parser.parse_args()
    
    # Create experiment suite
    suite = GeopoliticalExperimentSuite(
        output_base=args.output,
        figures_dir=args.figures,
        quick_mode=args.quick,
    )
    
    # Filter scenarios if specified
    if args.scenarios:
        scenarios_to_run = {
            k: v for k, v in GEOPOLITICAL_SCENARIOS.items()
            if k in args.scenarios
        }
    else:
        scenarios_to_run = GEOPOLITICAL_SCENARIOS
    
    # Run experiments
    all_results = {}
    for name, scenario in scenarios_to_run.items():
        results = suite.run_scenario(scenario)
        all_results[name] = results
    
    # Generate figures
    print("\nGenerating figures...")
    metrics_df = pd.DataFrame(suite.all_metrics)
    visualizer = GeopoliticalVisualizer(suite.figures_dir)
    figures = visualizer.generate_all_figures(metrics_df, suite.all_snapshots)
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    
    summary_stats = suite._compute_summary_statistics(metrics_df)
    
    print(f"{'Scenario':<35} {'Trials':>8} {'Gini':>8} {'Agenda σ':>10} {'Mono %':>8} {'Ext %':>8}")
    print("-"*77)
    
    for scenario, stats in summary_stats.items():
        mm = stats['mean_metrics']
        od = stats['outcome_distribution']
        print(
            f"{scenario:<35} "
            f"{stats['n_trials']:>8} "
            f"{mm['mean_final_gini']:>8.3f} "
            f"{mm['mean_agenda_std']:>10.3f} "
            f"{od.get('monoculture', 0)*100:>8.1f} "
            f"{od.get('extinction', 0)*100:>8.1f}"
        )
    
    print("="*60)
    print(f"\nResults exported to: {suite.output_base.absolute()}")
    print(f"Figures saved to: {suite.figures_dir.absolute()}")
    print(f"LaTeX table: {suite.output_base / 'aggregate' / 'results_table.tex'}")
    
    return all_results


if __name__ == '__main__':
    main()
