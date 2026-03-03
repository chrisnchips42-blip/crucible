#!/usr/bin/env python3
"""
CRUCIBLE: Comprehensive Experiment Suite

Runs a wide variety of meaningful tests across the parameter space
and produces a detailed report on all runs.

This script executes the full experimental roadmap:
1. MU-RHO_0-ALPHA phase space mapping
2. Drift and noise interactions
3. Movement and graph sensitivity
4. Contagion vs capital dominance
5. Optimal noise detection
6. Meritocratic selection baseline
"""

import sys
import json
import time
from pathlib import Path
from datetime import datetime
from itertools import product
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from crucible.config.config import Config
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner
from crucible.experiments.sweep import ParameterSweep, create_param_grid
from crucible.analysis.analyzer import Analyzer, analyze_experiment


# ============================================================================
# EXPERIMENT DEFINITIONS
# ============================================================================

class ExperimentSuite:
    """
    Comprehensive experiment suite for CRUCIBLE.
    
    Runs all hypothesis tests and produces aggregated report.
    """
    
    def __init__(self, output_dir: str = "data/experiments", 
                 n_trials: int = 30,
                 quick_mode: bool = False):
        """
        Initialize experiment suite.
        
        Args:
            output_dir: Base directory for all outputs
            n_trials: Number of trials per condition
            quick_mode: If True, run fewer trials for testing
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.n_trials = n_trials if not quick_mode else 5
        self.quick_mode = quick_mode
        
        self.results = {}
        self.analyzer = Analyzer(confidence_level=0.99)
        
        print(f"=== CRUCIBLE Experiment Suite ===")
        print(f"  Output directory: {self.output_dir}")
        print(f"  Trials per condition: {self.n_trials}")
        print(f"  Quick mode: {self.quick_mode}")
        print()
    
    def run_all(self) -> dict:
        """Run all experiments and return aggregated results."""
        start_time = time.time()
        
        # Run each experiment category
        self.run_meric_baseline()
        self.run_contagion_phase_space()
        self.run_drift_interactions()
        self.run_noise_optimization()
        self.run_graph_sensitivity()
        self.run_incumbent_entrenchment()
        
        # Generate report
        elapsed = time.time() - start_time
        report = self.generate_report(elapsed)
        
        # Save report
        self._save_report(report)
        
        return report
    
    def run_meric_baseline(self):
        """
        Experiment 1: Pure Meritocratic Baseline
        
        Hypothesis: With ALPHA=1.0 (pure fit) and MU=0 (no contagion),
        selection is purely meritocratic and no entrenchment occurs.
        """
        print("\n" + "="*60)
        print("EXPERIMENT 1: Pure Meritocratic Baseline")
        print("="*60)
        
        cfg = Config(
            ALPHA=1.0,
            MU=0.0,
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )
        
        runner = ExperimentRunner(cfg, str(self.output_dir / "merit_baseline"))
        results = runner.run_multiple(n_trials=self.n_trials, verbose=True)
        
        self.results['merit_baseline'] = {
            'config': cfg.to_dict(),
            'results': results,
            'analysis': analyze_experiment(results),
        }
        
        # Summary
        outcomes = [r['outcome'] for r in results if 'error' not in r]
        print(f"\n  Outcome distribution: {self._count_outcomes(outcomes)}")
    
    def run_contagion_phase_space(self):
        """
        Experiment 2: Contagion Phase Space
        
        Hypothesis: There exists MU* above which monoculture is the
        unique absorbing state.
        """
        print("\n" + "="*60)
        print("EXPERIMENT 2: Contagion Phase Space (MU x ALPHA)")
        print("="*60)
        
        cfg = Config(
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )
        
        sweep = ParameterSweep(cfg, str(self.output_dir / "contagion_phase"))
        
        param_grid = {
            'MU': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            'ALPHA': [0.0, 0.25, 0.5, 0.75, 1.0],
        }
        
        if self.quick_mode:
            param_grid = {'MU': [0.0, 0.5, 1.0], 'ALPHA': [0.0, 0.5, 1.0]}
        
        results = sweep.parallel_grid_sweep(
            param_grid=param_grid,
            n_trials=self.n_trials,
            n_workers=4,
            verbose=True
        )
        
        self.results['contagion_phase'] = {
            'param_grid': param_grid,
            'results': results,
            'phase_diagram': self.analyzer.phase_diagram(results, 'MU', 'ALPHA'),
        }
        
        # Detect phase transition
        transition = self.analyzer.detect_phase_transition(results, 'MU', 'final_mean_fit')
        self.results['contagion_phase']['transition'] = transition
        
        print(f"\n  Detected transition at MU ≈ {transition['transition_point']:.2f}" if transition else "")
    
    def run_drift_interactions(self):
        """
        Experiment 3: Environmental Drift Interactions
        
        Hypothesis: High drift rate neutralizes capital or contagion advantages.
        """
        print("\n" + "="*60)
        print("EXPERIMENT 3: Environmental Drift Interactions")
        print("="*60)
        
        cfg = Config(
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )
        
        sweep = ParameterSweep(cfg, str(self.output_dir / "drift_interactions"))
        
        param_grid = {
            'REQ_DRIFT_VAR': [0.0, 0.0001, 0.001, 0.01],
            'MU': [0.0, 0.5, 1.0],
        }
        
        if self.quick_mode:
            param_grid = {'REQ_DRIFT_VAR': [0.0, 0.001], 'MU': [0.0, 1.0]}
        
        results = sweep.parallel_grid_sweep(
            param_grid=param_grid,
            n_trials=self.n_trials,
            n_workers=4,
            verbose=True
        )
        
        self.results['drift_interactions'] = {
            'param_grid': param_grid,
            'results': results,
        }
        
        # Analyze drift effect
        drift_analysis = self._analyze_drift_effect(results)
        self.results['drift_interactions']['analysis'] = drift_analysis
        
        print(f"\n  Drift analysis complete")
    
    def run_noise_optimization(self):
        """
        Experiment 4: Optimal Perceptual Noise
        
        Hypothesis: There exists σ* > 0 that maximizes fit and survival.
        """
        print("\n" + "="*60)
        print("EXPERIMENT 4: Optimal Perceptual Noise")
        print("="*60)
        
        cfg = Config(
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
            MU=0.2,
        )
        
        sweep = ParameterSweep(cfg, str(self.output_dir / "noise_optimization"))
        
        param_grid = {
            'NOISE': [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2],
            'ALPHA': [0.3, 0.5, 0.7],
        }
        
        if self.quick_mode:
            param_grid = {'NOISE': [0.0, 0.05, 0.1, 0.2], 'ALPHA': [0.5]}
        
        results = sweep.parallel_grid_sweep(
            param_grid=param_grid,
            n_trials=self.n_trials,
            n_workers=4,
            verbose=True
        )
        
        self.results['noise_optimization'] = {
            'param_grid': param_grid,
            'results': results,
        }
        
        # Find optimal noise
        optimal = self._find_optimal_noise(results)
        self.results['noise_optimization']['optimal'] = optimal
        
        print(f"\n  Optimal noise: σ* ≈ {optimal['noise']:.3f}")
        print(f"  Mean fit at optimum: {optimal['mean_fit']:.4f}")
    
    def run_graph_sensitivity(self):
        """
        Experiment 5: Graph Topology Sensitivity
        
        Test robustness across different network structures.
        """
        print("\n" + "="*60)
        print("EXPERIMENT 5: Graph Topology Sensitivity")
        print("="*60)
        
        base_cfg = Config(
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
            MU=0.3,
            ALPHA=0.5,
        )
        
        graph_results = {}
        
        for graph_type in ['barabasi_albert', 'watts_strogatz', 'erdos_renyi']:
            print(f"\n  Testing {graph_type}...")
            
            cfg = Config(
                **{**base_cfg.to_dict(), 'GRAPH_TYPE': graph_type}
            )
            
            runner = ExperimentRunner(cfg, str(self.output_dir / f"graph_{graph_type}"))
            results = runner.run_multiple(n_trials=self.n_trials, verbose=True)
            
            graph_results[graph_type] = {
                'config': cfg.to_dict(),
                'results': results,
                'analysis': analyze_experiment(results),
            }
        
        self.results['graph_sensitivity'] = graph_results
        
        # Compare outcomes
        print(f"\n  Graph comparison complete")
    
    def run_incumbent_entrenchment(self):
        """
        Experiment 6: Incumbent Entrenchment
        
        Hypothesis: Below critical ALPHA threshold, capital compounds irreversibly.
        """
        print("\n" + "="*60)
        print("EXPERIMENT 6: Incumbent Entrenchment")
        print("="*60)
        
        cfg = Config(
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
            INIT_MODE='adversarial',
            INCUMBENT_SHARE=0.7,
            INCUMBENT_SIZE=10,
            INCUMBENT_AGENDA=0.85,
        )
        
        sweep = ParameterSweep(cfg, str(self.output_dir / "incumbent_entrenchment"))
        
        param_grid = {
            'ALPHA': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0],
            'MU': [0.0, 0.3, 0.6],
        }
        
        if self.quick_mode:
            param_grid = {'ALPHA': [0.0, 0.5, 1.0], 'MU': [0.0, 0.6]}
        
        results = sweep.parallel_grid_sweep(
            param_grid=param_grid,
            n_trials=self.n_trials,
            n_workers=4,
            verbose=True
        )
        
        self.results['incumbent_entrenchment'] = {
            'param_grid': param_grid,
            'results': results,
        }
        
        # Find critical ALPHA
        critical = self._find_critical_alpha(results)
        self.results['incumbent_entrenchment']['critical_alpha'] = critical
        
        if critical:
            print(f"\n  Critical ALPHA threshold: α_c ≈ {critical:.2f}")
    
    def _count_outcomes(self, outcomes: list) -> dict:
        """Count outcome frequencies."""
        return {o: outcomes.count(o) / len(outcomes) for o in set(outcomes)}
    
    def _analyze_drift_effect(self, results: list) -> dict:
        """Analyze how drift affects outcomes."""
        high_drift = [r for r in results if r.get('sweep_params', {}).get('REQ_DRIFT_VAR', 0) >= 0.001]
        low_drift = [r for r in results if r.get('sweep_params', {}).get('REQ_DRIFT_VAR', 0) < 0.001]
        
        if not high_drift or not low_drift:
            return {}
        
        high_fit = np.mean([r.get('final_mean_fit', 0) for r in high_drift if 'error' not in r])
        low_fit = np.mean([r.get('final_mean_fit', 0) for r in low_drift if 'error' not in r])
        
        high_active = np.mean([r.get('final_active', 0) for r in high_drift if 'error' not in r])
        low_active = np.mean([r.get('final_active', 0) for r in low_drift if 'error' not in r])
        
        return {
            'high_drift_mean_fit': high_fit,
            'low_drift_mean_fit': low_fit,
            'high_drift_active': high_active,
            'low_drift_active': low_active,
            'drift_improves_fit': high_fit > low_fit,
            'drift_improves_survival': high_active > low_active,
        }
    
    def _find_optimal_noise(self, results: list) -> dict:
        """Find noise level that maximizes mean fit."""
        noise_groups = {}
        
        for r in results:
            if 'error' in r:
                continue
            noise = r.get('sweep_params', {}).get('NOISE', 0)
            if noise not in noise_groups:
                noise_groups[noise] = []
            noise_groups[noise].append(r.get('final_mean_fit', 0))
        
        best_noise = 0
        best_fit = 0
        
        for noise, fits in noise_groups.items():
            mean_fit = np.mean(fits)
            if mean_fit > best_fit:
                best_fit = mean_fit
                best_noise = noise
        
        return {
            'noise': best_noise,
            'mean_fit': best_fit,
            'all_values': {k: np.mean(v) for k, v in noise_groups.items()},
        }
    
    def _find_critical_alpha(self, results: list) -> float:
        """Find ALPHA threshold where entrenchment breaks down."""
        alpha_groups = {}
        
        for r in results:
            if 'error' in r:
                continue
            alpha = r.get('sweep_params', {}).get('ALPHA', 0.5)
            outcome = r.get('outcome', 'unknown')
            
            if alpha not in alpha_groups:
                alpha_groups[alpha] = {'capture': 0, 'total': 0}
            
            alpha_groups[alpha]['total'] += 1
            if outcome in ['monoculture', 'convergence']:
                # Check if it's incumbent capture (high capital concentration)
                if r.get('final_gini', 0) > 0.5:
                    alpha_groups[alpha]['capture'] += 1
        
        # Find where capture rate drops below 50%
        sorted_alphas = sorted(alpha_groups.keys())
        
        for alpha in sorted_alphas:
            group = alpha_groups[alpha]
            capture_rate = group['capture'] / group['total'] if group['total'] > 0 else 0
            if capture_rate < 0.5:
                return alpha
        
        return sorted_alphas[-1] if sorted_alphas else 0.5
    
    def generate_report(self, elapsed_time: float) -> dict:
        """Generate comprehensive report."""
        report = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'elapsed_seconds': elapsed_time,
                'n_trials_per_condition': self.n_trials,
                'quick_mode': self.quick_mode,
            },
            'experiments': {},
            'summary': {},
        }
        
        # Summarize each experiment
        for name, data in self.results.items():
            if name == 'merit_baseline':
                report['experiments'][name] = {
                    'description': 'Pure meritocratic baseline (ALPHA=1, MU=0)',
                    'outcome_distribution': data['analysis'].get('outcome_distribution', {}),
                    'metric_statistics': data['analysis'].get('metric_statistics', {}),
                }
            
            elif name == 'contagion_phase':
                report['experiments'][name] = {
                    'description': 'MU-ALPHA phase space mapping',
                    'param_grid': data['param_grid'],
                    'transition_point': data.get('transition'),
                    'phase_diagram_available': True,
                }
            
            elif name == 'drift_interactions':
                report['experiments'][name] = {
                    'description': 'Environmental drift interactions',
                    'analysis': data.get('analysis', {}),
                }
            
            elif name == 'noise_optimization':
                report['experiments'][name] = {
                    'description': 'Optimal perceptual noise detection',
                    'optimal': data.get('optimal'),
                }
            
            elif name == 'graph_sensitivity':
                report['experiments'][name] = {
                    'description': 'Graph topology sensitivity',
                    'graph_types_tested': list(data.keys()),
                }
            
            elif name == 'incumbent_entrenchment':
                report['experiments'][name] = {
                    'description': 'Incumbent entrenchment and critical ALPHA',
                    'critical_alpha': data.get('critical_alpha'),
                }
        
        # Overall summary
        report['summary'] = self._generate_summary()
        
        return report
    
    def _generate_summary(self) -> dict:
        """Generate overall summary of findings."""
        summary = {
            'hypotheses_tested': [],
            'key_findings': [],
        }
        
        # Hypothesis 1: Merit prevents entrenchment
        if 'merit_baseline' in self.results:
            data = self.results['merit_baseline']
            outcomes = data['analysis'].get('outcome_distribution', {})
            healthy_rate = outcomes.get('healthy', 0) + outcomes.get('convergence', 0)
            
            summary['hypotheses_tested'].append({
                'hypothesis': 'Pure merit (ALPHA=1) prevents entrenchment',
                'supported': healthy_rate > 0.5,
                'evidence': f"Healthy/convergence rate: {healthy_rate:.2%}",
            })
        
        # Hypothesis 2: Contagion produces monoculture
        if 'contagion_phase' in self.results:
            data = self.results['contagion_phase']
            transition = data.get('transition')
            
            summary['hypotheses_tested'].append({
                'hypothesis': 'High contagion (MU) produces monoculture',
                'supported': transition is not None,
                'evidence': f"Phase transition at MU ≈ {transition['transition_point']:.2f}" if transition else "No clear transition detected",
            })
        
        # Hypothesis 3: Drift neutralizes advantages
        if 'drift_interactions' in self.results:
            data = self.results['drift_interactions']
            analysis = data.get('analysis', {})
            
            summary['hypotheses_tested'].append({
                'hypothesis': 'Environmental drift neutralizes capital advantages',
                'supported': analysis.get('drift_improves_fit', False),
                'evidence': f"High drift fit: {analysis.get('high_drift_mean_fit', 0):.3f} vs Low drift: {analysis.get('low_drift_mean_fit', 0):.3f}",
            })
        
        # Hypothesis 4: Optimal noise exists
        if 'noise_optimization' in self.results:
            data = self.results['noise_optimization']
            optimal = data.get('optimal', {})
            
            summary['hypotheses_tested'].append({
                'hypothesis': 'Optimal perceptual noise σ* > 0 exists',
                'supported': optimal.get('noise', 0) > 0,
                'evidence': f"Optimal noise: σ* ≈ {optimal.get('noise', 0):.3f}, mean fit: {optimal.get('mean_fit', 0):.3f}",
            })
        
        return summary
    
    def _save_report(self, report: dict) -> None:
        """Save report to file."""
        report_path = self.output_dir / "experiment_report.json"
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Also save human-readable summary
        summary_path = self.output_dir / "SUMMARY.txt"
        
        with open(summary_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("CRUCIBLE EXPERIMENT SUITE - SUMMARY REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Timestamp: {report['metadata']['timestamp']}\n")
            f.write(f"Elapsed time: {report['metadata']['elapsed_seconds']:.1f} seconds\n")
            f.write(f"Trials per condition: {report['metadata']['n_trials_per_condition']}\n")
            f.write(f"Quick mode: {report['metadata']['quick_mode']}\n\n")
            
            f.write("-" * 70 + "\n")
            f.write("HYPOTHESES TESTED\n")
            f.write("-" * 70 + "\n\n")
            
            for h in report['summary']['hypotheses_tested']:
                status = "✓ SUPPORTED" if h['supported'] else "✗ NOT SUPPORTED"
                f.write(f"[{status}] {h['hypothesis']}\n")
                f.write(f"    Evidence: {h['evidence']}\n\n")
            
            f.write("-" * 70 + "\n")
            f.write("EXPERIMENT DETAILS\n")
            f.write("-" * 70 + "\n\n")
            
            for name, data in report['experiments'].items():
                f.write(f"\n{name.upper()}\n")
                f.write(f"  {data['description']}\n")
                
                for key, value in data.items():
                    if key != 'description' and value is not None:
                        f.write(f"  {key}: {value}\n")
        
        print(f"\n{'='*60}")
        print(f"Report saved to: {report_path}")
        print(f"Summary saved to: {summary_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CRUCIBLE Comprehensive Experiment Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full experiment suite (30 trials per condition)
  python run_experiments.py

  # Quick run for testing (5 trials per condition)
  python run_experiments.py --quick

  # Custom number of trials
  python run_experiments.py --trials 50

  # Custom output directory
  python run_experiments.py --output my_results

  # Run all interesting hypothesis tests
  python run_experiments.py --interesting
        """
    )

    parser.add_argument(
        '--quick', '-q',
        action='store_true',
        help='Quick mode: fewer trials for testing'
    )

    parser.add_argument(
        '--trials', '-n',
        type=int,
        default=30,
        help='Number of trials per condition (default: 30)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='data/experiments',
        help='Output directory (default: data/experiments)'
    )

    parser.add_argument(
        '--interesting', '-i',
        action='store_true',
        help='Run all interesting hypothesis tests (see run_all_interesting_tests.py)'
    )

    args = parser.parse_args()

    # Run interesting tests if requested
    if args.interesting:
        print("\n" + "="*70)
        print("Running all interesting hypothesis tests...")
        print("="*70 + "\n")

        import subprocess
        cmd = [
            sys.executable,
            str(Path(__file__).parent / 'run_all_interesting_tests.py'),
        ]

        if args.quick:
            cmd.append('--quick')
        else:
            cmd.extend(['--trials', str(args.trials)])

        if args.output != 'data/experiments':
            cmd.extend(['--output', str(Path(args.output) / 'interesting_tests')])

        subprocess.run(cmd)
        return

    # Run experiment suite
    suite = ExperimentSuite(
        output_dir=args.output,
        n_trials=args.trials,
        quick_mode=args.quick
    )

    report = suite.run_all()
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    for h in report['summary']['hypotheses_tested']:
        status = "✓" if h['supported'] else "✗"
        print(f"\n{status} {h['hypothesis']}")
        print(f"   {h['evidence']}")
    
    print(f"\n{'='*60}")
    print(f"Total elapsed time: {report['metadata']['elapsed_seconds']:.1f} seconds")
    print(f"Full report: {args.output}/experiment_report.json")
    print(f"Summary: {args.output}/SUMMARY.txt")


if __name__ == '__main__':
    main()
