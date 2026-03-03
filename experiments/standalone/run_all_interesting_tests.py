#!/usr/bin/env python3
"""
CRUCIBLE: Run All Interesting Tests

A comprehensive, automated sweep over the key parameter combinations that test
the primary research hypotheses from the project outline.

This script runs a single command that executes all hypothesis tests:
1. Contagion (MU) sweep - tests monoculture production
2. Merit weighting (ALPHA) sweep - tests meritocratic selection
3. Drift variance sweep - tests environmental disruption
4. Perceptual noise (NOISE) sweep - tests optimal noise hypothesis
5. Incumbent capital share sweep - tests entrenchment
6. Combined MU-ALPHA phase space - tests interaction effects
7. Political system preset comparisons - tests real-world analogs
8. Theory system tests - tests alternative socio-economic paradigms

Usage:
    python run_all_interesting_tests.py              # Full run (30 trials)
    python run_all_interesting_tests.py --quick      # Quick run (5 trials)
    python run_all_interesting_tests.py --trials 50  # Custom trials
    python run_all_interesting_tests.py --parallel   # Use parallel execution
"""

import sys
import json
import time
import os
from pathlib import Path
from datetime import datetime
from itertools import product
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from crucible.config.config import Config
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner
from crucible.experiments.sweep import ParameterSweep
from crucible.analysis.analyzer import Analyzer


# ============================================================================
# HYPOTHESIS TEST DEFINITIONS
# ============================================================================

class InterestingTestsSuite:
    """
    Comprehensive hypothesis test suite.
    
    Runs all primary research hypotheses from the project outline.
    """

    def __init__(self, output_dir: str = "data/interesting_tests",
                 n_trials: int = 30,
                 quick_mode: bool = False,
                 parallel: bool = False,
                 n_workers: int = 4):
        """
        Initialize test suite.
        
        Args:
            output_dir: Base directory for all outputs
            n_trials: Number of trials per condition
            quick_mode: If True, run fewer trials for testing
            parallel: If True, use parallel execution
            n_workers: Number of parallel workers
        """
        self.output_dir = Path(output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.n_trials = n_trials if not quick_mode else 5
        self.quick_mode = quick_mode
        self.parallel = parallel
        self.n_workers = n_workers

        self.results = {}
        self.analyzer = Analyzer(confidence_level=0.99)
        self.test_order = []

        print(f"\n{'='*70}")
        print(f"CRUCIBLE: All Interesting Tests Suite")
        print(f"{'='*70}")
        print(f"  Output directory: {self.output_dir}")
        print(f"  Trials per condition: {self.n_trials}")
        print(f"  Quick mode: {self.quick_mode}")
        print(f"  Parallel execution: {self.parallel} (workers: {n_workers})")
        print(f"{'='*70}\n")

    def run_all(self) -> dict:
        """Run all hypothesis tests and return aggregated results."""
        start_time = time.time()

        # Run each hypothesis test
        self.test_contagion_sweep()
        self.test_merit_sweep()
        self.test_drift_sweep()
        self.test_noise_sweep()
        self.test_incumbent_share_sweep()
        self.test_mu_alpha_phase_space()
        self.test_preset_comparisons()
        self.test_theory_comparisons()

        # Generate summary report
        elapsed = time.time() - start_time
        report = self.generate_report(elapsed)

        # Save all outputs
        self._save_outputs(report)

        return report

    def test_contagion_sweep(self):
        """
        Hypothesis Test 1: Contagion produces monoculture
        
        Sweep MU from 0.0 to 1.0 to find the monoculture transition point.
        """
        print("\n" + "="*70)
        print("TEST 1: Contagion (MU) Sweep")
        print("Hypothesis: There exists μ* above which monoculture dominates")
        print("="*70)

        cfg = Config(
            ALPHA=0.5,
            MU=0.0,  # Will be swept
            NOISE=0.0,
            REQ_DRIFT_VAR=0.0,
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )

        sweep = ParameterSweep(cfg, str(self.output_dir / "01_contagion_sweep"))

        param_grid = {
            'MU': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        }

        if self.quick_mode:
            param_grid = {'MU': [0.0, 0.3, 0.6, 1.0]}

        results = self._run_sweep(sweep, param_grid, "MU")
        
        self.results['contagion_sweep'] = {
            'hypothesis': 'High contagion (MU) produces monoculture',
            'param_grid': param_grid,
            'results': results,
            'analysis': self._analyze_single_param_sweep(results, 'MU'),
        }

        self.test_order.append('contagion_sweep')

    def test_merit_sweep(self):
        """
        Hypothesis Test 2: Merit prevents entrenchment
        
        Sweep ALPHA from 0.0 to 1.0 to test meritocratic selection.
        """
        print("\n" + "="*70)
        print("TEST 2: Merit Weighting (ALPHA) Sweep")
        print("Hypothesis: Pure merit (α=1) prevents entrenchment")
        print("="*70)

        cfg = Config(
            ALPHA=0.5,  # Will be swept
            MU=0.0,
            NOISE=0.0,
            REQ_DRIFT_VAR=0.0,
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )

        sweep = ParameterSweep(cfg, str(self.output_dir / "02_merit_sweep"))

        param_grid = {
            'ALPHA': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        }

        if self.quick_mode:
            param_grid = {'ALPHA': [0.0, 0.25, 0.5, 0.75, 1.0]}

        results = self._run_sweep(sweep, param_grid, "ALPHA")

        self.results['merit_sweep'] = {
            'hypothesis': 'Pure merit (ALPHA=1) prevents entrenchment',
            'param_grid': param_grid,
            'results': results,
            'analysis': self._analyze_single_param_sweep(results, 'ALPHA'),
        }

        self.test_order.append('merit_sweep')

    def test_drift_sweep(self):
        """
        Hypothesis Test 3: Drift neutralizes advantages
        
        Sweep REQ_DRIFT_VAR from 0.0 to 0.1.
        """
        print("\n" + "="*70)
        print("TEST 3: Environmental Drift Sweep")
        print("Hypothesis: High drift neutralizes capital advantages")
        print("="*70)

        cfg = Config(
            ALPHA=0.5,
            MU=0.0,
            NOISE=0.0,
            REQ_DRIFT_VAR=0.0,  # Will be swept
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )

        sweep = ParameterSweep(cfg, str(self.output_dir / "03_drift_sweep"))

        param_grid = {
            'REQ_DRIFT_VAR': [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
        }

        if self.quick_mode:
            param_grid = {'REQ_DRIFT_VAR': [0.0, 0.001, 0.01, 0.1]}

        results = self._run_sweep(sweep, param_grid, "REQ_DRIFT_VAR")

        self.results['drift_sweep'] = {
            'hypothesis': 'Environmental drift neutralizes advantages',
            'param_grid': param_grid,
            'results': results,
            'analysis': self._analyze_single_param_sweep(results, 'REQ_DRIFT_VAR'),
        }

        self.test_order.append('drift_sweep')

    def test_noise_sweep(self):
        """
        Hypothesis Test 4: Optimal noise exists
        
        Sweep NOISE from 0.0 to 0.2 to find σ*.
        """
        print("\n" + "="*70)
        print("TEST 4: Perceptual Noise (NOISE) Sweep")
        print("Hypothesis: Optimal noise σ* > 0 maximizes fit and survival")
        print("="*70)

        cfg = Config(
            ALPHA=0.5,
            MU=0.2,  # Some contagion for realistic dynamics
            NOISE=0.0,  # Will be swept
            REQ_DRIFT_VAR=0.0,
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )

        sweep = ParameterSweep(cfg, str(self.output_dir / "04_noise_sweep"))

        param_grid = {
            'NOISE': [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2],
        }

        if self.quick_mode:
            param_grid = {'NOISE': [0.0, 0.05, 0.1, 0.15, 0.2]}

        results = self._run_sweep(sweep, param_grid, "NOISE")

        self.results['noise_sweep'] = {
            'hypothesis': 'Optimal perceptual noise σ* > 0 exists',
            'param_grid': param_grid,
            'results': results,
            'analysis': self._analyze_single_param_sweep(results, 'NOISE'),
        }

        self.test_order.append('noise_sweep')

    def test_incumbent_share_sweep(self):
        """
        Hypothesis Test 5: Incumbent capital share
        
        Sweep INCUMBENT_SHARE from 0.0 to 1.0 with adversarial initialization.
        """
        print("\n" + "="*70)
        print("TEST 5: Incumbent Capital Share Sweep")
        print("Hypothesis: High incumbent share produces entrenchment")
        print("="*70)

        cfg = Config(
            ALPHA=0.5,
            MU=0.0,
            NOISE=0.0,
            REQ_DRIFT_VAR=0.0,
            INIT_MODE='adversarial',
            INCUMBENT_SHARE=0.0,  # Will be swept
            INCUMBENT_SIZE=10,
            INCUMBENT_AGENDA=0.85,
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )

        sweep = ParameterSweep(cfg, str(self.output_dir / "05_incumbent_sweep"))

        param_grid = {
            'INCUMBENT_SHARE': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        }

        if self.quick_mode:
            param_grid = {'INCUMBENT_SHARE': [0.0, 0.3, 0.5, 0.7, 1.0]}

        results = self._run_sweep(sweep, param_grid, "INCUMBENT_SHARE")

        self.results['incumbent_sweep'] = {
            'hypothesis': 'High incumbent share produces entrenchment',
            'param_grid': param_grid,
            'results': results,
            'analysis': self._analyze_single_param_sweep(results, 'INCUMBENT_SHARE'),
        }

        self.test_order.append('incumbent_sweep')

    def test_mu_alpha_phase_space(self):
        """
        Hypothesis Test 6: MU-ALPHA phase space
        
        2D grid to map the full phase space.
        """
        print("\n" + "="*70)
        print("TEST 6: MU-ALPHA Phase Space")
        print("Hypothesis: Sharp phase transition at critical μ*(α)")
        print("="*70)

        cfg = Config(
            N_POSITIONS=25,
            N_FACTIONS=60,
            N_TICKS=3000 if not self.quick_mode else 500,
        )

        sweep = ParameterSweep(cfg, str(self.output_dir / "06_phase_space"))

        param_grid = {
            'MU': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            'ALPHA': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        }

        if self.quick_mode:
            param_grid = {
                'MU': [0.0, 0.5, 1.0],
                'ALPHA': [0.0, 0.5, 1.0],
            }

        results = self._run_sweep(sweep, param_grid, "MU-ALPHA")

        self.results['phase_space'] = {
            'hypothesis': 'Sharp phase transition at critical μ*(α)',
            'param_grid': param_grid,
            'results': results,
            'phase_diagram': self.analyzer.phase_diagram(results, 'MU', 'ALPHA'),
        }

        self.test_order.append('phase_space')

    def test_preset_comparisons(self):
        """
        Hypothesis Test 7: Political system presets
        
        Run each political system preset and compare outcomes.
        """
        print("\n" + "="*70)
        print("TEST 7: Political System Preset Comparisons")
        print("Comparing real-world political system analogs")
        print("="*70)

        from crucible.config.presets import get_preset

        presets = [
            'singapore', 'pure_merit', 'nordic', 'libertarian',
            'authoritarian', 'technocracy', 'plutocracy', 'meritocratic_democracy'
        ]

        preset_results = {}

        for preset_name in presets:
            print(f"\n  Running preset: {preset_name}")

            try:
                cfg = get_preset(preset_name)
                cfg.N_TICKS = 3000 if not self.quick_mode else 500

                runner = ExperimentRunner(cfg, str(self.output_dir / f"07_presets_{preset_name}"))
                results = runner.run_multiple(n_trials=self.n_trials, verbose=False)

                preset_results[preset_name] = {
                    'config': cfg.to_dict(),
                    'results': results,
                    'analysis': self._analyze_preset_results(results),
                }

                outcomes = [r['outcome'] for r in results if 'error' not in r]
                outcome_dist = {o: outcomes.count(o)/len(outcomes) for o in set(outcomes)}
                print(f"    Outcomes: {outcome_dist}")

            except Exception as e:
                print(f"    ERROR: {e}")
                preset_results[preset_name] = {'error': str(e)}

        self.results['preset_comparisons'] = {
            'hypothesis': 'Different political systems produce distinct outcomes',
            'presets_tested': presets,
            'results': preset_results,
        }

        self.test_order.append('preset_comparisons')

    def test_theory_comparisons(self):
        """
        Hypothesis Test 8: Theory system comparisons
        
        Run each available theory (Classical, Marxist, Behavioral) and compare.
        """
        print("\n" + "="*70)
        print("TEST 8: Theory System Comparisons")
        print("Comparing alternative socio-economic paradigms")
        print("="*70)

        theories = [
            ('classical', {}),
            ('marxist', {
                'MARXIST_EXPLOITATION_RATE': 0.3,
                'MARXIST_REVOLUTION_THRESHOLD': 0.8,
            }),
            ('behavioral', {
                'BEHAVIORAL_LOSS_AVERSION': 2.0,
                'BEHAVIORAL_HERDING_TENDENCY': 0.2,
                'BEHAVIORAL_OVERCONFIDENCE': 1.2,
            }),
        ]

        theory_results = {}

        for theory_name, theory_params in theories:
            print(f"\n  Running theory: {theory_name}")

            cfg = Config(
                THEORY=theory_name,
                N_POSITIONS=25,
                N_FACTIONS=60,
                N_TICKS=3000 if not self.quick_mode else 500,
                **theory_params
            )

            runner = ExperimentRunner(cfg, str(self.output_dir / f"08_theories_{theory_name}"))
            results = runner.run_multiple(n_trials=self.n_trials, verbose=False)

            theory_results[theory_name] = {
                'config': cfg.to_dict(),
                'results': results,
                'analysis': self._analyze_preset_results(results),
            }

            outcomes = [r['outcome'] for r in results if 'error' not in r]
            outcome_dist = {o: outcomes.count(o)/len(outcomes) for o in set(outcomes)}
            print(f"    Outcomes: {outcome_dist}")

        self.results['theory_comparisons'] = {
            'hypothesis': 'Alternative theories produce distinct dynamics',
            'theories_tested': [t[0] for t in theories],
            'results': theory_results,
        }

        self.test_order.append('theory_comparisons')

    def _run_sweep(self, sweep: ParameterSweep, param_grid: dict, name: str) -> list:
        """Run a parameter sweep with optional parallel execution."""
        if self.parallel:
            return sweep.parallel_grid_sweep(
                param_grid=param_grid,
                n_trials=self.n_trials,
                n_workers=self.n_workers,
                verbose=True
            )
        else:
            return sweep.grid_sweep(
                param_grid=param_grid,
                n_trials=self.n_trials,
                verbose=True
            )

    def _analyze_single_param_sweep(self, results: list, param_name: str) -> dict:
        """Analyze a single-parameter sweep."""
        param_groups = {}

        for r in results:
            if 'error' in r:
                continue
            param_val = r.get('sweep_params', {}).get(param_name, 0)
            if param_val not in param_groups:
                param_groups[param_val] = []
            param_groups[param_val].append(r)

        analysis = {}
        for param_val, group in sorted(param_groups.items()):
            outcomes = [r.get('outcome', 'unknown') for r in group]
            outcome_dist = {o: outcomes.count(o)/len(outcomes) for o in set(outcomes)}

            mean_fits = [r.get('final_mean_fit', 0) for r in group]
            active_counts = [r.get('final_active', 0) for r in group]
            gini_values = [r.get('final_gini', 0) for r in group]

            analysis[param_val] = {
                'n_runs': len(group),
                'outcome_distribution': outcome_dist,
                'mean_fit': float(np.mean(mean_fits)),
                'mean_fit_std': float(np.std(mean_fits)),
                'mean_active': float(np.mean(active_counts)),
                'mean_gini': float(np.mean(gini_values)),
            }

        return analysis

    def _analyze_preset_results(self, results: list) -> dict:
        """Analyze results from a preset/theory run."""
        outcomes = [r.get('outcome', 'unknown') for r in results if 'error' not in r]
        outcome_dist = {o: outcomes.count(o)/len(outcomes) for o in set(outcomes)} if outcomes else {}

        mean_fits = [r.get('final_mean_fit', 0) for r in results if 'error' not in r]
        active_counts = [r.get('final_active', 0) for r in results if 'error' not in r]
        gini_values = [r.get('final_gini', 0) for r in results if 'error' not in r]

        return {
            'n_runs': len([r for r in results if 'error' not in r]),
            'outcome_distribution': outcome_dist,
            'mean_fit': float(np.mean(mean_fits)) if mean_fits else 0,
            'mean_active': float(np.mean(active_counts)) if active_counts else 0,
            'mean_gini': float(np.mean(gini_values)) if gini_values else 0,
        }

    def generate_report(self, elapsed_time: float) -> dict:
        """Generate comprehensive report."""
        report = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'elapsed_seconds': elapsed_time,
                'elapsed_formatted': self._format_time(elapsed_time),
                'n_trials_per_condition': self.n_trials,
                'quick_mode': self.quick_mode,
                'parallel_execution': self.parallel,
                'n_workers': self.n_workers,
            },
            'tests_run': self.test_order,
            'hypothesis_summary': {},
            'test_results': {},
        }

        # Summarize each test
        for test_name in self.test_order:
            data = self.results.get(test_name, {})

            if test_name in ['contagion_sweep', 'merit_sweep', 'drift_sweep', 
                            'noise_sweep', 'incumbent_sweep']:
                param_name = list(data.get('param_grid', {}).keys())[0] if data.get('param_grid') else 'unknown'
                report['test_results'][test_name] = {
                    'hypothesis': data.get('hypothesis', ''),
                    'parameter': param_name,
                    'values_tested': list(data.get('param_grid', {}).get(param_name, [])),
                    'analysis': data.get('analysis', {}),
                }

                # Extract key finding
                analysis = data.get('analysis', {})
                if analysis:
                    report['hypothesis_summary'][test_name] = self._extract_key_finding(test_name, analysis)

            elif test_name == 'phase_space':
                report['test_results'][test_name] = {
                    'hypothesis': data.get('hypothesis', ''),
                    'param_grid': data.get('param_grid', {}),
                    'phase_diagram_available': True,
                }

            elif test_name in ['preset_comparisons', 'theory_comparisons']:
                report['test_results'][test_name] = {
                    'hypothesis': data.get('hypothesis', ''),
                    'items_tested': data.get('presets_tested' if 'preset' in test_name else 'theories_tested', []),
                    'results_summary': {
                        k: v.get('analysis', {}) 
                        for k, v in data.get('results', {}).items()
                    },
                }

        return report

    def _extract_key_finding(self, test_name: str, analysis: dict) -> dict:
        """Extract key finding from analysis."""
        if not analysis:
            return {'finding': 'No data'}

        # Find best value based on test type
        if test_name == 'noise_sweep':
            # Find noise that maximizes fit
            best_noise = max(analysis.keys(), key=lambda x: analysis[x].get('mean_fit', 0))
            best_fit = analysis[best_noise].get('mean_fit', 0)
            return {
                'finding': f'Optimal noise σ* ≈ {best_noise}',
                'evidence': f'Mean fit at optimum: {best_fit:.4f}',
            }

        elif test_name == 'contagion_sweep':
            # Find transition point
            sorted_params = sorted(analysis.keys())
            for param in sorted_params:
                outcome_dist = analysis[param].get('outcome_distribution', {})
                if outcome_dist.get('monoculture', 0) > 0.5:
                    return {
                        'finding': f'Monoculture transition at μ* ≈ {param}',
                        'evidence': f'Monoculture rate: {outcome_dist.get("monoculture", 0):.2%}',
                    }

        elif test_name == 'merit_sweep':
            # Check if high merit prevents entrenchment
            alpha_1 = analysis.get(1.0, {})
            outcome_dist = alpha_1.get('outcome_distribution', {})
            healthy_rate = outcome_dist.get('healthy', 0) + outcome_dist.get('convergence', 0)
            return {
                'finding': f'Pure merit (α=1) produces {healthy_rate:.0%} healthy/convergence',
                'evidence': f'Outcome distribution: {outcome_dist}',
            }

        return {'finding': 'Analysis complete'}

    def _format_time(self, seconds: float) -> str:
        """Format elapsed time."""
        if seconds < 60:
            return f"{seconds:.1f} seconds"
        elif seconds < 3600:
            return f"{seconds/60:.1f} minutes"
        else:
            return f"{seconds/3600:.1f} hours"

    def _save_outputs(self, report: dict) -> None:
        """Save all outputs."""
        # Save JSON report
        json_path = self.output_dir / "results.json"
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        # Save Markdown summary
        md_path = self.output_dir / "README.md"
        self._save_markdown_summary(report, md_path)

        # Save CSV summaries for each sweep
        for test_name in self.test_order:
            data = self.results.get(test_name, {})
            if 'analysis' in data and isinstance(data['analysis'], dict):
                csv_path = self.output_dir / f"{test_name}_summary.csv"
                self._save_csv_summary(data['analysis'], csv_path)

        print(f"\n{'='*70}")
        print(f"OUTPUTS SAVED")
        print(f"{'='*70}")
        print(f"  Results directory: {self.output_dir}")
        print(f"  JSON report: {json_path}")
        print(f"  Markdown summary: {md_path}")
        print(f"  CSV summaries: {self.output_dir}/*_summary.csv")
        print(f"{'='*70}\n")

    def _save_markdown_summary(self, report: dict, path: Path) -> None:
        """Save human-readable Markdown summary."""
        md = []
        md.append("# CRUCIBLE: All Interesting Tests - Summary Report\n")
        md.append(f"**Generated:** {report['metadata']['timestamp']}\n")
        md.append(f"**Elapsed time:** {report['metadata']['elapsed_formatted']}\n")
        md.append(f"**Trials per condition:** {report['metadata']['n_trials_per_condition']}\n")
        md.append(f"**Quick mode:** {report['metadata']['quick_mode']}\n")
        md.append(f"**Parallel execution:** {report['metadata']['parallel_execution']} (workers: {report['metadata']['n_workers']})\n")

        md.append("\n---\n")
        md.append("## Hypothesis Summary\n")

        for test_name, finding in report['hypothesis_summary'].items():
            md.append(f"### {test_name.replace('_', ' ').title()}\n")
            md.append(f"- **Finding:** {finding.get('finding', 'N/A')}\n")
            md.append(f"- **Evidence:** {finding.get('evidence', 'N/A')}\n")

        md.append("\n---\n")
        md.append("## Tests Run\n")

        for test_name in report['tests_run']:
            data = report['test_results'].get(test_name, {})
            md.append(f"\n### {test_name.replace('_', ' ').title()}\n")
            md.append(f"**Hypothesis:** {data.get('hypothesis', 'N/A')}\n")

            if 'parameter' in data:
                md.append(f"**Parameter:** {data['parameter']}\n")
                md.append(f"**Values tested:** {data.get('values_tested', [])}\n")

            if 'items_tested' in data:
                md.append(f"**Items tested:** {data['items_tested']}\n")

        md.append("\n---\n")
        md.append("## Output Files\n")
        md.append("- `results.json` - Full JSON report with all data\n")
        md.append("- `README.md` - This summary file\n")
        md.append("- `*_summary.csv` - CSV summaries for each sweep\n")

        with open(path, 'w') as f:
            f.write('\n'.join(md))

    def _save_csv_summary(self, analysis: dict, path: Path) -> None:
        """Save CSV summary for a sweep analysis."""
        import csv

        if not analysis:
            return

        # Get parameter name from first key and build rows
        rows = []
        all_outcome_keys = set()
        
        for param_val, stats in analysis.items():
            if 'outcome_distribution' in stats:
                all_outcome_keys.update(stats['outcome_distribution'].keys())
        
        for param_val, stats in sorted(analysis.items()):
            row = {'parameter_value': param_val}
            # Copy simple stats
            for k, v in stats.items():
                if k != 'outcome_distribution':
                    row[k] = v
            # Flatten outcome distribution
            if 'outcome_distribution' in stats:
                for outcome in all_outcome_keys:
                    row[f'outcome_{outcome}'] = stats['outcome_distribution'].get(outcome, 0)
            rows.append(row)

        if rows:
            # Build fieldnames dynamically
            fieldnames = ['parameter_value']
            fieldnames.extend([k for k in rows[0].keys() if k != 'parameter_value'])
            
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CRUCIBLE: Run All Interesting Tests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full test suite (30 trials per condition)
  python run_all_interesting_tests.py

  # Quick run for testing (5 trials per condition)
  python run_all_interesting_tests.py --quick

  # Custom number of trials
  python run_all_interesting_tests.py --trials 50

  # Use parallel execution (faster)
  python run_all_interesting_tests.py --parallel --workers 8

  # Custom output directory
  python run_all_interesting_tests.py --output my_tests
        """
    )

    parser.add_argument(
        '--quick', '-q',
        action='store_true',
        help='Quick mode: fewer trials for testing (5 instead of 30)'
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
        default='data/interesting_tests',
        help='Output directory (default: data/interesting_tests)'
    )

    parser.add_argument(
        '--parallel', '-p',
        action='store_true',
        help='Use parallel execution (faster but uses more CPU)'
    )

    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=4,
        help='Number of parallel workers (default: 4)'
    )

    args = parser.parse_args()

    # Run test suite
    suite = InterestingTestsSuite(
        output_dir=args.output,
        n_trials=args.trials,
        quick_mode=args.quick,
        parallel=args.parallel,
        n_workers=args.workers,
    )

    report = suite.run_all()

    # Print final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    for test_name, finding in report['hypothesis_summary'].items():
        print(f"\n{test_name.replace('_', ' ').upper()}")
        print(f"  {finding.get('finding', 'N/A')}")

    print(f"\n{'='*70}")
    print(f"Total elapsed time: {report['metadata']['elapsed_formatted']}")
    print(f"Results directory: {suite.output_dir}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
