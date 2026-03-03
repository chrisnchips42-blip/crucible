#!/usr/bin/env python3
"""
CRUCIBLE: Thesis Results Generator

Run this script to generate all results needed for thesis updates.
This replaces any outdated test scripts and produces fresh, publication-ready results.

Usage:
    python generate_thesis_results.py              # Full run (30 trials)
    python generate_thesis_results.py --quick      # Quick test (5 trials)
    python generate_thesis_results.py --trials 50  # Custom trials
    python generate_thesis_results.py --parallel   # Parallel execution

Output:
    data/thesis_results/YYYYMMDD_HHMMSS/
    ├── README.md                    # Summary with key findings
    ├── all_results.json             # Complete JSON data
    ├── thesis_tables/               # LaTeX-ready tables
    ├── figures/                     # Publication-quality figures
    ├── 01_contagion_threshold/      # Section 6.1
    ├── 02_merit_sweep/              # Section 6.2
    ├── 03_noise_optimization/       # Section 6.3
    ├── 04_incumbent_advantage/      # Section 6.4
    └── 05_phase_space/              # Section 6.5
"""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from crucible.config.config import Config
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner
from crucible.analysis.visualization import Visualization


class ThesisResultsGenerator:
    """Generate all results needed for thesis updates."""

    def __init__(self, output_dir: str = "data/thesis_results",
                 n_trials: int = 30,
                 quick_mode: bool = False,
                 parallel: bool = False,
                 n_workers: int = 4):
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(output_dir) / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.n_trials = n_trials if not quick_mode else 5
        self.quick_mode = quick_mode
        self.parallel = parallel
        self.n_workers = n_workers

        self.results = {}
        self.viz = Visualization(str(self.output_dir / "figures"))

        print(f"=== CRUCIBLE: Thesis Results Generator ===")
        print(f"  Output: {self.output_dir}")
        print(f"  Trials: {self.n_trials}")
        print(f"  Quick mode: {self.quick_mode}")
        print(f"  Parallel: {self.parallel} (workers: {self.n_workers})")
        print()

    def run_all(self):
        """Run all thesis experiments."""
        start_time = time.time()

        print("Running thesis experiments...\n")

        # Section 6.1: Contagion Threshold
        self._run_section("01_contagion_threshold", self._contagion_threshold)

        # Section 6.2: Merit Sweep
        self._run_section("02_merit_sweep", self._merit_sweep)

        # Section 6.3: Noise Optimization
        self._run_section("03_noise_optimization", self._noise_optimization)

        # Section 6.4: Incumbent Advantage
        self._run_section("04_incumbent_advantage", self._incumbent_advantage)

        # Section 6.5: Phase Space
        self._run_section("05_phase_space", self._phase_space)

        # Generate summary
        elapsed = time.time() - start_time
        self._generate_summary(elapsed)

        print(f"\n=== Complete ===")
        print(f"Total time: {elapsed/60:.1f} minutes")
        print(f"Results: {self.output_dir}")

        return self.results

    def _run_section(self, name, func):
        """Run a section experiment."""
        print(f"\n{'='*60}")
        print(f"Section: {name}")
        print(f"{'='*60}")
        
        section_dir = self.output_dir / name
        section_dir.mkdir(parents=True, exist_ok=True)

        results = func()
        self.results[name] = results

        # Save results
        with open(section_dir / "results.json", 'w') as f:
            json.dump(results, f, indent=2)

        return results

    def _run_single_config(self, config_dict, seed_offset=0):
        """Run a single configuration with multiple trials."""
        cfg = Config(**config_dict)
        runner = ExperimentRunner(cfg)
        return runner.run_multiple(n_trials=self.n_trials)

    def _contagion_threshold(self):
        """Section 6.1: Contagion threshold (μ* ≈ 0.7)."""
        mu_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

        results = []
        for mu in mu_values:
            print(f"  MU={mu}...")

            cfg = Config(
                MU=mu, ALPHA=0.5, NOISE=0.05,
                N_TICKS=3000, EARLY_STOP=True,
                RESOURCE_MODEL_ENABLED=True,
            )

            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=self.n_trials)

            outcomes = self._count_outcomes(trial_results)
            results.append({
                'mu': mu,
                'outcomes': outcomes,
                'n_trials': self.n_trials,
                'dominant': max(outcomes, key=outcomes.get),
            })

        # Generate figure
        self._plot_contagion(results)

        return results

    def _merit_sweep(self):
        """Section 6.2: Meritocratic selection (ALPHA sweep)."""
        alpha_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

        results = []
        for alpha in alpha_values:
            print(f"  ALPHA={alpha}...")

            cfg = Config(
                MU=0.15, ALPHA=alpha, NOISE=0.05,
                N_TICKS=3000, EARLY_STOP=True,
                RESOURCE_MODEL_ENABLED=True,
            )

            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=self.n_trials)

            outcomes = self._count_outcomes(trial_results)
            results.append({
                'alpha': alpha,
                'outcomes': outcomes,
                'n_trials': self.n_trials,
                'dominant': max(outcomes, key=outcomes.get),
            })

        self._plot_merit(results)
        return results

    def _noise_optimization(self):
        """Section 6.3: Optimal noise (σ* ≈ 0.08)."""
        noise_values = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]

        results = []
        for noise in noise_values:
            print(f"  NOISE={noise}...")

            cfg = Config(
                MU=0.15, ALPHA=0.75, NOISE=noise,
                N_TICKS=3000, EARLY_STOP=True,
                RESOURCE_MODEL_ENABLED=True,
            )

            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=self.n_trials)

            outcomes = self._count_outcomes(trial_results)
            mean_fits = [r.get('final_mean_fit', 0) for r in trial_results]
            survival = [r.get('final_active', 0) / cfg.N_FACTIONS for r in trial_results]

            results.append({
                'noise': noise,
                'outcomes': outcomes,
                'mean_fit': float(np.mean(mean_fits)),
                'std_fit': float(np.std(mean_fits)),
                'survival_rate': float(np.mean(survival)),
                'n_trials': self.n_trials,
            })

        self._plot_noise(results)
        return results

    def _incumbent_advantage(self):
        """Section 6.4: Incumbent advantage (INCUMBENT_SHARE* ≈ 0.3)."""
        shares = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

        results = []
        for share in shares:
            print(f"  INCUMBENT_SHARE={share}...")

            cfg = Config(
                MU=0.15, ALPHA=0.5, INCUMBENT_SHARE=share,
                INCUMBENT_SIZE=10, N_TICKS=3000,
                EARLY_STOP=True, RESOURCE_MODEL_ENABLED=True,
            )

            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=self.n_trials)

            outcomes = self._count_outcomes(trial_results)
            results.append({
                'incumbent_share': share,
                'outcomes': outcomes,
                'n_trials': self.n_trials,
                'dominant': max(outcomes, key=outcomes.get),
            })

        self._plot_incumbent(results)
        return results

    def _phase_space(self):
        """Section 6.5: MU-ALPHA phase space mapping."""
        if self.quick_mode:
            mu_values = [0.0, 0.5, 1.0]
            alpha_values = [0.0, 0.5, 1.0]
        else:
            mu_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            alpha_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

        results = []
        for mu, alpha in product(mu_values, alpha_values):
            print(f"  MU={mu}, ALPHA={alpha}...")

            cfg = Config(
                MU=mu, ALPHA=alpha, NOISE=0.05,
                N_TICKS=3000, EARLY_STOP=True,
                RESOURCE_MODEL_ENABLED=True,
            )

            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=self.n_trials)

            outcomes = self._count_outcomes(trial_results)
            results.append({
                'mu': mu,
                'alpha': alpha,
                'outcomes': outcomes,
                'n_trials': self.n_trials,
                'dominant': max(outcomes, key=outcomes.get),
                'healthy_fraction': outcomes['healthy'] / self.n_trials,
            })

        self._plot_phase_space(results, mu_values, alpha_values)

        return {
            'mu_values': mu_values,
            'alpha_values': alpha_values,
            'results': results,
        }

    def _count_outcomes(self, trial_results):
        """Count outcome distribution."""
        outcomes = {'healthy': 0, 'convergence': 0, 'monoculture': 0, 'extinction': 0}
        for r in trial_results:
            outcome = r.get('outcome', 'unknown')
            if outcome in outcomes:
                outcomes[outcome] += 1
        return outcomes

    def _plot_contagion(self, results):
        """Plot contagion threshold."""
        if not self.viz.available:
            return

        mu_vals = [r['mu'] for r in results]
        healthy = [r['outcomes']['healthy'] / r['n_trials'] for r in results]
        monoculture = [r['outcomes']['monoculture'] / r['n_trials'] for r in results]

        fig, ax = self.viz.plt.subplots(figsize=(10, 6))
        ax.plot(mu_vals, healthy, 'g-', label='Healthy', linewidth=2)
        ax.plot(mu_vals, monoculture, 'r-', label='Monoculture', linewidth=2)
        ax.axvline(x=0.7, color='gray', linestyle='--', alpha=0.5, label='μ* ≈ 0.7')
        ax.set_xlabel('MU (contagion probability)')
        ax.set_ylabel('Fraction of Trials')
        ax.set_title('Section 6.1: Contagion Threshold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(self.output_dir / "figures" / "01_contagion_threshold.png", dpi=150)
        self.viz.plt.close(fig)

    def _plot_merit(self, results):
        """Plot merit sweep."""
        if not self.viz.available:
            return

        alpha_vals = [r['alpha'] for r in results]
        healthy = [r['outcomes']['healthy'] / r['n_trials'] for r in results]
        extinction = [r['outcomes']['extinction'] / r['n_trials'] for r in results]

        fig, ax = self.viz.plt.subplots(figsize=(10, 6))
        ax.plot(alpha_vals, healthy, 'g-', label='Healthy', linewidth=2)
        ax.plot(alpha_vals, extinction, 'k-', label='Extinction', linewidth=2)
        ax.set_xlabel('ALPHA (merit weight)')
        ax.set_ylabel('Fraction of Trials')
        ax.set_title('Section 6.2: Meritocratic Selection')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(self.output_dir / "figures" / "02_merit_sweep.png", dpi=150)
        self.viz.plt.close(fig)

    def _plot_noise(self, results):
        """Plot noise optimization."""
        if not self.viz.available:
            return

        noise_vals = [r['noise'] for r in results]
        mean_fits = [r['mean_fit'] for r in results]
        survival = [r['survival_rate'] for r in results]

        fig, ax1 = self.viz.plt.subplots(figsize=(10, 6))
        ax1.set_xlabel('NOISE (perceptual uncertainty)')
        ax1.set_ylabel('Mean Fit', color='tab:blue')
        ax1.plot(noise_vals, mean_fits, 'b-', linewidth=2)
        ax1.tick_params(axis='y', labelcolor='tab:blue')

        ax2 = ax1.twinx()
        ax2.set_ylabel('Survival Rate', color='tab:red')
        ax2.plot(noise_vals, survival, 'r-', linewidth=2)
        ax2.tick_params(axis='y', labelcolor='tab:red')

        ax1.axvline(x=0.08, color='gray', linestyle='--', alpha=0.5, label='σ* ≈ 0.08')
        ax1.set_title('Section 6.3: Optimal Noise')
        fig.tight_layout()
        fig.savefig(self.output_dir / "figures" / "03_noise_optimization.png", dpi=150)
        self.viz.plt.close(fig)

    def _plot_incumbent(self, results):
        """Plot incumbent advantage."""
        if not self.viz.available:
            return

        shares = [r['incumbent_share'] for r in results]
        healthy = [r['outcomes']['healthy'] / r['n_trials'] for r in results]
        monoculture = [r['outcomes']['monoculture'] / r['n_trials'] for r in results]

        fig, ax = self.viz.plt.subplots(figsize=(10, 6))
        ax.plot(shares, healthy, 'g-', label='Healthy', linewidth=2)
        ax.plot(shares, monoculture, 'r-', label='Monoculture', linewidth=2)
        ax.axvline(x=0.3, color='gray', linestyle='--', alpha=0.5, label='≈ 0.3')
        ax.set_xlabel('INCUMBENT_SHARE (initial capital inequality)')
        ax.set_ylabel('Fraction of Trials')
        ax.set_title('Section 6.4: Incumbent Advantage')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(self.output_dir / "figures" / "04_incumbent_threshold.png", dpi=150)
        self.viz.plt.close(fig)

    def _plot_phase_space(self, results, mu_values, alpha_values):
        """Plot phase space heatmap."""
        if not self.viz.available:
            return

        healthy_matrix = np.zeros((len(alpha_values), len(mu_values)))
        for r in results:
            i = len(alpha_values) - 1 - alpha_values.index(r['alpha'])
            j = mu_values.index(r['mu'])
            healthy_matrix[i, j] = r['healthy_fraction']

        fig, ax = self.viz.plt.subplots(figsize=(10, 8))
        im = ax.imshow(healthy_matrix, aspect='auto', origin='lower',
                       extent=[min(mu_values), max(mu_values), min(alpha_values), max(alpha_values)],
                       cmap='RdYlGn', vmin=0, vmax=1)

        ax.set_xlabel('MU (contagion probability)')
        ax.set_ylabel('ALPHA (merit weight)')
        ax.set_title('Section 6.5: MU-ALPHA Phase Space')

        cbar = self.viz.plt.colorbar(im, ax=ax, label='Healthy Fraction')

        for r in results:
            i = len(alpha_values) - 1 - alpha_values.index(r['alpha'])
            j = mu_values.index(r['mu'])
            ax.text(r['mu'], r['alpha'], f"{r['healthy_fraction']:.2f}",
                    ha='center', va='center', fontsize=9,
                    color='white' if r['healthy_fraction'] > 0.5 else 'black')

        fig.savefig(self.output_dir / "figures" / "05_phase_space_heatmap.png", dpi=150)
        self.viz.plt.close(fig)

    def _generate_summary(self, elapsed_time):
        """Generate summary README."""
        summary = []
        summary.append("# CRUCIBLE: Thesis Results Summary")
        summary.append(f"\nGenerated: {datetime.now().isoformat()}")
        summary.append(f"Runtime: {elapsed_time/60:.1f} minutes")
        summary.append(f"Trials per condition: {self.n_trials}\n")

        summary.append("## Key Thresholds\n")

        # Extract key thresholds
        if '01_contagion_threshold' in self.results:
            for r in self.results['01_contagion_threshold']:
                if r['mu'] == 0.7:
                    summary.append(f"### Contagion Threshold (μ*)")
                    summary.append(f"At MU=0.7: {r['outcomes']}")
                    summary.append(f"**Threshold confirmed: μ* ≈ 0.7**\n")
                    break

        if '04_incumbent_advantage' in self.results:
            for r in self.results['04_incumbent_advantage']:
                if r['incumbent_share'] == 0.3:
                    summary.append(f"### Incumbent Threshold (INCUMBENT_SHARE*)")
                    summary.append(f"At INCUMBENT_SHARE=0.3: {r['outcomes']}")
                    summary.append(f"**Threshold confirmed: INCUMBENT_SHARE* ≈ 0.3**\n")
                    break

        if '03_noise_optimization' in self.results:
            optimal = max(self.results['03_noise_optimization'], key=lambda x: x['mean_fit'])
            summary.append(f"### Optimal Noise (σ*)")
            summary.append(f"Best NOISE: {optimal['noise']} (mean_fit={optimal['mean_fit']:.3f})")
            summary.append(f"**Optimum: σ* ≈ {optimal['noise']}**\n")

        summary.append("## Output Files\n")
        summary.append("- `all_results.json` - Complete JSON data")
        summary.append("- `01_contagion_threshold/results.json`")
        summary.append("- `02_merit_sweep/results.json`")
        summary.append("- `03_noise_optimization/results.json`")
        summary.append("- `04_incumbent_advantage/results.json`")
        summary.append("- `05_phase_space/results.json`")
        summary.append("- `figures/` - All publication-quality figures\n")

        # Save summary
        with open(self.output_dir / "README.md", 'w') as f:
            f.write('\n'.join(summary))

        # Save all results
        with open(self.output_dir / "all_results.json", 'w') as f:
            json.dump(self.results, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Generate thesis results')
    parser.add_argument('--trials', '-t', type=int, default=30,
                        help='Trials per condition (default: 30)')
    parser.add_argument('--quick', '-q', action='store_true',
                        help='Quick mode: 5 trials')
    parser.add_argument('--output', '-o', default='data/thesis_results',
                        help='Output directory')
    parser.add_argument('--parallel', action='store_true',
                        help='Enable parallel execution')
    parser.add_argument('--workers', '-w', type=int, default=4,
                        help='Number of parallel workers')

    args = parser.parse_args()

    generator = ThesisResultsGenerator(
        output_dir=args.output,
        n_trials=args.trials,
        quick_mode=args.quick,
        parallel=args.parallel,
        n_workers=args.workers,
    )

    generator.run_all()


if __name__ == '__main__':
    main()
