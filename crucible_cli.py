#!/usr/bin/env python3
"""
CRUCIBLE: Competitive Resource Utilization Convergence
In Bounded Load Environments

Command-line interface for running simulations and experiments.
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))


def cmd_run(args):
    """Run a single simulation."""
    from crucible import Config, Model
    from crucible.config import get_preset, load_yaml_config
    from crucible.experiments import ExperimentRunner
    from crucible.utils import is_jit_available

    # Get configuration
    if args.preset:
        print(f"Using preset: {args.preset}")
        cfg = get_preset(args.preset)
    elif args.config:
        print(f"Loading config: {args.config}")
        cfg = load_yaml_config(args.config)
    else:
        print("Using default configuration")
        cfg = Config()

    # Apply --quick flag overrides
    if args.quick:
        print("Quick mode: Reducing N_TICKS and RECORD_INTERVAL for faster execution")
        cfg.N_TICKS = min(cfg.N_TICKS, 500)  # Cap at 500 ticks
        cfg.RECORD_INTERVAL = max(cfg.RECORD_INTERVAL // 2, 1)  # Record more frequently
    
    # Apply other overrides
    if args.ticks:
        cfg.N_TICKS = args.ticks
    if args.seed:
        cfg.RANDOM_SEED = args.seed
    if args.mu is not None:
        cfg.MU = args.mu
    if args.alpha is not None:
        cfg.ALPHA = args.alpha
    if args.noise is not None:
        cfg.NOISE = args.noise
    if args.drift_var is not None:
        cfg.REQ_DRIFT_VAR = args.drift_var

    cfg.VERBOSE = args.verbose

    # Report JIT status
    jit_status = "enabled" if is_jit_available() else "disabled (Numba not available)"
    print(f"JIT acceleration: {jit_status}")

    # Run
    runner = ExperimentRunner(cfg, output_dir=args.output)

    # Progress callback for verbose mode
    def progress_callback(current, total):
        if args.verbose:
            print(f"  Progress: {current}/{total} ({100*current/total:.1f}%)")

    if args.trials == 1:
        summary = runner.run_single(seed=args.seed, verbose=args.verbose)
        print(f"\n=== Results ===")
        print(f"  Outcome: {summary['outcome']}")
        print(f"  Final active: {summary['final_active']}")
        print(f"  Mean fit: {summary['final_mean_fit']:.4f}")
        print(f"  Run ID: {summary['run_id']}")
    else:
        summaries = runner.run_multiple(
            n_trials=args.trials,
            verbose=args.verbose,
            parallel=args.parallel,
            n_workers=args.workers,
            progress_callback=progress_callback if args.verbose else None
        )

        outcomes = [s['outcome'] for s in summaries]
        outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}

        print(f"\n=== Results ({args.trials} trials) ===")
        print(f"  Outcomes: {outcome_counts}")
        
        # Handle both 'mean_fit' and 'final_mean_fit' keys
        mean_fit_key = 'final_mean_fit' if 'final_mean_fit' in summaries[0] else 'mean_fit'
        if 'metrics' in summaries[0] and 'mean_fit' in summaries[0]['metrics']:
            mean_fits = [s['metrics']['mean_fit'] for s in summaries]
        else:
            mean_fits = [s.get(mean_fit_key, 0) for s in summaries]
        
        print(f"  Mean fit: {sum(mean_fits)/len(mean_fits):.4f}")


def cmd_sweep(args):
    """Run parameter sweep."""
    from crucible import Config, ParameterSweep
    from crucible.config import get_preset, get_experiment_preset
    
    # Get base config
    if args.preset:
        cfg = get_preset(args.preset)
    else:
        cfg = Config()
    
    # Get experiment preset or use custom grid
    if args.experiment:
        exp = get_experiment_preset(args.experiment)
        print(f"Experiment: {exp['description']}")
        param_grid = exp['param_grid']
        n_trials = exp.get('n_trials', args.trials)
    else:
        # Parse custom grid
        param_grid = {}
        for spec in args.param or []:
            key, values = spec.split('=')
            param_grid[key] = [float(v) for v in values.split(',')]
        n_trials = args.trials
    
    sweep = ParameterSweep(cfg, output_dir=args.output)
    
    if args.parallel:
        results = sweep.parallel_grid_sweep(
            param_grid=param_grid,
            n_trials=n_trials,
            n_workers=args.workers,
            verbose=True
        )
    else:
        results = sweep.grid_sweep(
            param_grid=param_grid,
            n_trials=n_trials,
            verbose=True
        )
    
    print(f"\nSweep complete: {len(results)} runs")


def cmd_analyze(args):
    """Analyze experiment results."""
    from crucible import Analyzer, AdvancedAnalyzer
    from crucible.analysis import load_sweep_results, create_visualization
    
    # Load results
    results = load_sweep_results(args.input)
    
    analyzer = Analyzer(confidence_level=args.confidence)
    adv_analyzer = AdvancedAnalyzer()
    
    # Basic analysis
    analysis = analyzer.analyze_sweep(results, group_by=args.group_by.split(',') if args.group_by else [])
    
    print("\n=== Analysis ===")
    print(analysis)
    
    # Generate visualizations
    if args.viz:
        viz = create_visualization(args.output)
        
        if 'phase_diagram' in args.viz:
            phase_data = analyzer.phase_diagram(results, 'MU', 'ALPHA')
            viz.phase_diagram(phase_data, 'MU', 'ALPHA')
        
        if 'outcomes' in args.viz:
            outcomes = [r.get('outcome', 'unknown') for r in results]
            viz.outcome_distribution(outcomes)
    
    # Generate report
    if args.report:
        from crucible import create_report_generator
        
        report_gen = create_report_generator(args.output)
        
        if args.report == 'latex':
            report_path = report_gen.generate_full_report({
                'results': results,
                'n_trials': len(results),
            })
            print(f"\nLaTeX report: {report_path}")
        
        elif args.report == 'summary':
            report_path = report_gen.generate_summary_report({
                'results': results,
            })
            print(f"\nSummary report: {report_path}")


def cmd_presets(args):
    """List available presets."""
    from crucible.config import list_presets
    
    presets = list_presets()
    
    print("\n=== Political System Presets ===")
    for name, desc in presets['political_systems'].items():
        print(f"  {name:25} - {desc}")
    
    print("\n=== Experiment Presets ===")
    for name, desc in presets['experiments'].items():
        print(f"  {name:25} - {desc}")


def cmd_calibrate(args):
    """Calibrate parameters to empirical data."""
    from crucible.analysis.calibration import EmpiricalCalibrator, TARGET_DATA_PRESETS
    from crucible import Config, Model
    
    def model_factory(params):
        cfg = Config(**params, N_TICKS=args.ticks, RANDOM_SEED=42)
        return Model(cfg)
    
    # Get target data
    if args.target in TARGET_DATA_PRESETS:
        target_data = TARGET_DATA_PRESETS[args.target]
        print(f"Using target: {args.target}")
    elif args.data_file:
        import numpy as np
        target_data = json.load(open(args.data_file))
        # Convert lists to arrays
        for k, v in target_data.items():
            if isinstance(v, list):
                target_data[k] = np.array(v)
    else:
        target_data = TARGET_DATA_PRESETS['healthy_competition']
        print("Using default target: healthy_competition")
    
    calibrator = EmpiricalCalibrator(model_factory, target_data)
    
    # Run calibration
    result = calibrator.calibrate(
        param_names=args.params.split(',') if args.params else None,
        method=args.method,
        n_iterations=args.iterations,
    )
    
    print("\n=== Calibration Results ===")
    print(f"Optimal parameters:")
    for param, value in result.optimal_params.items():
        print(f"  {param} = {value:.4f}")
    print(f"Fit score: {result.fit_score:.4f}")
    print(f"Converged: {result.convergence}")


def cmd_report(args):
    """Generate research report."""
    from crucible.analysis import create_report_generator, load_sweep_results
    
    # Load experiment data
    if args.input:
        results = load_sweep_results(args.input)
    else:
        results = []
    
    report_gen = create_report_generator(args.output)
    
    if args.format == 'latex':
        output = report_gen.generate_full_report({
            'results': results,
            'n_trials': len(results),
            'config': {},
        }, args.name)
        print(f"LaTeX report generated: {output}")
    else:
        output = report_gen.generate_summary_report({
            'results': results,
        }, args.name)
        print(f"Summary report generated: {output}")


def cmd_plugins(args):
    """Manage plugins."""
    from crucible.plugins import get_plugin_manager
    
    pm = get_plugin_manager()
    
    if args.list:
        plugins = pm.list_plugins()
        
        print("\n=== Available Plugins ===")
        for plugin_type, plugin_list in plugins.items():
            if plugin_list:
                print(f"\n{plugin_type.upper()}:")
                for p in plugin_list:
                    print(f"  {p['name']} v{p['version']} - {p['description']}")
    
    elif args.discover:
        loaded = pm.discover()
        print(f"Discovered plugins: {loaded}")


def cmd_meta(args):
    """Meta-analysis across experiments."""
    import numpy as np
    from pathlib import Path

    # Load multiple experiment results
    results_dir = Path(args.input)
    all_results = []

    for result_file in results_dir.glob('**/summary.json'):
        try:
            import json
            with open(result_file) as f:
                data = json.load(f)

            all_results.append({
                'experiment': result_file.parent.name,
                **data
            })
        except Exception:
            continue

    print(f"\n=== Meta-Analysis ===")
    print(f"Experiments analyzed: {len(all_results)}")

    if all_results:
        # Aggregate statistics
        outcomes = [r.get('outcome', 'unknown') for r in all_results]
        outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}

        mean_fits = [r.get('final_mean_fit', 0) for r in all_results]

        print(f"\nOutcome distribution:")
        for outcome, count in sorted(outcome_counts.items(), key=lambda x: -x[1]):
            print(f"  {outcome}: {count} ({count/len(outcomes)*100:.1f}%)")

        print(f"\nMean fit (across experiments): {np.mean(mean_fits):.4f} ± {np.std(mean_fits):.4f}")


def cmd_diagnostic(args):
    """Run diagnostic simulation with detailed output."""
    from crucible import ImmutableConfig, Model, ExperimentRunner
    from crucible.config.presets import get_preset

    # Get configuration
    if args.preset:
        cfg = get_preset(args.preset)
    else:
        cfg = ImmutableConfig()

    # Apply overrides
    if args.ticks:
        from crucible.config import ConfigBuilder
        cfg = ConfigBuilder(base=cfg).update(N_TICKS=args.ticks).build()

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

    print("\nRunning simulation...")

    model = Model(cfg, seed=args.seed or 42)
    summary = model.run()

    print("\n" + "="*60)
    print("Results")
    print("="*60)

    outcome = summary.get('outcome', 'unknown')
    print(f"\nOutcome: {outcome.upper()}")

    initial_factions = cfg.N_FACTIONS
    final_active = summary.get('final_active', 0)
    survival_rate = final_active / initial_factions * 100
    print(f"\nPopulation:")
    print(f"  Initial factions: {initial_factions}")
    print(f"  Final active: {final_active}")
    print(f"  Survival rate: {survival_rate:.1f}%")

    mean_fit = summary.get('final_mean_fit', 0)
    std_fit = summary.get('final_std_fit', 0)
    print(f"\nFit Metrics:")
    print(f"  Mean fit: {mean_fit:.3f}")
    print(f"  Std fit: {std_fit:.3f}")

    gini = summary.get('final_gini', 0)
    print(f"\nInequality:")
    print(f"  Gini coefficient: {gini:.3f}")

    print("\n" + "="*60)
    print(f"Run ID: {summary.get('run_id', 'N/A')}")
    print("="*60 + "\n")


def cmd_phase_diagram(args):
    """Generate MU x ALPHA phase diagram."""
    from crucible import ImmutableConfig, ExperimentRunner
    import numpy as np

    # Parse ranges
    if args.quick:
        mu_range = [0.0, 0.5, 1.0]
        alpha_range = [0.0, 0.5, 1.0]
        n_trials = 5
    else:
        mu_range = [float(x) for x in args.mu.split(',')] if args.mu else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        alpha_range = [float(x) for x in args.alpha.split(',')] if args.alpha else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        n_trials = args.trials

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

            cfg = ImmutableConfig(
                MU=mu,
                ALPHA=alpha,
                N_TICKS=3000,
                N_TRIALS=n_trials,
                RANDOM_SEED=42,
                EARLY_STOP=True,
                RESOURCE_MODEL_ENABLED=True,
            )

            runner = ExperimentRunner(cfg)
            trial_results = runner.run_multiple(n_trials=n_trials)

            # Count outcomes
            outcomes = {'healthy': 0, 'convergence': 0, 'monoculture': 0, 'extinction': 0}
            for r in trial_results:
                outcome = r.get('outcome', 'unknown')
                if outcome in outcomes:
                    outcomes[outcome] += 1

            results[(mu, alpha)] = outcomes

            # Show progress
            dominant = max(outcomes, key=outcomes.get)
            print(f"    Dominant: {dominant} ({outcomes[dominant]}/{n_trials})")

    # Generate visualization
    print("\n\nGenerating phase diagram...")
    viz = Visualization()
    fig = viz.plot_phase_diagram(results, mu_range, alpha_range)

    output = args.output or "phase_diagram.png"
    fig.savefig(output, dpi=300, bbox_inches='tight')
    print(f"Phase diagram saved to: {output}")

    # Also save raw data
    data_file = output.replace('.png', '_data.json')
    import json
    serializable_results = {f"{k[0]}_{k[1]}": v for k, v in results.items()}
    with open(data_file, 'w') as f:
        json.dump({
            'mu_range': mu_range,
            'alpha_range': alpha_range,
            'results': serializable_results
        }, f, indent=2)
    print(f"Raw data saved to: {data_file}")


def cmd_thesis(args):
    """Generate thesis results and analysis."""
    from crucible import ImmutableConfig, ExperimentRunner, ParameterSweep
    from crucible.analysis.visualization import Visualization

    print("\n" + "="*60)
    print("CRUCIBLE Thesis Results Generator")
    print("="*60)

    # Run key experiments for thesis
    experiments = {
        'baseline': {'ALPHA': 0.5, 'MU': 0.0, 'NOISE': 0.0},
        'contagion': {'ALPHA': 0.5, 'MU': 0.5, 'NOISE': 0.0},
        'noise': {'ALPHA': 0.5, 'MU': 0.0, 'NOISE': 0.3},
        'full': {'ALPHA': 0.5, 'MU': 0.3, 'NOISE': 0.1},
    }

    if args.experiment:
        experiments = {args.experiment: experiments.get(args.experiment, {})}

    all_results = {}

    for name, params in experiments.items():
        print(f"\n=== Running {name} ===")

        cfg = ImmutableConfig(
            N_TICKS=args.ticks or 5000,
            N_TRIALS=args.trials or 30,
            RANDOM_SEED=42,
            EARLY_STOP=True,
            RESOURCE_MODEL_ENABLED=True,
            **params
        )

        runner = ExperimentRunner(cfg, output_dir=args.output or "data/thesis_results")
        results = runner.run_multiple(n_trials=cfg.N_TRIALS)

        # Aggregate
        outcomes = [r.get('outcome', 'unknown') for r in results]
        outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}

        all_results[name] = {
            'params': params,
            'outcome_distribution': outcome_counts,
            'mean_fit': sum(r.get('final_mean_fit', 0) for r in results) / len(results),
            'survival_rate': sum(r.get('final_active', 0) for r in results) / len(results) / cfg.N_FACTIONS,
        }

        print(f"  Outcomes: {outcome_counts}")
        print(f"  Mean fit: {all_results[name]['mean_fit']:.4f}")

    # Generate summary report
    print("\n\n" + "="*60)
    print("Thesis Results Summary")
    print("="*60)

    for name, data in all_results.items():
        print(f"\n{name.upper()}:")
        print(f"  Parameters: {data['params']}")
        print(f"  Outcomes: {data['outcome_distribution']}")
        print(f"  Mean fit: {data['mean_fit']:.4f}")
        print(f"  Survival rate: {data['survival_rate']*100:.1f}%")

    # Save results
    import json
    output_file = (args.output or "data/thesis_results") + "/thesis_summary.json"
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {output_file}")

    # Generate visualizations if requested
    if args.visualize:
        print("\nGenerating visualizations...")
        viz = Visualization()
        # Add visualization code here
        print("  (Visualizations would be generated here)")


def main():
    parser = argparse.ArgumentParser(
        description="CRUCIBLE: Institutional Competition Simulation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with preset
  crucible run --preset singapore

  # Run parameter sweep
  crucible sweep --experiment mu_alpha_phase

  # Analyze results
  crucible analyze data/sweeps/sweep_*.json --viz phase_diagram

  # Calibrate to data
  crucible calibrate --target healthy_competition

  # Generate report
  crucible report --input results.json --format latex
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run simulation')
    run_parser.add_argument('--preset', '-p', help='Preset configuration')
    run_parser.add_argument('--config', '-c', help='YAML config file')
    run_parser.add_argument('--trials', '-n', type=int, default=1)
    run_parser.add_argument('--ticks', '-t', type=int)
    run_parser.add_argument('--seed', '-s', type=int, default=42)
    run_parser.add_argument('--mu', type=float)
    run_parser.add_argument('--alpha', type=float)
    run_parser.add_argument('--noise', type=float)
    run_parser.add_argument('--drift-var', type=float)
    run_parser.add_argument('--output', '-o', default='data/runs')
    run_parser.add_argument('--verbose', '-v', action='store_true')
    run_parser.add_argument('--quick', '-q', action='store_true',
                           help='Quick mode: Reduce N_TICKS to 500 for faster execution')
    run_parser.add_argument('--parallel', action='store_true',
                           help='Enable parallel execution for multiple trials')
    run_parser.add_argument('--workers', '-w', type=int, default=4,
                           help='Number of parallel workers (default: 4)')
    run_parser.set_defaults(func=cmd_run)
    
    # Sweep command
    sweep_parser = subparsers.add_parser('sweep', help='Parameter sweep')
    sweep_parser.add_argument('--preset', '-p', help='Base preset')
    sweep_parser.add_argument('--experiment', '-e', help='Experiment preset')
    sweep_parser.add_argument('--param', action='append', help='Custom param (e.g., MU=0,0.5,1)')
    sweep_parser.add_argument('--trials', '-n', type=int, default=30)
    sweep_parser.add_argument('--parallel', action='store_true')
    sweep_parser.add_argument('--workers', '-w', type=int, default=4)
    sweep_parser.add_argument('--output', '-o', default='data/sweeps')
    sweep_parser.set_defaults(func=cmd_sweep)
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze results')
    analyze_parser.add_argument('input', help='Input file')
    analyze_parser.add_argument('--group-by', '-g')
    analyze_parser.add_argument('--viz', action='append')
    analyze_parser.add_argument('--report', choices=['latex', 'summary'])
    analyze_parser.add_argument('--output', '-o', default='data/analysis')
    analyze_parser.add_argument('--confidence', type=float, default=0.99)
    analyze_parser.set_defaults(func=cmd_analyze)
    
    # Presets command
    presets_parser = subparsers.add_parser('presets', help='List presets')
    presets_parser.set_defaults(func=cmd_presets)
    
    # Calibrate command
    calib_parser = subparsers.add_parser('calibrate', help='Calibrate parameters')
    calib_parser.add_argument('--target', '-t', default='healthy_competition')
    calib_parser.add_argument('--data-file', '-d')
    calib_parser.add_argument('--params', '-p')
    calib_parser.add_argument('--method', choices=['differential_evolution', 'nelder_mead'], 
                             default='differential_evolution')
    calib_parser.add_argument('--iterations', '-i', type=int, default=50)
    calib_parser.add_argument('--ticks', type=int, default=3000)
    calib_parser.set_defaults(func=cmd_calibrate)
    
    # Report command
    report_parser = subparsers.add_parser('report', help='Generate report')
    report_parser.add_argument('--input', '-i')
    report_parser.add_argument('--format', '-f', choices=['latex', 'summary'], default='summary')
    report_parser.add_argument('--name', '-n', default='report')
    report_parser.add_argument('--output', '-o', default='data/reports')
    report_parser.set_defaults(func=cmd_report)
    
    # Plugins command
    plugins_parser = subparsers.add_parser('plugins', help='Manage plugins')
    plugins_parser.add_argument('--list', '-l', action='store_true')
    plugins_parser.add_argument('--discover', '-d', action='store_true')
    plugins_parser.set_defaults(func=cmd_plugins)
    
    # Meta-analysis command
    meta_parser = subparsers.add_parser('meta', help='Meta-analysis')
    meta_parser.add_argument('input', help='Results directory')
    meta_parser.set_defaults(func=cmd_meta)

    # Diagnostic command
    diag_parser = subparsers.add_parser('diagnostic', help='Run diagnostic simulation')
    diag_parser.add_argument('--preset', '-p', help='Preset configuration')
    diag_parser.add_argument('--ticks', '-t', type=int, help='Number of ticks')
    diag_parser.add_argument('--seed', '-s', type=int, default=42, help='Random seed')
    diag_parser.set_defaults(func=cmd_diagnostic)

    # Phase diagram command
    phase_parser = subparsers.add_parser('phase-diagram', help='Generate phase diagram')
    phase_parser.add_argument('--output', '-o', help='Output file')
    phase_parser.add_argument('--mu', help='MU values (comma-separated)')
    phase_parser.add_argument('--alpha', help='ALPHA values (comma-separated)')
    phase_parser.add_argument('--trials', '-n', type=int, default=30, help='Trials per config')
    phase_parser.add_argument('--quick', '-q', action='store_true', help='Quick preview')
    phase_parser.set_defaults(func=cmd_phase_diagram)

    # Thesis command
    thesis_parser = subparsers.add_parser('thesis', help='Generate thesis results')
    thesis_parser.add_argument('--experiment', '-e', help='Specific experiment')
    thesis_parser.add_argument('--ticks', '-t', type=int, default=5000, help='Ticks per run')
    thesis_parser.add_argument('--trials', '-n', type=int, default=30, help='Trials per experiment')
    thesis_parser.add_argument('--output', '-o', help='Output directory')
    thesis_parser.add_argument('--visualize', '-v', action='store_true', help='Generate plots')
    thesis_parser.set_defaults(func=cmd_thesis)

    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    args.func(args)


if __name__ == '__main__':
    main()
