"""
CRUCIBLE Empirical Calibration Extension (Experimental)

Optional extension for calibrating model parameters to empirical data.

WARNING: This is an EXPERIMENTAL feature. It turns the toy model into a more
complex simulator. Reproducibility and simplicity are reduced.

Default: OFF (no auto-calibration ever runs)

Features:
- CalibrationEngine: Uses scipy.optimize for parameter fitting
- Optimizers: differential_evolution (global) + nelder_mead (local refinement)
- Targets: Match user-supplied time-series from CSV
- Metrics: capital_gini, extinction_rate, agenda_std, etc.
- Objective: Minimize weighted MSE on recorded metrics
- Output: Best parameter dict + confidence intervals

Integrates with ExperimentRunner and ParameterSweep.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from pathlib import Path
import threading
import warnings

from scipy.optimize import differential_evolution, minimize, OptimizeResult
from scipy.stats import bootstrap
import pandas as pd

from ..config.config import Config
from ..config.config_new import ImmutableConfig
from ..core.model import Model
from ..experiments.runner import ExperimentRunner


@dataclass
class CalibrationTarget:
    """
    Target time-series for calibration.

    Args:
        name: Metric name (e.g., 'capital_gini', 'extinction_rate')
        values: Time-series values
        weights: Optional per-timestep weights (default: uniform)
        tolerance: Acceptable deviation (for confidence intervals)
    """
    name: str
    values: np.ndarray
    weights: Optional[np.ndarray] = None
    tolerance: float = 0.1

    def __post_init__(self):
        self.values = np.asarray(self.values)
        if self.weights is not None:
            self.weights = np.asarray(self.weights)
        else:
            self.weights = np.ones_like(self.values)


@dataclass
class CalibrationConfig:
    """Configuration for calibration engine."""
    # Optimization
    max_iterations: int = 100
    population_size: int = 15
    tolerance: float = 0.01
    seed: Optional[int] = None

    # Parameter bounds
    param_bounds: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'ALPHA': (0.1, 0.9),
        'MU': (0.0, 1.0),
        'NOISE': (0.0, 0.3),
        'WIN_COST': (0.01, 0.1),
        'LOSE_COST': (0.001, 0.05),
        'YIELD': (0.05, 0.3),
    })

    # Fixed parameters (not optimized)
    fixed_params: Dict[str, Any] = field(default_factory=lambda: {
        'N_POSITIONS': 25,
        'N_FACTIONS': 60,
        'N_TICKS': 1000,
    })

    # Calibration targets
    targets: List[CalibrationTarget] = field(default_factory=list)

    # Weighting for different metrics
    metric_weights: Dict[str, float] = field(default_factory=lambda: {
        'capital_gini': 1.0,
        'extinction_rate': 1.0,
        'agenda_std': 0.5,
        'monoculture_indicator': 0.5,
    })

    # Bootstrap confidence intervals
    n_bootstrap_samples: int = 100
    confidence_level: float = 0.95


class CalibrationEngine:
    """
    Empirical calibration engine using scipy.optimize.

    Uses differential_evolution for global optimization with
    nelder_mead fallback for local refinement.

    Thread-safe and integrates with ExperimentRunner.
    """

    def __init__(self, cfg: Optional[Union[Config, ImmutableConfig]] = None,
                 calib_config: Optional[CalibrationConfig] = None):
        self.base_config = cfg or ImmutableConfig()
        self.calib_config = calib_config or CalibrationConfig()
        self._lock = threading.RLock()

        # Results storage
        self._best_params: Optional[Dict[str, float]] = None
        self._best_score: float = np.inf
        self._optimization_history: List[Dict] = []
        self._confidence_intervals: Dict[str, Tuple[float, float]] = {}
        self._convergence_data: List[float] = []

    def load_targets_from_csv(self, csv_path: str,
                               value_column: str = 'value',
                               time_column: str = 'tick',
                               weight_column: Optional[str] = None) -> CalibrationTarget:
        """
        Load calibration target from CSV file.

        Args:
            csv_path: Path to CSV file
            value_column: Column containing metric values
            time_column: Column containing time indices
            weight_column: Optional column for weights

        Returns:
            CalibrationTarget instance
        """
        df = pd.read_csv(csv_path)
        values = df[value_column].values
        weights = df[weight_column].values if weight_column else None

        # Infer metric name from filename or use generic
        metric_name = Path(csv_path).stem

        target = CalibrationTarget(
            name=metric_name,
            values=values,
            weights=weights
        )
        self.calib_config.targets.append(target)
        return target

    def add_target(self, name: str, values: np.ndarray,
                   weights: Optional[np.ndarray] = None,
                   metric_weight: float = 1.0) -> None:
        """Add a calibration target."""
        target = CalibrationTarget(name=name, values=values, weights=weights)
        self.calib_config.targets.append(target)
        self.calib_config.metric_weights[name] = metric_weight

    def _compute_metrics(self, model: Model) -> Dict[str, np.ndarray]:
        """
        Compute metrics from model run.

        Returns dict of metric_name -> time-series array.
        """
        if not hasattr(model, 'snapshot_log') or not model.snapshot_log:
            return {}

        # Convert snapshot log to DataFrame
        df = pd.DataFrame(model.snapshot_log)

        metrics = {}

        # Capital Gini coefficient
        if 'capital_gini' in self.calib_config.metric_weights:
            gini_values = []
            for snapshot in model.snapshot_log:
                capitals = [f.get('capital', 0) for f in snapshot.get('factions', [])]
                gini = self._compute_gini(capitals)
                gini_values.append(gini)
            metrics['capital_gini'] = np.array(gini_values)

        # Extinction rate (cumulative)
        if 'extinction_rate' in self.calib_config.metric_weights:
            extinction_values = []
            n_initial = len(model.factions) if hasattr(model, 'factions') else 0
            for snapshot in model.snapshot_log:
                extinct = sum(1 for f in snapshot.get('factions', [])
                              if f.get('is_extinct', False))
                rate = extinct / max(n_initial, 1)
                extinction_values.append(rate)
            metrics['extinction_rate'] = np.array(extinction_values)

        # Agenda standard deviation
        if 'agenda_std' in self.calib_config.metric_weights:
            agenda_std_values = []
            for snapshot in model.snapshot_log:
                agendas = [f.get('agenda', 0) for f in snapshot.get('factions', [])]
                agenda_std_values.append(np.std(agendas))
            metrics['agenda_std'] = np.array(agenda_std_values)

        # Monoculture indicator
        if 'monoculture_indicator' in self.calib_config.metric_weights:
            mono_values = []
            for snapshot in model.snapshot_log:
                agendas = [f.get('agenda', 0) for f in snapshot.get('factions', [])]
                # Variance as inverse monoculture indicator
                variance = np.var(agendas)
                mono_values.append(1.0 - variance / 0.25)  # Normalize
            metrics['monoculture_indicator'] = np.array(mono_values)

        return metrics

    def _compute_gini(self, values: np.ndarray) -> float:
        """Compute Gini coefficient."""
        if len(values) == 0 or np.sum(values) == 0:
            return 0.0
        sorted_values = np.sort(values)
        n = len(sorted_values)
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * sorted_values) - (n + 1) * np.sum(sorted_values)) / (n * np.sum(sorted_values))

    def _objective_function(self, param_vector: np.ndarray) -> float:
        """
        Objective function for optimization.

        Computes weighted MSE between simulated and target metrics.
        """
        # Map parameter vector to dict
        param_names = list(self.calib_config.param_bounds.keys())
        params = {name: val for name, val in zip(param_names, param_vector)}

        # Create config with these parameters
        cfg_dict = self.base_config.to_dict() if hasattr(self.base_config, 'to_dict') else {}
        cfg_dict.update(params)
        cfg_dict.update(self.calib_config.fixed_params)

        try:
            cfg = ImmutableConfig.from_dict(cfg_dict)
        except Exception:
            cfg = Config.from_dict(cfg_dict)

        # Run simulation
        seed = self.calib_config.seed if self.calib_config.seed else 42
        model = Model(cfg, seed=seed)
        model.run()

        # Compute metrics
        simulated = self._compute_metrics(model)

        if not simulated:
            return np.inf

        # Compute weighted MSE
        total_mse = 0.0
        total_weight = 0.0

        for target in self.calib_config.targets:
            if target.name not in simulated:
                continue

            sim_values = simulated[target.name]
            metric_weight = self.calib_config.metric_weights.get(target.name, 1.0)

            # Align lengths (truncate to shorter)
            min_len = min(len(sim_values), len(target.values))
            sim_truncated = sim_values[:min_len]
            target_truncated = target.values[:min_len]
            weights_truncated = target.weights[:min_len]

            # Weighted MSE
            squared_errors = (sim_truncated - target_truncated) ** 2
            weighted_mse = np.average(squared_errors, weights=weights_truncated)
            total_mse += metric_weight * weighted_mse
            total_weight += metric_weight

        if total_weight == 0:
            return np.inf

        # Store convergence data
        with self._lock:
            self._convergence_data.append(total_mse / total_weight)

        return total_mse / total_weight

    def calibrate(self, n_trials: int = 1,
                  use_nelder_mead_refinement: bool = True,
                  verbose: bool = True) -> Dict[str, Any]:
        """
        Run calibration optimization.

        Args:
            n_trials: Number of independent optimization runs
            use_nelder_mead_refinement: Refine with Nelder-Mead after DE
            verbose: Print progress

        Returns:
            Dict with best_params, best_score, confidence_intervals, etc.
        """
        if not self.calib_config.targets:
            raise ValueError("No calibration targets specified. "
                             "Add targets with add_target() or load_targets_from_csv().")

        with self._lock:
            self._optimization_history.clear()
            self._convergence_data.clear()

        param_names = list(self.calib_config.param_bounds.keys())
        bounds = [self.calib_config.param_bounds[name] for name in param_names]

        best_result = None
        best_score = np.inf

        for trial in range(n_trials):
            if verbose:
                print(f"Calibration trial {trial + 1}/{n_trials}")

            # Differential evolution (global optimization)
            result = differential_evolution(
                func=self._objective_function,
                bounds=bounds,
                maxiter=self.calib_config.max_iterations,
                popsize=self.calib_config.population_size,
                tol=self.calib_config.tolerance,
                seed=self.calib_config.seed + trial if self.calib_config.seed else None,
                disp=verbose,
                polish=False,  # We'll do Nelder-Mead separately
            )

            # Nelder-Mead refinement (local optimization)
            if use_nelder_mead_refinement:
                if verbose:
                    print("  Refining with Nelder-Mead...")

                nm_result = minimize(
                    fun=self._objective_function,
                    x0=result.x,
                    method='Nelder-Mead',
                    options={'maxiter': self.calib_config.max_iterations // 2},
                )

                if nm_result.fun < result.fun:
                    result = OptimizeResult(
                        x=nm_result.x,
                        fun=nm_result.fun,
                        success=nm_result.success,
                        message=nm_result.message,
                        nfev=nm_result.nfev,
                    )

            # Track best result
            if result.fun < best_score:
                best_score = result.fun
                best_result = result

            # Store in history
            with self._lock:
                self._optimization_history.append({
                    'trial': trial,
                    'params': dict(zip(param_names, result.x)),
                    'score': result.fun,
                    'success': result.success,
                })

        # Extract best parameters
        with self._lock:
            self._best_params = dict(zip(param_names, best_result.x))
            self._best_score = best_result.fun

        # Compute confidence intervals via bootstrap
        if verbose:
            print("Computing confidence intervals...")

        self._compute_confidence_intervals(param_names)

        return self.get_results()

    def _compute_confidence_intervals(self, param_names: List[str]) -> None:
        """Compute confidence intervals using bootstrap."""
        if len(self._optimization_history) < 2:
            return

        # Extract parameter values from optimization history
        param_arrays = []
        for history_entry in self._optimization_history:
            param_arrays.append([history_entry['params'][name] for name in param_names])

        param_arrays = np.array(param_arrays)

        # Bootstrap confidence intervals
        with self._lock:
            for i, name in enumerate(param_names):
                values = param_arrays[:, i]
                try:
                    # Simple percentile-based CI
                    lower = np.percentile(values, (1 - self.calib_config.confidence_level) / 2 * 100)
                    upper = np.percentile(values, (1 + self.calib_config.confidence_level) / 2 * 100)
                    self._confidence_intervals[name] = (lower, upper)
                except Exception:
                    # Fallback to simple std-based CI
                    std = np.std(values)
                    mean = np.mean(values)
                    self._confidence_intervals[name] = (mean - 1.96 * std, mean + 1.96 * std)

    def get_results(self) -> Dict[str, Any]:
        """Get calibration results."""
        with self._lock:
            return {
                'best_params': self._best_params.copy() if self._best_params else None,
                'best_score': self._best_score,
                'confidence_intervals': self._confidence_intervals.copy(),
                'optimization_history': self._optimization_history.copy(),
                'convergence': self._convergence_data.copy(),
                'n_targets': len(self.calib_config.targets),
                'targets': [t.name for t in self.calib_config.targets],
            }

    def get_calibrated_config(self) -> ImmutableConfig:
        """
        Get ImmutableConfig with calibrated parameters.

        Returns config with best_params applied to base config.
        """
        if self._best_params is None:
            raise ValueError("No calibration results available. Run calibrate() first.")

        cfg_dict = self.base_config.to_dict() if hasattr(self.base_config, 'to_dict') else {}
        cfg_dict.update(self._best_params)

        return ImmutableConfig.from_dict(cfg_dict)

    def plot_convergence(self, ax=None):
        """Plot optimization convergence."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots()

        ax.plot(self._convergence_data, marker='o', markersize=3)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Objective (Weighted MSE)')
        ax.set_title('Calibration Convergence')
        ax.grid(True, alpha=0.3)

        return ax


class CalibrationExperimentRunner:
    """
    Experiment runner with integrated calibration.

    Wraps ExperimentRunner to add calibration capabilities.
    """

    def __init__(self, cfg: Union[Config, ImmutableConfig],
                 output_dir: Optional[str] = None):
        self.base_config = cfg
        self.output_dir = output_dir
        self.runner = ExperimentRunner(cfg, output_dir)
        self.calibration_engine: Optional[CalibrationEngine] = None

    def run_calibration(self, targets: List[CalibrationTarget],
                        param_bounds: Dict[str, Tuple[float, float]],
                        n_trials: int = 1,
                        verbose: bool = True) -> Dict[str, Any]:
        """
        Run calibration on experiment results.

        Args:
            targets: List of calibration targets
            param_bounds: Parameter bounds for optimization
            n_trials: Number of optimization trials
            verbose: Print progress

        Returns:
            Calibration results dict
        """
        calib_config = CalibrationConfig(
            param_bounds=param_bounds,
            targets=targets,
        )

        self.calibration_engine = CalibrationEngine(self.base_config, calib_config)
        return self.calibration_engine.calibrate(n_trials=n_trials, verbose=verbose)

    def run_calibrated_experiment(self, calibration_results: Dict[str, Any],
                                  n_trials: int = 30,
                                  verbose: bool = True) -> List[Dict]:
        """
        Run experiment with calibrated parameters.

        Args:
            calibration_results: Results from run_calibration()
            n_trials: Number of experiment trials
            verbose: Print progress

        Returns:
            List of experiment summaries
        """
        if 'best_params' not in calibration_results:
            raise ValueError("Invalid calibration results")

        # Create config with calibrated parameters
        cfg_dict = self.base_config.to_dict() if hasattr(self.base_config, 'to_dict') else {}
        cfg_dict.update(calibration_results['best_params'])

        try:
            calibrated_cfg = ImmutableConfig.from_dict(cfg_dict)
        except Exception:
            calibrated_cfg = Config.from_dict(cfg_dict)

        # Update runner with calibrated config
        self.runner.cfg = calibrated_cfg

        return self.runner.run_multiple(n_trials=n_trials, verbose=verbose)


def calibrate_to_csv(csv_paths: Dict[str, str],
                     base_config: Optional[Union[Config, ImmutableConfig]] = None,
                     param_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                     n_trials: int = 1,
                     verbose: bool = True) -> Dict[str, Any]:
    """
    Convenience function to calibrate from CSV files.

    Args:
        csv_paths: Dict mapping metric names to CSV file paths
        base_config: Base configuration to calibrate from
        param_bounds: Parameter bounds (default: standard bounds)
        n_trials: Number of optimization trials
        verbose: Print progress

    Returns:
        Calibration results dict
    """
    engine = CalibrationEngine(base_config)

    # Set parameter bounds
    if param_bounds:
        engine.calib_config.param_bounds = param_bounds

    # Load targets from CSV
    for metric_name, csv_path in csv_paths.items():
        target = engine.load_targets_from_csv(csv_path)
        engine.calib_config.metric_weights[metric_name] = 1.0

    return engine.calibrate(n_trials=n_trials, verbose=verbose)
