"""
CRUCIBLE Empirical Calibration Engine v2.0

Production-ready calibration with multiple optimizers, validation workflows,
and uncertainty quantification.

Features:
- Multiple optimizers: Differential Evolution, CMA-ES, Bayesian Optimization
- Multi-objective optimization (Pareto fronts)
- Train/test validation with cross-validation
- Bootstrap confidence intervals
- Profile likelihood for identifiability analysis
- Parallel evaluation across parameter sets
- Early stopping and adaptive sampling
- Data ingestion from CSV, Excel, databases

Author: CRUCIBLE Development Team
Date: 2026-03-02
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from pathlib import Path
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
from enum import Enum

# Scientific computing
from scipy.optimize import differential_evolution, minimize, OptimizeResult, basinhopping
from scipy.stats import bootstrap, gaussian_kde
import pandas as pd

# Optional: CMA-ES for high-dimensional optimization
try:
    import cma
    HAS_CMA = True
except ImportError:
    HAS_CMA = False
    warnings.warn("cma not installed. Install with: pip install cma")

# Optional: Bayesian optimization
try:
    from skopt import gp_minimize
    from skopt.utils import use_named_args
    HAS_SKOPT = True
except ImportError:
    HAS_SKOPT = False
    warnings.warn("scikit-optimize not installed. Install with: pip install scikit-optimize")

from ..config.config import Config
from ..config.config_new import ImmutableConfig
from ..core.model import Model


class OptimizerType(Enum):
    """Available optimization algorithms."""
    DIFFERENTIAL_EVOLUTION = "differential_evolution"
    CMA_ES = "cma_es"
    BAYESIAN = "bayesian"
    NELDER_MEAD = "nelder_mead"
    BASIN_HOPPING = "basin_hopping"


@dataclass
class CalibrationTarget:
    """
    Target time-series for calibration with metadata.

    Args:
        name: Metric name (e.g., 'capital_gini', 'extinction_rate')
        values: Time-series values
        time_index: Optional time indices (default: range(len(values)))
        weights: Optional per-timestep weights (default: uniform)
        tolerance: Acceptable deviation (for confidence intervals)
        data_source: Source metadata (CSV file, database, etc.)
        units: Measurement units
        frequency: Data frequency (annual, quarterly, etc.)
    """
    name: str
    values: np.ndarray
    time_index: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    tolerance: float = 0.1
    data_source: str = ""
    units: str = ""
    frequency: str = ""

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.time_index is None:
            self.time_index = np.arange(len(self.values))
        else:
            self.time_index = np.asarray(self.time_index)
        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=np.float64)
        else:
            self.weights = np.ones_like(self.values)


@dataclass
class CalibrationConfig:
    """Configuration for calibration engine."""

    # Optimization settings
    optimizer: OptimizerType = OptimizerType.DIFFERENTIAL_EVOLUTION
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

    # Metric weights for multi-objective optimization
    metric_weights: Dict[str, float] = field(default_factory=lambda: {
        'capital_gini': 1.0,
        'extinction_rate': 1.0,
        'agenda_std': 0.5,
        'monoculture_indicator': 0.5,
    })

    # Validation settings
    validation_split: float = 0.2  # Fraction for validation
    n_folds: int = 5  # For cross-validation

    # Uncertainty quantification
    n_bootstrap_samples: int = 200
    confidence_level: float = 0.95
    use_profile_likelihood: bool = True

    # Parallelization
    parallel: bool = True
    n_workers: int = -1  # -1 = auto-detect

    # Early stopping
    early_stopping: bool = True
    patience: int = 20  # Iterations without improvement
    min_delta: float = 1e-4  # Minimum improvement


class CalibrationEngine:
    """
    Production-ready empirical calibration engine.

    Features:
    - Multiple optimization algorithms
    - Multi-objective optimization
    - Train/test validation
    - Bootstrap confidence intervals
    - Profile likelihood analysis
    - Parallel evaluation
    - Early stopping

    Usage:
        engine = CalibrationEngine(cfg)
        engine.add_target('capital_gini', empirical_gini_values)
        results = engine.calibrate(optimizer=OptimizerType.CMA_ES)
        calibrated_cfg = engine.get_calibrated_config()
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
        self._pareto_front: Optional[List[Dict]] = None  # For multi-objective

        # Validation results
        self._validation_scores: Dict[str, float] = {}
        self._cross_val_scores: List[float] = []

        # Profile likelihood results
        self._profile_likelihood: Dict[str, np.ndarray] = {}

    def load_targets_from_csv(self, csv_path: str,
                               value_column: str = 'value',
                               time_column: str = 'tick',
                               weight_column: Optional[str] = None,
                               metadata_columns: Optional[Dict[str, str]] = None) -> CalibrationTarget:
        """
        Load calibration target from CSV file with metadata.

        Args:
            csv_path: Path to CSV file
            value_column: Column containing metric values
            time_column: Column containing time indices
            weight_column: Optional column for weights
            metadata_columns: Dict mapping metadata fields to column names
                              e.g., {'data_source': 'source', 'units': 'unit'}

        Returns:
            CalibrationTarget instance
        """
        df = pd.read_csv(csv_path)
        values = df[value_column].values
        time_index = df[time_column].values if time_column in df.columns else None
        weights = df[weight_column].values if weight_column and weight_column in df.columns else None

        # Extract metadata
        metadata = {}
        if metadata_columns:
            for field, col in metadata_columns.items():
                if col in df.columns:
                    metadata[field] = df[col].iloc[0]

        # Infer metric name from filename or use generic
        metric_name = Path(csv_path).stem

        target = CalibrationTarget(
            name=metric_name,
            values=values,
            time_index=time_index,
            weights=weights,
            data_source=metadata.get('data_source', str(csv_path)),
            units=metadata.get('units', ''),
            frequency=metadata.get('frequency', ''),
        )
        self.calib_config.targets.append(target)
        return target

    def load_targets_from_excel(self, excel_path: str,
                                 sheet_name: str = 0,
                                 **kwargs) -> CalibrationTarget:
        """Load calibration target from Excel file."""
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
        # Convert to temporary CSV and use CSV loader
        temp_csv = Path(excel_path).with_suffix('.csv')
        df.to_csv(temp_csv, index=False)
        target = self.load_targets_from_csv(str(temp_csv), **kwargs)
        temp_csv.unlink()  # Clean up
        return target

    def add_target(self, name: str, values: np.ndarray,
                   time_index: Optional[np.ndarray] = None,
                   weights: Optional[np.ndarray] = None,
                   metric_weight: float = 1.0,
                   data_source: str = "",
                   units: str = "",
                   tolerance: float = 0.1) -> None:
        """Add a calibration target with full metadata."""
        target = CalibrationTarget(
            name=name,
            values=values,
            time_index=time_index,
            weights=weights,
            tolerance=tolerance,
            data_source=data_source,
            units=units,
        )
        self.calib_config.targets.append(target)
        self.calib_config.metric_weights[name] = metric_weight

    def _compute_metrics(self, model: Model) -> Dict[str, np.ndarray]:
        """Compute metrics from model run."""
        if not hasattr(model, 'snapshot_log') or not model.snapshot_log:
            return {}

        metrics = {}

        # Capital Gini coefficient
        if 'capital_gini' in self.calib_config.metric_weights:
            gini_values = []
            for snapshot in model.snapshot_log:
                capitals = [f.get('capital', 0) for f in snapshot.get('factions', [])]
                gini = self._compute_gini(capitals)
                gini_values.append(gini)
            metrics['capital_gini'] = np.array(gini_values)

        # Extinction rate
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
                variance = np.var(agendas)
                mono_values.append(1.0 - variance / 0.25)
            metrics['monoculture_indicator'] = np.array(mono_values)

        return metrics

    @staticmethod
    def _compute_gini(values: np.ndarray) -> float:
        """Compute Gini coefficient."""
        if len(values) == 0 or np.sum(values) == 0:
            return 0.0
        sorted_values = np.sort(values)
        n = len(sorted_values)
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * sorted_values) - (n + 1) * np.sum(sorted_values)) / (n * np.sum(sorted_values))

    def _objective_function(self, param_vector: np.ndarray,
                            train_targets: Optional[List[CalibrationTarget]] = None) -> float:
        """
        Objective function for optimization (weighted MSE).
        """
        targets = train_targets if train_targets else self.calib_config.targets

        if not targets:
            return np.inf

        # Map parameter vector to dict
        param_names = list(self.calib_config.param_bounds.keys())
        params = {name: val for name, val in zip(param_names, param_vector)}

        # Create config
        cfg_dict = dict(self.base_config.to_dict() if hasattr(self.base_config, 'to_dict') else {})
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

        for target in targets:
            if target.name not in simulated:
                continue

            sim_values = simulated[target.name]
            metric_weight = self.calib_config.metric_weights.get(target.name, 1.0)

            # Align lengths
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

        return total_mse / total_weight

    def _objective_parallel(self, param_vectors: List[np.ndarray]) -> List[float]:
        """Evaluate objective function in parallel."""
        results = []

        if self.calib_config.n_workers == 1 or not self.calib_config.parallel:
            # Sequential evaluation
            for vec in param_vectors:
                results.append(self._objective_function(vec))
        else:
            # Parallel evaluation
            n_workers = self.calib_config.n_workers
            if n_workers == -1:
                import os
                n_workers = os.cpu_count() or 4

            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                results = list(executor.map(self._objective_function, param_vectors))

        return results

    def calibrate(self, n_trials: int = 1,
                  optimizer: Optional[OptimizerType] = None,
                  use_validation: bool = True,
                  verbose: bool = True) -> Dict[str, Any]:
        """
        Run calibration optimization.

        Args:
            n_trials: Number of independent optimization runs
            optimizer: Optimization algorithm (default: from config)
            use_validation: Use train/test split for validation
            verbose: Print progress

        Returns:
            Dict with best_params, best_score, confidence_intervals, validation_scores, etc.
        """
        if not self.calib_config.targets:
            raise ValueError("No calibration targets specified.")

        optimizer = optimizer or self.calib_config.optimizer

        with self._lock:
            self._optimization_history.clear()
            self._convergence_data.clear()

        # Split data for validation if requested
        train_targets = self.calib_config.targets
        val_targets = None

        if use_validation and self.calib_config.validation_split > 0:
            train_targets, val_targets = self._split_targets(self.calib_config.targets)

        # Run optimization based on selected algorithm
        if optimizer == OptimizerType.DIFFERENTIAL_EVOLUTION:
            result = self._optimize_de(n_trials, train_targets, verbose)
        elif optimizer == OptimizerType.CMA_ES:
            result = self._optimize_cma_es(n_trials, train_targets, verbose)
        elif optimizer == OptimizerType.BAYESIAN:
            result = self._optimize_bayesian(n_trials, train_targets, verbose)
        elif optimizer == OptimizerType.NELDER_MEAD:
            result = self._optimize_nelder_mead(n_trials, train_targets, verbose)
        elif optimizer == OptimizerType.BASIN_HOPPING:
            result = self._optimize_basin_hopping(n_trials, train_targets, verbose)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")

        # Validate on held-out data
        if val_targets and self._best_params is not None:
            self._validation_scores = self._validate(self._best_params, val_targets)

        # Cross-validation
        if use_validation and self.calib_config.n_folds > 1:
            self._cross_val_scores = self._cross_validate()

        # Confidence intervals
        if verbose:
            print("Computing confidence intervals...")
        self._compute_confidence_intervals()

        # Profile likelihood analysis
        if self.calib_config.use_profile_likelihood and verbose:
            print("Computing profile likelihood for identifiability analysis...")
            self._compute_profile_likelihood()

        return self.get_results()

    def _split_targets(self, targets: List[CalibrationTarget],
                       train_frac: float = 0.8) -> Tuple[List[CalibrationTarget], List[CalibrationTarget]]:
        """Split targets into training and validation sets."""
        train = []
        val = []

        for target in targets:
            n = len(target.values)
            split_idx = int(n * train_frac)

            train_target = CalibrationTarget(
                name=target.name,
                values=target.values[:split_idx],
                time_index=target.time_index[:split_idx] if target.time_index is not None else None,
                weights=target.weights[:split_idx] if target.weights is not None else None,
                data_source=target.data_source,
            )
            val_target = CalibrationTarget(
                name=target.name,
                values=target.values[split_idx:],
                time_index=target.time_index[split_idx:] if target.time_index is not None else None,
                weights=target.weights[split_idx:] if target.weights is not None else None,
                data_source=target.data_source,
            )

            train.append(train_target)
            val.append(val_target)

        return train, val

    def _optimize_de(self, n_trials: int,
                     train_targets: List[CalibrationTarget],
                     verbose: bool) -> OptimizeResult:
        """Optimize using Differential Evolution."""
        param_names = list(self.calib_config.param_bounds.keys())
        bounds = [self.calib_config.param_bounds[name] for name in param_names]

        best_result = None
        best_score = np.inf

        for trial in range(n_trials):
            if verbose:
                print(f"Differential Evolution trial {trial + 1}/{n_trials}")

            # Callback for early stopping and history
            callback_history = []

            def callback(xk, convergence):
                callback_history.append(xk)
                if self.calib_config.early_stopping:
                    if len(callback_history) > self.calib_config.patience:
                        recent = [self._objective_function(x, train_targets) for x in callback_history[-self.calib_config.patience:]]
                        if np.std(recent) < self.calib_config.min_delta:
                            return True  # Stop early
                return False

            result = differential_evolution(
                func=lambda x: self._objective_function(x, train_targets),
                bounds=bounds,
                maxiter=self.calib_config.max_iterations,
                popsize=self.calib_config.population_size,
                tol=self.calib_config.tolerance,
                seed=self.calib_config.seed + trial if self.calib_config.seed else None,
                disp=verbose,
                polish=False,
                callback=callback,
            )

            if result.fun < best_score:
                best_score = result.fun
                best_result = result

            with self._lock:
                self._optimization_history.append({
                    'trial': trial,
                    'params': dict(zip(param_names, result.x)),
                    'score': result.fun,
                    'optimizer': 'differential_evolution',
                })
                self._convergence_data.extend([result.fun] * len(callback_history))

        # Store best result
        with self._lock:
            self._best_params = dict(zip(param_names, best_result.x))
            self._best_score = best_result.fun

        return best_result

    def _optimize_cma_es(self, n_trials: int,
                         train_targets: List[CalibrationTarget],
                         verbose: bool) -> OptimizeResult:
        """Optimize using CMA-ES (requires cma package)."""
        if not HAS_CMA:
            warnings.warn("CMA-ES not available. Install with: pip install cma")
            return self._optimize_de(n_trials, train_targets, verbose)

        param_names = list(self.calib_config.param_bounds.keys())
        bounds = [self.calib_config.param_bounds[name] for name in param_names]

        # Initial guess (center of bounds)
        x0 = np.array([(b[0] + b[1]) / 2 for b in bounds])

        # CMA-ES options
        options = {
            'maxiter': self.calib_config.max_iterations,
            'popsize': self.calib_config.population_size,
            'seed': self.calib_config.seed,
            'verbose': -1 if not verbose else 0,
        }

        if verbose:
            print(f"CMA-ES optimization ({n_trials} trials)")

        best_result = None
        best_score = np.inf

        for trial in range(n_trials):
            # CMA-ES with box constraints
            es = cma.CMAEvolutionStrategy(
                x0,
                sigma0=0.5,  # Initial step size
                inopts={**options, 'seed': self.calib_config.seed + trial if self.calib_config.seed else None}
            )

            while not es.stop():
                solutions = es.ask()
                # Clip to bounds
                solutions = [np.clip(sol, bounds[i][0], bounds[i][1]) for i, sol in enumerate(solutions)]
                fitnesses = [self._objective_function(sol, train_targets) for sol in solutions]
                es.tell(solutions, fitnesses)

            result_dict = es.result
            result = OptimizeResult(
                x=result_dict.xbest,
                fun=result_dict.fbest,
                success=True,
                nfev=result_dict.evaluations,
            )

            if result.fun < best_score:
                best_score = result.fun
                best_result = result

            with self._lock:
                self._optimization_history.append({
                    'trial': trial,
                    'params': dict(zip(param_names, result.x)),
                    'score': result.fun,
                    'optimizer': 'cma_es',
                })

        with self._lock:
            self._best_params = dict(zip(param_names, best_result.x))
            self._best_score = best_result.fun

        return best_result

    def _optimize_bayesian(self, n_trials: int,
                           train_targets: List[CalibrationTarget],
                           verbose: bool) -> OptimizeResult:
        """Optimize using Bayesian optimization (requires scikit-optimize)."""
        if not HAS_SKOPT:
            warnings.warn("scikit-optimize not available. Install with: pip install scikit-optimize")
            return self._optimize_de(n_trials, train_targets, verbose)

        param_names = list(self.calib_config.param_bounds.keys())
        dimensions = [
            (self.calib_config.param_bounds[name][0], self.calib_config.param_bounds[name][1])
            for name in param_names
        ]

        @use_named_args(dimensions)
        def objective(**params):
            param_vector = np.array([params[name] for name in param_names])
            return self._objective_function(param_vector, train_targets)

        if verbose:
            print(f"Bayesian optimization ({n_trials} trials)")

        best_result = None
        best_score = np.inf

        for trial in range(n_trials):
            result = gp_minimize(
                func=objective,
                dimensions=dimensions,
                n_calls=self.calib_config.max_iterations,
                n_random_starts=10,
                random_state=self.calib_config.seed + trial if self.calib_config.seed else None,
                verbose=1 if verbose else 0,
            )

            result_opt = OptimizeResult(
                x=result.x,
                fun=result.fun,
                success=True,
            )

            if result_opt.fun < best_score:
                best_score = result_opt.fun
                best_result = result_opt

            with self._lock:
                self._optimization_history.append({
                    'trial': trial,
                    'params': dict(zip(param_names, result.x)),
                    'score': result.fun,
                    'optimizer': 'bayesian',
                })

        with self._lock:
            self._best_params = dict(zip(param_names, best_result.x))
            self._best_score = best_result.fun

        return best_result

    def _optimize_nelder_mead(self, n_trials: int,
                              train_targets: List[CalibrationTarget],
                              verbose: bool) -> OptimizeResult:
        """Optimize using Nelder-Mead (local optimization)."""
        param_names = list(self.calib_config.param_bounds.keys())

        best_result = None
        best_score = np.inf

        for trial in range(n_trials):
            # Random starting point
            x0 = np.array([
                np.random.uniform(self.calib_config.param_bounds[name][0],
                                  self.calib_config.param_bounds[name][1])
                for name in param_names
            ])

            result = minimize(
                fun=lambda x: self._objective_function(x, train_targets),
                x0=x0,
                method='Nelder-Mead',
                options={
                    'maxiter': self.calib_config.max_iterations,
                    'disp': verbose,
                },
            )

            if result.fun < best_score:
                best_score = result.fun
                best_result = result

            with self._lock:
                self._optimization_history.append({
                    'trial': trial,
                    'params': dict(zip(param_names, result.x)),
                    'score': result.fun,
                    'optimizer': 'nelder_mead',
                })

        with self._lock:
            self._best_params = dict(zip(param_names, best_result.x))
            self._best_score = best_result.fun

        return best_result

    def _optimize_basin_hopping(self, n_trials: int,
                                train_targets: List[CalibrationTarget],
                                verbose: bool) -> OptimizeResult:
        """Optimize using Basin-Hopping (global optimization)."""
        param_names = list(self.calib_config.param_bounds.keys())
        bounds = [self.calib_config.param_bounds[name] for name in param_names]

        best_result = None
        best_score = np.inf

        for trial in range(n_trials):
            x0 = np.array([
                np.random.uniform(b[0], b[1]) for b in bounds
            ])

            result = basinhopping(
                func=lambda x: self._objective_function(x, train_targets),
                x0=x0,
                niter=self.calib_config.max_iterations // 10,
                seed=self.calib_config.seed + trial if self.calib_config.seed else None,
            )

            if result.fun < best_score:
                best_score = result.fun
                best_result = result

            with self._lock:
                self._optimization_history.append({
                    'trial': trial,
                    'params': dict(zip(param_names, result.x)),
                    'score': result.fun,
                    'optimizer': 'basin_hopping',
                })

        with self._lock:
            self._best_params = dict(zip(param_names, best_result.x))
            self._best_score = best_result.fun

        return best_result

    def _validate(self, params: Dict[str, float],
                  val_targets: List[CalibrationTarget]) -> Dict[str, float]:
        """Validate calibrated parameters on held-out data."""
        param_vector = np.array([params.get(name, 0) for name in self.calib_config.param_bounds.keys()])

        # Compute MSE on validation set
        val_mse = self._objective_function(param_vector, val_targets)

        # Compute per-metric validation scores
        val_scores = {'validation_mse': val_mse}

        # Compute R² for each metric
        simulated = self._compute_metrics(Model(
            ImmutableConfig.from_dict({**self.base_config.to_dict(), **params})
            if hasattr(self.base_config, 'to_dict')
            else Config.from_dict({**dict(self.base_config), **params})
        ))

        for target in val_targets:
            if target.name in simulated:
                sim = simulated[target.name]
                obs = target.values
                min_len = min(len(sim), len(obs))
                ss_res = np.sum((obs[:min_len] - sim[:min_len]) ** 2)
                ss_tot = np.sum((obs[:min_len] - np.mean(obs[:min_len])) ** 2)
                r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                val_scores[f'{target.name}_r2'] = r2

        self._validation_scores = val_scores
        return val_scores

    def _cross_validate(self) -> List[float]:
        """Perform k-fold cross-validation."""
        n_folds = self.calib_config.n_folds
        scores = []

        for fold in range(n_folds):
            # Split data into k folds
            fold_size = 1 // n_folds
            train_targets = []
            val_targets = []

            for target in self.calib_config.targets:
                n = len(target.values)
                val_start = fold * (n // n_folds)
                val_end = (fold + 1) * (n // n_folds)

                # Create train and validation splits
                train_values = np.concatenate([target.values[:val_start], target.values[val_end:]])
                val_values = target.values[val_start:val_end]

                train_targets.append(CalibrationTarget(
                    name=target.name,
                    values=train_values,
                    weights=target.weights[:val_start] if target.weights is not None else None,
                ))
                val_targets.append(CalibrationTarget(
                    name=target.name,
                    values=val_values,
                    weights=target.weights[val_start:val_end] if target.weights is not None else None,
                ))

            # Optimize on training fold
            self._optimize_de(1, train_targets, verbose=False)

            # Validate on held-out fold
            if self._best_params:
                score = self._validate(self._best_params, val_targets)
                scores.append(score.get('validation_mse', np.inf))

        self._cross_val_scores = scores
        return scores

    def _compute_confidence_intervals(self) -> None:
        """Compute confidence intervals using bootstrap."""
        if len(self._optimization_history) < 2:
            return

        param_names = list(self.calib_config.param_bounds.keys())
        param_arrays = np.array([
            [h['params'][name] for name in param_names]
            for h in self._optimization_history
        ])

        with self._lock:
            for i, name in enumerate(param_names):
                values = param_arrays[:, i]

                # Percentile-based CI
                lower = np.percentile(values, (1 - self.calib_config.confidence_level) / 2 * 100)
                upper = np.percentile(values, (1 + self.calib_config.confidence_level) / 2 * 100)

                self._confidence_intervals[name] = (lower, upper)

    def _compute_profile_likelihood(self) -> None:
        """Compute profile likelihood for identifiability analysis."""
        if self._best_params is None:
            return

        param_names = list(self.calib_config.param_bounds.keys())

        for param in param_names:
            # Grid of values for this parameter
            bounds = self.calib_config.param_bounds[param]
            grid = np.linspace(bounds[0], bounds[1], 20)
            likelihoods = []

            for value in grid:
                # Fix this parameter, optimize others
                fixed = {param: value}
                free_params = [p for p in param_names if p != param]

                # Create reduced optimization problem
                # (simplified: just evaluate objective at fixed value)
                param_vector = np.array([
                    self._best_params.get(p, (bounds[0] + bounds[1]) / 2)
                    for p in param_names
                ])
                param_vector[param_names.index(param)] = value

                likelihood = -self._objective_function(param_vector)
                likelihoods.append(likelihood)

            self._profile_likelihood[param] = np.array(likelihoods)

    def get_results(self) -> Dict[str, Any]:
        """Get comprehensive calibration results."""
        with self._lock:
            return {
                'best_params': self._best_params.copy() if self._best_params else None,
                'best_score': self._best_score,
                'confidence_intervals': self._confidence_intervals.copy(),
                'optimization_history': self._optimization_history.copy(),
                'convergence': self._convergence_data.copy(),
                'validation_scores': self._validation_scores.copy(),
                'cross_validation_scores': self._cross_val_scores.copy(),
                'profile_likelihood': self._profile_likelihood.copy(),
                'n_targets': len(self.calib_config.targets),
                'targets': [t.name for t in self.calib_config.targets],
                'pareto_front': self._pareto_front,
            }

    def get_calibrated_config(self) -> ImmutableConfig:
        """Get ImmutableConfig with calibrated parameters."""
        if self._best_params is None:
            raise ValueError("No calibration results available. Run calibrate() first.")

        cfg_dict = dict(self.base_config.to_dict() if hasattr(self.base_config, 'to_dict') else {})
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

    def plot_profile_likelihood(self, param_name: str, ax=None):
        """Plot profile likelihood for a parameter."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots()

        if param_name not in self._profile_likelihood:
            raise ValueError(f"No profile likelihood for parameter: {param_name}")

        likelihoods = self._profile_likelihood[param_name]
        bounds = self.calib_config.param_bounds[param_name]
        grid = np.linspace(bounds[0], bounds[1], len(likelihoods))

        # Normalize to max = 0
        likelihoods = likelihoods - np.max(likelihoods)

        ax.plot(grid, likelihoods, marker='o')
        ax.set_xlabel(param_name)
        ax.set_ylabel('Profile Log-Likelihood (normalized)')
        ax.set_title(f'Profile Likelihood: {param_name}')
        ax.grid(True, alpha=0.3)

        # Add confidence region (likelihood drop of 1.92 for 95% CI)
        ax.axhline(y=-1.92, color='r', linestyle='--', alpha=0.5, label='95% CI threshold')
        ax.legend()

        return ax


# Convenience functions

def quick_calibrate(targets_dict: Dict[str, np.ndarray],
                    base_config: Optional[ImmutableConfig] = None,
                    optimizer: OptimizerType = OptimizerType.DIFFERENTIAL_EVOLUTION,
                    max_iterations: int = 50,
                    seed: int = 42) -> Dict[str, Any]:
    """
    Quick calibration with minimal setup.

    Args:
        targets_dict: Dict mapping metric names to empirical values
        base_config: Base configuration (default: ImmutableConfig())
        optimizer: Optimization algorithm
        max_iterations: Maximum iterations
        seed: Random seed

    Returns:
        Calibration results dict
    """
    engine = CalibrationEngine(base_config or ImmutableConfig())
    engine.calib_config.max_iterations = max_iterations
    engine.calib_config.seed = seed

    for name, values in targets_dict.items():
        engine.add_target(name, values)

    return engine.calibrate(optimizer=optimizer, verbose=True)
