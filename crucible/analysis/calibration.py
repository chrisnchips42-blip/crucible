"""
CRUCIBLE Empirical Calibration Tools

Calibrate simulation parameters to match real-world data.
"""

import numpy as np
from scipy.optimize import minimize, differential_evolution
from scipy.stats import ks_2samp
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass


@dataclass
class CalibrationResult:
    """Result of parameter calibration."""
    optimal_params: Dict[str, float]
    fit_score: float
    convergence: bool
    n_iterations: int
    param_bounds: Dict[str, Tuple[float, float]]
    confidence_intervals: Optional[Dict[str, Tuple[float, float]]] = None


class EmpiricalCalibrator:
    """
    Calibrate CRUCIBLE parameters to empirical data.
    
    Supports:
    - Method of moments
    - Maximum likelihood estimation (approximate)
    - Bayesian calibration (ABC-SMC)
    - Multi-objective calibration
    """
    
    def __init__(self, model_factory: Callable, 
                 target_data: Dict[str, np.ndarray],
                 random_seed: int = 42):
        """
        Initialize calibrator.
        
        Args:
            model_factory: Function that creates model from config dict
            target_data: Dict of empirical data arrays
            random_seed: Random seed for reproducibility
        """
        self.model_factory = model_factory
        self.target_data = target_data
        self.rng = np.random.default_rng(random_seed)
        
        # Default parameter bounds
        self.default_bounds = {
            'ALPHA': (0.0, 1.0),
            'MU': (0.0, 1.0),
            'NOISE': (0.0, 0.3),
            'REQ_DRIFT_VAR': (0.0, 0.01),
            'OVERHEAD': (0.001, 0.02),
            'YIELD': (0.05, 0.3),
            'WIN_COST': (0.01, 0.1),
            'LOSE_COST': (0.001, 0.05),
        }
    
    def calibrate(self, param_names: List[str] = None,
                  method: str = 'differential_evolution',
                  n_iterations: int = 100,
                  n_model_runs: int = 10) -> CalibrationResult:
        """
        Calibrate parameters to match target data.
        
        Args:
            param_names: Parameters to calibrate (uses defaults if None)
            method: Optimization method
            n_iterations: Max iterations
            n_model_runs: Runs per evaluation for averaging
        
        Returns:
            CalibrationResult with optimal parameters
        """
        if param_names is None:
            param_names = ['ALPHA', 'MU', 'NOISE']
        
        # Get bounds for selected parameters
        bounds = {k: self.default_bounds[k] for k in param_names if k in self.default_bounds}
        
        if method == 'differential_evolution':
            return self._calibrate_de(bounds, n_iterations, n_model_runs)
        elif method == 'nelder_mead':
            return self._calibrate_nelder_mead(bounds, n_iterations, n_model_runs)
        else:
            return self._calibrate_de(bounds, n_iterations, n_model_runs)
    
    def _calibrate_de(self, bounds: Dict, n_iterations: int,
                      n_model_runs: int) -> CalibrationResult:
        """Calibrate using differential evolution."""
        param_names = list(bounds.keys())
        bound_list = [bounds[k] for k in param_names]
        
        def objective(x):
            params = dict(zip(param_names, x))
            score = self._evaluate_fit(params, n_model_runs)
            return score  # Lower is better
        
        result = differential_evolution(
            objective,
            bound_list,
            maxiter=n_iterations,
            seed=int(self.rng.integers(0, 2**31)),
            polish=True,
        )
        
        optimal_params = dict(zip(param_names, result.x))
        
        return CalibrationResult(
            optimal_params=optimal_params,
            fit_score=result.fun,
            convergence=result.success,
            n_iterations=result.nit,
            param_bounds=bounds,
        )
    
    def _calibrate_nelder_mead(self, bounds: Dict, n_iterations: int,
                                n_model_runs: int) -> CalibrationResult:
        """Calibrate using Nelder-Mead simplex."""
        param_names = list(bounds.keys())
        
        # Start from center of bounds
        x0 = np.array([(bounds[k][0] + bounds[k][1]) / 2 for k in param_names])
        
        def objective(x):
            params = dict(zip(param_names, x))
            return self._evaluate_fit(params, n_model_runs)
        
        result = minimize(
            objective,
            x0,
            method='Nelder-Mead',
            options={'maxiter': n_iterations},
        )
        
        optimal_params = dict(zip(param_names, result.x))
        
        return CalibrationResult(
            optimal_params=optimal_params,
            fit_score=result.fun,
            convergence=result.success,
            n_iterations=result.nit,
            param_bounds=bounds,
        )
    
    def _evaluate_fit(self, params: Dict[str, float], 
                      n_runs: int) -> float:
        """
        Evaluate how well parameters fit target data.
        
        Returns negative log-likelihood (lower is better).
        """
        total_score = 0.0
        n_comparisons = 0
        
        # Run model multiple times for averaging
        simulated_data = {'outcomes': [], 'metrics': []}
        
        for _ in range(n_runs):
            try:
                # Create and run model
                config = {'RANDOM_SEED': int(self.rng.integers(0, 2**31)), **params}
                model = self.model_factory(config)
                summary = model.run()
                
                simulated_data['outcomes'].append(summary.get('outcome', 'unknown'))
                simulated_data['metrics'].append(summary)
                
            except Exception as e:
                # Penalize failed runs
                total_score += 10.0
                n_comparisons += 1
                continue
        
        # Compare outcome distributions
        if 'outcome_distribution' in self.target_data:
            target_outcomes = self.target_data['outcome_distribution']
            sim_outcomes = self._count_outcomes(simulated_data['outcomes'])
            
            for outcome, target_freq in target_outcomes.items():
                sim_freq = sim_outcomes.get(outcome, 0)
                # KL divergence-like penalty
                if target_freq > 0 and sim_freq > 0:
                    total_score += target_freq * np.log(target_freq / sim_freq)
                elif target_freq > 0:
                    total_score += target_freq * 5  # Heavy penalty for missing outcomes
            
            n_comparisons += 1
        
        # Compare metric distributions
        for metric_name, target_values in self.target_data.items():
            if metric_name == 'outcome_distribution':
                continue
            
            sim_values = [
                m.get(metric_name, 0) 
                for m in simulated_data['metrics'] 
                if metric_name in m
            ]
            
            if sim_values and len(target_values) > 0:
                # KS test statistic as distance measure
                ks_stat, _ = ks_2samp(target_values, sim_values)
                total_score += ks_stat
                n_comparisons += 1
        
        return total_score / max(n_comparisons, 1)
    
    def _count_outcomes(self, outcomes: List[str]) -> Dict[str, float]:
        """Count outcome frequencies."""
        counts = {}
        for o in outcomes:
            counts[o] = counts.get(o, 0) + 1
        
        total = len(outcomes)
        return {k: v / total for k, v in counts.items()}
    
    def abc_smc(self, param_names: List[str] = None,
                n_particles: int = 100,
                n_iterations: int = 20,
                tolerance_schedule: str = 'quantile') -> List[Dict]:
        """
        Approximate Bayesian Computation with Sequential Monte Carlo.
        
        Returns posterior samples.
        """
        if param_names is None:
            param_names = ['ALPHA', 'MU']
        
        bounds = {k: self.default_bounds[k] for k in param_names if k in self.default_bounds}
        
        # Initialize particles uniformly
        particles = []
        for _ in range(n_particles):
            particle = {k: self.rng.uniform(*bounds[k]) for k in param_names}
            particles.append(particle)
        
        weights = np.ones(n_particles) / n_particles
        
        # Tolerance schedule
        tolerances = self._get_tolerance_schedule(n_iterations, tolerance_schedule)
        
        posterior_samples = []
        
        for t in range(n_iterations):
            tolerance = tolerances[t]
            new_particles = []
            new_weights = []
            
            for i in range(n_particles):
                # Resample
                idx = self.rng.choice(n_particles, p=weights)
                particle = particles[idx].copy()
                
                # Perturb
                for k in param_names:
                    perturbation = self.rng.normal(0, (bounds[k][1] - bounds[k][0]) * 0.1)
                    particle[k] = np.clip(particle[k] + perturbation, *bounds[k])
                
                # Evaluate
                distance = self._evaluate_fit(particle, n_runs=3)
                
                if distance < tolerance:
                    new_particles.append(particle)
                    new_weights.append(1.0)
            
            if new_particles:
                particles = new_particles
                weights = np.array(new_weights) / sum(new_weights)
                posterior_samples.append({
                    'particles': particles.copy(),
                    'weights': weights.copy(),
                    'tolerance': tolerance,
                })
        
        return posterior_samples
    
    def _get_tolerance_schedule(self, n_iterations: int, 
                                 schedule: str) -> List[float]:
        """Generate tolerance schedule for ABC-SMC."""
        if schedule == 'quantile':
            # Decrease tolerance based on quantiles
            return [1.0 / (i + 1) for i in range(n_iterations)]
        elif schedule == 'exponential':
            # Exponential decay
            return [np.exp(-i / 10) for i in range(n_iterations)]
        else:
            return [1.0 / (i + 1) for i in range(n_iterations)]
    
    def sensitivity_analysis(self, param_name: str,
                             param_range: Tuple[float, float],
                             n_points: int = 20,
                             n_runs: int = 10) -> Dict[str, List]:
        """
        One-at-a-time sensitivity analysis.
        
        Args:
            param_name: Parameter to vary
            param_range: (min, max) range
            n_points: Number of points to evaluate
            n_runs: Runs per point
        
        Returns:
            Dict with parameter values and fit scores
        """
        values = np.linspace(*param_range, n_points)
        scores = []
        
        for val in values:
            params = {param_name: val}
            score = self._evaluate_fit(params, n_runs)
            scores.append(score)
        
        return {
            'parameter': param_name,
            'values': values.tolist(),
            'scores': scores,
        }
    
    def profile_likelihood(self, param_name: str,
                           param_range: Tuple[float, float],
                           n_points: int = 30,
                           optimize_others: bool = True) -> Dict:
        """
        Profile likelihood for a parameter.
        
        Optimizes other parameters at each value of the target parameter.
        """
        values = np.linspace(*param_range, n_points)
        profile = []
        
        for val in values:
            # Fix target parameter, optimize others
            fixed_params = {param_name: val}
            
            # Simple optimization of other parameters
            other_params = [k for k in self.default_bounds if k != param_name]
            
            if optimize_others and other_params:
                # Quick optimization
                best_score = float('inf')
                best_others = {}
                
                for _ in range(20):  # Random restarts
                    candidate = {
                        k: self.rng.uniform(*self.default_bounds[k])
                        for k in other_params
                    }
                    candidate.update(fixed_params)
                    score = self._evaluate_fit(candidate, n_runs=5)
                    
                    if score < best_score:
                        best_score = score
                        best_others = candidate.copy()
                
                profile.append(best_score)
            else:
                score = self._evaluate_fit(fixed_params, n_runs=5)
                profile.append(score)
        
        return {
            'parameter': param_name,
            'values': values.tolist(),
            'profile_likelihood': profile,
        }


def create_calibrator(model_factory: Callable,
                      target_data: Dict[str, np.ndarray]) -> EmpiricalCalibrator:
    """Factory function to create calibrator."""
    return EmpiricalCalibrator(model_factory, target_data)


# Example target data for common calibration scenarios
TARGET_DATA_PRESETS = {
    'healthy_competition': {
        'outcome_distribution': {
            'healthy': 0.6,
            'convergence': 0.25,
            'monoculture': 0.1,
            'extinction': 0.05,
        },
        'final_gini': np.array([0.2, 0.3, 0.25, 0.28, 0.22]),
        'mean_fit': np.array([0.7, 0.75, 0.72, 0.73, 0.71]),
    },
    'entrenched_system': {
        'outcome_distribution': {
            'healthy': 0.1,
            'convergence': 0.2,
            'monoculture': 0.6,
            'extinction': 0.1,
        },
        'final_gini': np.array([0.5, 0.55, 0.52, 0.58, 0.53]),
        'mean_fit': np.array([0.4, 0.45, 0.42, 0.43, 0.41]),
    },
    'volatile_system': {
        'outcome_distribution': {
            'healthy': 0.2,
            'convergence': 0.2,
            'monoculture': 0.2,
            'extinction': 0.4,
        },
        'final_gini': np.array([0.3, 0.4, 0.35, 0.38, 0.32]),
        'mean_fit': np.array([0.5, 0.55, 0.52, 0.53, 0.51]),
    },
}
