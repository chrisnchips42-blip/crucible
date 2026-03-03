"""
CRUCIBLE Analysis Module
Statistical tests, phase diagrams, and outcome classification.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from scipy import stats
from dataclasses import dataclass
import json


@dataclass
class StatisticalTestResult:
    """Result of a statistical comparison."""
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    effect_size: Optional[float] = None
    confidence_level: float = 0.99


class Analyzer:
    """
    Statistical analysis for CRUCIBLE experiments.
    
    Provides:
    - Mann-Whitney U tests (non-parametric)
    - Kolmogorov-Smirnov tests (distribution comparison)
    - Phase diagram generation
    - Outcome classification
    - Confidence interval estimation
    """
    
    def __init__(self, confidence_level: float = 0.99):
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
    
    def mann_whitney(self, sample1: np.ndarray, sample2: np.ndarray,
                     alternative: str = 'two-sided') -> StatisticalTestResult:
        """
        Perform Mann-Whitney U test (Wilcoxon rank-sum test).
        
        Tests whether two independent samples come from the same distribution.
        Does not assume normality.
        
        Args:
            sample1: First sample
            sample2: Second sample
            alternative: 'two-sided', 'less', or 'greater'
        
        Returns:
            StatisticalTestResult with U statistic and p-value
        """
        statistic, p_value = stats.mannwhitneyu(
            sample1, sample2, alternative=alternative
        )
        
        # Calculate effect size (rank-biserial correlation)
        n1, n2 = len(sample1), len(sample2)
        effect_size = 1 - (2 * statistic) / (n1 * n2)
        
        return StatisticalTestResult(
            test_name='mann_whitney_u',
            statistic=statistic,
            p_value=p_value,
            significant=p_value < self.alpha,
            effect_size=effect_size,
            confidence_level=self.confidence_level,
        )
    
    def kolmogorov_smirnov(self, sample1: np.ndarray, 
                           sample2: np.ndarray) -> StatisticalTestResult:
        """
        Perform Kolmogorov-Smirnov two-sample test.
        
        Tests whether two samples come from the same continuous distribution.
        Sensitive to both location and shape differences.
        
        Args:
            sample1: First sample
            sample2: Second sample
        
        Returns:
            StatisticalTestResult with D statistic and p-value
        """
        statistic, p_value = stats.ks_2samp(sample1, sample2)
        
        return StatisticalTestResult(
            test_name='kolmogorov_smirnov',
            statistic=statistic,
            p_value=p_value,
            significant=p_value < self.alpha,
            confidence_level=self.confidence_level,
        )
    
    def compare_outcomes(self, results1: List[Dict], results2: List[Dict],
                         metric: str = 'final_mean_fit') -> Dict[str, StatisticalTestResult]:
        """
        Compare two sets of experiment results across multiple metrics.
        
        Args:
            results1: List of result dicts from first condition
            results2: List of result dicts from second condition
            metric: Primary metric to compare
        
        Returns:
            Dict with test results for each metric
        """
        # Extract metric values
        values1 = np.array([r.get(metric, 0) for r in results1 if 'error' not in r])
        values2 = np.array([r.get(metric, 0) for r in results2 if 'error' not in r])
        
        # Also compare secondary metrics
        secondary_metrics = ['final_active', 'final_gini', 'mean_fit_over_time', 'monoculture_fraction']
        
        test_results = {}
        
        # Primary metric
        test_results[metric] = self.mann_whitney(values1, values2)
        
        # Secondary metrics
        for m in secondary_metrics:
            v1 = np.array([r.get(m, 0) for r in results1 if 'error' not in r])
            v2 = np.array([r.get(m, 0) for r in results2 if 'error' not in r])
            
            if len(v1) > 0 and len(v2) > 0:
                test_results[m] = self.mann_whitney(v1, v2)
        
        # Outcome distribution comparison
        outcomes1 = [r.get('outcome', 'unknown') for r in results1 if 'error' not in r]
        outcomes2 = [r.get('outcome', 'unknown') for r in results2 if 'error' not in r]
        
        # Chi-square test for outcome categories
        test_results['outcome_distribution'] = self._chi_square_outcomes(
            outcomes1, outcomes2
        )
        
        return test_results
    
    def _chi_square_outcomes(self, outcomes1: List[str], 
                             outcomes2: List[str]) -> StatisticalTestResult:
        """Chi-square test for outcome category distributions."""
        categories = ['extinction', 'monoculture', 'convergence', 'healthy', 'unknown']
        
        # Count frequencies
        counts1 = [outcomes1.count(cat) for cat in categories]
        counts2 = [outcomes2.count(cat) for cat in categories]
        
        # Create contingency table
        contingency = np.array([counts1, counts2])
        
        # Chi-square test
        try:
            statistic, p_value, dof, expected = stats.chi2_contingency(contingency)
        except ValueError:
            # Handle edge cases (e.g., all zeros)
            return StatisticalTestResult(
                test_name='chi_square_outcomes',
                statistic=0,
                p_value=1.0,
                significant=False,
                confidence_level=self.confidence_level,
            )
        
        return StatisticalTestResult(
            test_name='chi_square_outcomes',
            statistic=statistic,
            p_value=p_value,
            significant=p_value < self.alpha,
            confidence_level=self.confidence_level,
        )
    
    def phase_diagram(self, sweep_results: List[Dict],
                      x_param: str, y_param: str,
                      outcome_metric: str = 'outcome') -> Dict:
        """
        Generate phase diagram data from sweep results.
        
        Args:
            sweep_results: Results from parameter sweep
            x_param: Parameter for x-axis
            y_param: Parameter for y-axis
            outcome_metric: Metric to visualize
        
        Returns:
            Dict with grid data for plotting
        """
        # Group by parameter combinations
        grid = {}
        
        for result in sweep_results:
            if 'error' in result:
                continue
            
            params = result.get('sweep_params', {})
            x_val = params.get(x_param)
            y_val = params.get(y_param)
            
            if x_val is None or y_val is None:
                continue
            
            key = (x_val, y_val)
            
            if key not in grid:
                grid[key] = {
                    'outcomes': [],
                    'values': [],
                }
            
            grid[key]['outcomes'].append(result.get(outcome_metric, 'unknown'))
            
            # Store numeric value for averaging
            if outcome_metric in result:
                grid[key]['values'].append(result[outcome_metric])
        
        # Aggregate
        phase_data = {
            'x_values': sorted(set(k[0] for k in grid.keys())),
            'y_values': sorted(set(k[1] for k in grid.keys())),
            'outcome_matrix': [],
            'value_matrix': [],
            'count_matrix': [],
        }
        
        for y in phase_data['y_values']:
            outcome_row = []
            value_row = []
            count_row = []
            
            for x in phase_data['x_values']:
                key = (x, y)
                
                if key in grid:
                    outcomes = grid[key]['outcomes']
                    values = grid[key]['values']
                    
                    # Most common outcome
                    if outcomes:
                        outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
                        dominant = max(outcome_counts, key=outcome_counts.get)
                        outcome_row.append(dominant)
                    else:
                        outcome_row.append('unknown')
                    
                    # Mean value (only numeric values)
                    numeric_values = [v for v in values if isinstance(v, (int, float))]
                    value_row.append(np.mean(numeric_values) if numeric_values else 0)
                    count_row.append(len(outcomes))
                else:
                    outcome_row.append('unknown')
                    value_row.append(np.nan)
                    count_row.append(0)
            
            phase_data['outcome_matrix'].append(outcome_row)
            phase_data['value_matrix'].append(value_row)
            phase_data['count_matrix'].append(count_row)
        
        return phase_data
    
    def confidence_intervals(self, values: np.ndarray,
                             n_bootstrap: int = 1000) -> Dict[str, float]:
        """
        Calculate bootstrap confidence intervals.
        
        Args:
            values: Sample values
            n_bootstrap: Number of bootstrap samples
        
        Returns:
            Dict with mean, std, CI lower, CI upper
        """
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        
        # Bootstrap
        bootstrap_means = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(values, size=len(values), replace=True)
            bootstrap_means.append(np.mean(sample))
        
        bootstrap_means = np.array(bootstrap_means)
        
        ci_lower = np.percentile(bootstrap_means, 100 * self.alpha / 2)
        ci_upper = np.percentile(bootstrap_means, 100 * (1 - self.alpha / 2))
        
        return {
            'mean': mean,
            'std': std,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'confidence_level': self.confidence_level,
            'n_bootstrap': n_bootstrap,
        }
    
    def analyze_sweep(self, sweep_results: List[Dict],
                      group_by: List[str]) -> pd.DataFrame:
        """
        Analyze sweep results grouped by parameters.
        
        Args:
            sweep_results: Results from parameter sweep
            group_by: Parameters to group by
        
        Returns:
            DataFrame with aggregated statistics
        """
        # Flatten results
        flat_data = []
        for r in sweep_results:
            if 'error' in r:
                continue
            
            row = {**r.get('sweep_params', {})}
            row['outcome'] = r.get('outcome', 'unknown')
            row['final_active'] = r.get('final_active', 0)
            row['final_mean_fit'] = r.get('final_mean_fit', 0)
            row['final_gini'] = r.get('final_gini', 0)
            row['mean_fit_over_time'] = r.get('mean_fit_over_time', 0)
            row['seed'] = r.get('seed', 0)
            flat_data.append(row)
        
        if not flat_data:
            return pd.DataFrame()
        
        df = pd.DataFrame(flat_data)
        
        # Group and aggregate
        if group_by:
            agg_df = df.groupby(group_by).agg({
                'final_active': ['mean', 'std', 'count'],
                'final_mean_fit': ['mean', 'std'],
                'final_gini': ['mean', 'std'],
                'mean_fit_over_time': ['mean', 'std'],
            }).round(4)
            
            # Add outcome mode
            def mode_outcome(x):
                return x.mode().iloc[0] if len(x) > 0 else 'unknown'
            
            outcome_mode = df.groupby(group_by)['outcome'].agg(mode_outcome)
            agg_df['outcome_mode'] = outcome_mode
            
            return agg_df
        
        return df.describe()
    
    def detect_phase_transition(self, sweep_results: List[Dict],
                                 param: str,
                                 metric: str = 'final_mean_fit',
                                 threshold: float = 0.5) -> Optional[Dict]:
        """
        Detect phase transition points in parameter sweep.
        
        Args:
            sweep_results: Results from parameter sweep
            param: Parameter to analyze
            metric: Metric to track
            threshold: Threshold for detecting transition
        
        Returns:
            Dict with transition point information
        """
        # Group by parameter value
        param_values = {}
        
        for r in sweep_results:
            if 'error' in r:
                continue
            
            params = r.get('sweep_params', {})
            p_val = params.get(param)
            
            if p_val is not None:
                if p_val not in param_values:
                    param_values[p_val] = []
                param_values[p_val].append(r.get(metric, 0))
        
        if not param_values:
            return None
        
        # Calculate means
        sorted_params = sorted(param_values.keys())
        means = [np.mean(param_values[p]) for p in sorted_params]
        
        # Detect largest jump
        max_jump = 0
        transition_point = None
        
        for i in range(1, len(means)):
            jump = abs(means[i] - means[i-1])
            if jump > max_jump:
                max_jump = jump
                transition_point = (sorted_params[i-1] + sorted_params[i]) / 2
        
        return {
            'parameter': param,
            'metric': metric,
            'transition_point': transition_point,
            'jump_magnitude': max_jump,
            'param_range': (sorted_params[0], sorted_params[-1]),
        }


def load_sweep_results(path: str) -> List[Dict]:
    """Load sweep results from JSON file."""
    with open(path, 'r') as f:
        data = json.load(f)
    
    if 'results' in data:
        return data['results']
    return data


def analyze_experiment(results: List[Dict], 
                       confidence_level: float = 0.99) -> Dict[str, Any]:
    """
    Convenience function for analyzing experiment results.
    
    Args:
        results: List of experiment result dicts
        confidence_level: Confidence level for statistical tests
    
    Returns:
        Dict with analysis results
    """
    analyzer = Analyzer(confidence_level=confidence_level)
    
    # Basic statistics
    n_runs = len([r for r in results if 'error' not in r])
    
    # Outcome distribution
    outcomes = [r.get('outcome', 'unknown') for r in results if 'error' not in r]
    outcome_counts = {o: outcomes.count(o) for o in set(outcomes)}
    
    # Metric statistics
    metrics = ['final_active', 'final_mean_fit', 'final_gini', 'mean_fit_over_time']
    metric_stats = {}
    
    for m in metrics:
        values = np.array([r.get(m, 0) for r in results if 'error' not in r])
        if len(values) > 0:
            metric_stats[m] = analyzer.confidence_intervals(values)
    
    return {
        'n_runs': n_runs,
        'outcome_distribution': outcome_counts,
        'metric_statistics': metric_stats,
        'confidence_level': confidence_level,
    }
