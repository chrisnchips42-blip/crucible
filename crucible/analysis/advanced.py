"""
CRUCIBLE Advanced Statistical Analysis

Bayesian inference, power analysis, sequential testing, and sensitivity analysis.
"""

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import json


@dataclass
class BayesianResult:
    """Result of Bayesian analysis."""
    parameter: str
    posterior_mean: float
    posterior_std: float
    credible_interval_lower: float
    credible_interval_upper: float
    credible_level: float
    prior: str
    hdi_95: Tuple[float, float]


@dataclass
class PowerAnalysisResult:
    """Result of power analysis."""
    effect_size: float
    sample_size: int
    power: float
    alpha: float
    recommended_n: int


@dataclass 
class SequentialTestResult:
    """Result of sequential hypothesis testing."""
    test_name: str
    stopped_early: bool
    stopping_tick: int
    decision: str  # 'reject', 'fail_to_reject', 'inconclusive'
    bayes_factor: Optional[float] = None
    alpha_spent: float = 0.0


class AdvancedAnalyzer:
    """
    Advanced statistical analysis for CRUCIBLE.
    
    Extends basic analyzer with:
    - Bayesian inference
    - Power analysis
    - Sequential testing
    - Global sensitivity analysis
    - Multiple hypothesis correction
    """
    
    def __init__(self, random_seed: int = 42):
        self.rng = np.random.default_rng(random_seed)
    
    # ==================== BAYESIAN INFERENCE ====================
    
    def bayesian_parameter_estimation(
        self, 
        data: np.ndarray,
        parameter: str = 'mean',
        prior: str = 'normal',
        n_samples: int = 10000,
        credible_level: float = 0.95
    ) -> BayesianResult:
        """
        Bayesian parameter estimation using MCMC-lite (conjugate priors).
        
        Args:
            data: Observed data
            parameter: Parameter to estimate ('mean', 'variance', 'proportion')
            prior: Prior distribution ('normal', 'jeffreys', 'beta')
            n_samples: Number of posterior samples
            credible_level: Credible interval level
        
        Returns:
            BayesianResult with posterior statistics
        """
        if parameter == 'mean':
            return self._bayesian_mean(data, prior, n_samples, credible_level)
        elif parameter == 'variance':
            return self._bayesian_variance(data, n_samples, credible_level)
        elif parameter == 'proportion':
            return self._bayesian_proportion(data, n_samples, credible_level)
        else:
            raise ValueError(f"Unknown parameter: {parameter}")
    
    def _bayesian_mean(self, data: np.ndarray, prior: str, 
                       n_samples: int, cred_level: float) -> BayesianResult:
        """Bayesian estimation of mean with normal prior."""
        n = len(data)
        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        
        if prior == 'jeffreys' or prior == 'flat':
            # Non-informative prior: posterior is t-distribution
            posterior_samples = self.rng.standard_t(n - 1, n_samples) * np.sqrt(sample_var / n) + sample_mean
            prior_name = 'Jeffreys (non-informative)'
        else:
            # Weakly informative normal prior
            prior_mean = 0.5
            prior_var = 1.0
            
            # Conjugate update
            posterior_var = 1.0 / (1.0 / prior_var + n / sample_var)
            posterior_mean = posterior_var * (prior_mean / prior_var + n * sample_mean / sample_var)
            
            posterior_samples = self.rng.normal(posterior_mean, np.sqrt(posterior_var), n_samples)
            prior_name = f'Normal({prior_mean}, {np.sqrt(prior_var):.2f})'
        
        # Calculate HDI (Highest Density Interval)
        sorted_samples = np.sort(posterior_samples)
        idx_lower = int((1 - cred_level) / 2 * n_samples)
        idx_upper = int((1 + cred_level) / 2 * n_samples)
        
        # 95% HDI
        hdi_idx = int(0.95 * n_samples)
        hdi_widths = sorted_samples[hdi_idx:] - sorted_samples[:-hdi_idx]
        hdi_min_idx = np.argmin(hdi_widths)
        hdi_95 = (sorted_samples[hdi_min_idx], sorted_samples[hdi_min_idx + hdi_idx])
        
        return BayesianResult(
            parameter=parameter,
            posterior_mean=np.mean(posterior_samples),
            posterior_std=np.std(posterior_samples),
            credible_interval_lower=sorted_samples[idx_lower],
            credible_interval_upper=sorted_samples[idx_upper],
            credible_level=cred_level,
            prior=prior_name,
            hdi_95=hdi_95
        )
    
    def _bayesian_variance(self, data: np.ndarray, 
                           n_samples: int, cred_level: float) -> BayesianResult:
        """Bayesian estimation of variance with inverse-gamma posterior."""
        n = len(data)
        sample_var = np.var(data, ddof=1)
        ss = np.sum((data - np.mean(data)) ** 2)
        
        # Inverse-gamma posterior (Jeffreys prior)
        alpha_post = (n - 1) / 2
        beta_post = ss / 2
        
        # Sample from inverse-gamma
        posterior_samples = beta_post / self.rng.gamma(alpha_post, 1, n_samples)
        
        sorted_samples = np.sort(posterior_samples)
        idx_lower = int((1 - cred_level) / 2 * n_samples)
        idx_upper = int((1 + cred_level) / 2 * n_samples)
        
        return BayesianResult(
            parameter='variance',
            posterior_mean=np.mean(posterior_samples),
            posterior_std=np.std(posterior_samples),
            credible_interval_lower=sorted_samples[idx_lower],
            credible_interval_upper=sorted_samples[idx_upper],
            credible_level=cred_level,
            prior='Jeffreys',
            hdi_95=(0, 0)  # Simplified
        )
    
    def _bayesian_proportion(self, data: np.ndarray, 
                             n_samples: int, cred_level: float) -> BayesianResult:
        """Bayesian estimation of proportion with beta posterior."""
        successes = np.sum(data)
        n = len(data)
        
        # Beta posterior (uniform prior)
        alpha_post = successes + 1
        beta_post = n - successes + 1
        
        posterior_samples = self.rng.beta(alpha_post, beta_post, n_samples)
        
        sorted_samples = np.sort(posterior_samples)
        idx_lower = int((1 - cred_level) / 2 * n_samples)
        idx_upper = int((1 + cred_level) / 2 * n_samples)
        
        return BayesianResult(
            parameter='proportion',
            posterior_mean=np.mean(posterior_samples),
            posterior_std=np.std(posterior_samples),
            credible_interval_lower=sorted_samples[idx_lower],
            credible_interval_upper=sorted_samples[idx_upper],
            credible_level=cred_level,
            prior='Beta(1,1) uniform',
            hdi_95=(0, 0)
        )
    
    def bayes_factor_ttest(self, data1: np.ndarray, data2: np.ndarray,
                           prior_scale: float = 0.707) -> float:
        """
        Calculate Bayes Factor for two-sample t-test.
        
        Uses the JZS (Jeffreys-Zellner-Siow) prior.
        
        Args:
            data1: First sample
            data2: Second sample
            prior_scale: Scale of Cauchy prior on effect size
        
        Returns:
            Bayes Factor (BF10: evidence for H1 over H0)
        """
        n1, n2 = len(data1), len(data2)
        mean1, mean2 = np.mean(data1), np.mean(data2)
        var1, var2 = np.var(data1, ddof=1), np.var(data2, ddof=1)
        
        # Pooled standard deviation
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        pooled_std = np.sqrt(pooled_var)
        
        # Observed t-statistic
        t_obs = (mean1 - mean2) / (pooled_std * np.sqrt(1/n1 + 1/n2))
        df = n1 + n2 - 2
        
        # Approximate Bayes Factor using BIC
        # BF10 ≈ exp((BIC0 - BIC1) / 2)
        # This is a simplified approximation
        
        # Effect size
        cohens_d = (mean1 - mean2) / pooled_std
        
        # Use Wagenmakers' approximation for JZS Bayes Factor
        n_harmonic = 2 * n1 * n2 / (n1 + n2)
        
        # Simplified BF calculation
        bf = np.sqrt(1 + n_harmonic * prior_scale**2) * np.exp(
            (t_obs**2 / 2) * (1 - 1 / (1 + n_harmonic * prior_scale**2))
        ) / np.sqrt(1 + n_harmonic * prior_scale**2 * (1 + t_obs**2 / df))
        
        return bf
    
    # ==================== POWER ANALYSIS ====================
    
    def power_analysis_ttest(self, effect_size: float = None,
                             sample_size: int = None,
                             power: float = None,
                             alpha: float = 0.01) -> PowerAnalysisResult:
        """
        Power analysis for two-sample t-test.
        
        Solve for any one parameter given the others.
        
        Args:
            effect_size: Cohen's d
            sample_size: Per-group sample size
            power: Statistical power (1 - β)
            alpha: Significance level
        
        Returns:
            PowerAnalysisResult with all parameters filled
        """
        if effect_size is None:
            # Solve for effect size
            effect_size = self._solve_for_effect_size(sample_size, power, alpha)
        elif sample_size is None:
            # Solve for sample size
            sample_size = self._solve_for_sample_size(effect_size, power, alpha)
        elif power is None:
            # Calculate power
            power = self._calculate_power(effect_size, sample_size, alpha)
        
        return PowerAnalysisResult(
            effect_size=effect_size,
            sample_size=sample_size,
            power=power,
            alpha=alpha,
            recommended_n=sample_size if power is None else self._solve_for_sample_size(effect_size, 0.9, alpha)
        )
    
    def _calculate_power(self, effect_size: float, n: int, alpha: float) -> float:
        """Calculate power given effect size and sample size."""
        df = 2 * n - 2
        ncp = effect_size * np.sqrt(n / 2)  # Non-centrality parameter
        
        # Critical t-value
        t_crit = stats.t.ppf(1 - alpha/2, df)
        
        # Power = P(|T| > t_crit | H1)
        power = 1 - (stats.nct.cdf(t_crit, df, ncp) - stats.nct.cdf(-t_crit, df, ncp))
        
        return power
    
    def _solve_for_sample_size(self, effect_size: float, power: float, alpha: float) -> int:
        """Solve for required sample size."""
        # Use approximation then refine
        n_approx = 2 * ((stats.norm.ppf(1 - alpha/2) + stats.norm.ppf(power)) / effect_size) ** 2
        
        # Binary search for exact value
        def objective(n):
            return self._calculate_power(effect_size, int(n), power) - power
        
        try:
            n_exact = brentq(objective, 2, 10000)
            return int(np.ceil(n_exact))
        except:
            return int(np.ceil(n_approx))
    
    def _solve_for_effect_size(self, n: int, power: float, alpha: float) -> float:
        """Solve for detectable effect size."""
        def objective(d):
            return self._calculate_power(d, n, alpha) - power
        
        try:
            return brentq(objective, 0.01, 3.0)
        except:
            return 0.5  # Default medium effect
    
    # ==================== SEQUENTIAL TESTING ====================
    
    def sequential_probability_ratio_test(
        self,
        data_generator,
        null_mean: float,
        alternative_mean: float,
        null_var: float,
        alpha: float = 0.01,
        beta: float = 0.2,
        max_n: int = 1000
    ) -> SequentialTestResult:
        """
        Sequential Probability Ratio Test (SPRT).
        
        Args:
            data_generator: Generator that yields observations
            null_mean: Mean under H0
            alternative_mean: Mean under H1
            null_var: Known variance
            alpha: Type I error rate
            beta: Type II error rate
            max_n: Maximum sample size
        
        Returns:
            SequentialTestResult with decision
        """
        # Decision boundaries
        A = np.log((1 - beta) / alpha)
        B = np.log(beta / (1 - alpha))
        
        log_likelihood_ratio = 0
        n = 0
        
        for observation in data_generator:
            n += 1
            
            # Update log-likelihood ratio
            llr_increment = (
                (alternative_mean - null_mean) / null_var * observation -
                (alternative_mean**2 - null_mean**2) / (2 * null_var)
            )
            log_likelihood_ratio += llr_increment
            
            # Check boundaries
            if log_likelihood_ratio >= A:
                return SequentialTestResult(
                    test_name='SPRT',
                    stopped_early=True,
                    stopping_tick=n,
                    decision='reject',
                    alpha_spent=alpha * (n / max_n)  # Approximate
                )
            elif log_likelihood_ratio <= B:
                return SequentialTestResult(
                    test_name='SPRT',
                    stopped_early=True,
                    stopping_tick=n,
                    decision='fail_to_reject',
                    alpha_spent=alpha * (n / max_n)
                )
            
            if n >= max_n:
                return SequentialTestResult(
                    test_name='SPRT',
                    stopped_early=False,
                    stopping_tick=n,
                    decision='inconclusive',
                    alpha_spent=alpha
                )
        
        return SequentialTestResult(
            test_name='SPRT',
            stopped_early=False,
            stopping_tick=n,
            decision='inconclusive'
        )
    
    def alpha_spending_function(self, t: float, 
                                family: str = 'obrien_fleming') -> float:
        """
        Calculate cumulative alpha spent at information fraction t.
        
        Args:
            t: Information fraction (0 to 1)
            family: Spending function family
        
        Returns:
            Cumulative alpha spent
        """
        if family == 'obrien_fleming':
            # O'Brien-Fleming: conservative early
            return 2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - 0.01/2) / np.sqrt(t)) if t > 0 else 0
        elif family == 'pocock':
            # Pocock: uniform spending
            return 0.01 * t
        elif family == 'linear':
            return 0.01 * t
        else:
            return 0.01 * t
    
    # ==================== SENSITIVITY ANALYSIS ====================
    
    def sobol_sensitivity(self, model_func, param_ranges: Dict[str, Tuple],
                          n_samples: int = 1000) -> Dict[str, Dict]:
        """
        Sobol global sensitivity analysis.
        
        Args:
            model_func: Function mapping param dict to output
            param_ranges: Dict of (min, max) for each parameter
            n_samples: Base sample size
        
        Returns:
            Dict with first-order and total-effect indices
        """
        params = list(param_ranges.keys())
        k = len(params)
        
        # Generate Sobol sequences
        base_samples = self.rng.uniform(0, 1, (n_samples, 2 * k))
        
        # Create A and B matrices
        A = base_samples[:, :k]
        B = base_samples[:, k:]
        
        # Evaluate model
        A_outputs = np.array([model_func(self._sample_to_params(row, param_ranges, params)) 
                              for row in A])
        B_outputs = np.array([model_func(self._sample_to_params(row, param_ranges, params)) 
                              for row in B])
        
        # Calculate Sobol indices
        total_var = np.var(np.concatenate([A_outputs, B_outputs]))
        mean_output = np.mean(A_outputs)
        
        indices = {}
        
        for i in range(k):
            # Create A_B^i matrix (A with column i from B)
            A_B_i = A.copy()
            A_B_i[:, i] = B[:, i]
            
            A_B_i_outputs = np.array([
                model_func(self._sample_to_params(row, param_ranges, params)) 
                for row in A_B_i
            ])
            
            # First-order index
            S_i = np.mean(A_outputs * (A_B_i_outputs - B_outputs)) / total_var
            
            # Total-effect index (simplified)
            S_Ti = 0.5 * np.mean((A_outputs - A_B_i_outputs) ** 2) / total_var
            
            indices[params[i]] = {
                'first_order': max(0, S_i),  # Clamp to valid range
                'total_effect': max(0, S_Ti),
            }
        
        return indices
    
    def _sample_to_params(self, sample: np.ndarray, 
                          ranges: Dict, params: List) -> dict:
        """Convert uniform sample to parameter values."""
        return {
            p: sample[i] * (ranges[p][1] - ranges[p][0]) + ranges[p][0]
            for i, p in enumerate(params)
        }
    
    # ==================== MULTIPLE HYPOTHESIS CORRECTION ====================
    
    def bonferroni_correction(self, p_values: List[float], 
                              alpha: float = 0.01) -> List[Tuple[float, bool]]:
        """
        Bonferroni correction for multiple comparisons.
        
        Returns list of (adjusted_p, significant) tuples.
        """
        m = len(p_values)
        results = []
        
        for p in p_values:
            adj_p = min(1.0, p * m)
            results.append((adj_p, adj_p < alpha))
        
        return results
    
    def benjamini_hochberg(self, p_values: List[float], 
                           alpha: float = 0.01) -> List[Tuple[float, bool]]:
        """
        Benjamini-Hochberg FDR correction.
        
        Returns list of (adjusted_p, significant) tuples.
        """
        m = len(p_values)
        
        # Sort p-values with original indices
        sorted_indices = np.argsort(p_values)
        sorted_p = np.array(p_values)[sorted_indices]
        
        # Calculate adjusted p-values
        adj_p = np.zeros(m)
        adj_p[sorted_indices[-1]] = sorted_p[-1]
        
        for i in range(m - 2, -1, -1):
            adj_p[sorted_indices[i]] = min(
                adj_p[sorted_indices[i + 1]],
                sorted_p[i] * m / (i + 1)
            )
        
        adj_p = np.minimum(adj_p, 1.0)
        
        return [(adj_p[i], adj_p[i] < alpha) for i in range(m)]
    
    # ==================== REPORT GENERATION ====================
    
    def generate_analysis_report(self, results: Dict, 
                                 output_path: str) -> str:
        """
        Generate comprehensive analysis report.
        
        Args:
            results: Dict containing analysis results
            output_path: Path to save report
        
        Returns:
            Report text
        """
        report = []
        report.append("=" * 70)
        report.append("CRUCIBLE ADVANCED ANALYSIS REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Bayesian results
        if 'bayesian' in results:
            report.append("BAYESIAN PARAMETER ESTIMATION")
            report.append("-" * 40)
            for param, res in results['bayesian'].items():
                report.append(f"\n{param}:")
                report.append(f"  Posterior: {res.posterior_mean:.4f} ± {res.posterior_std:.4f}")
                report.append(f"  {res.credible_level*100:.0f}% CI: [{res.credible_interval_lower:.4f}, {res.credible_interval_upper:.4f}]")
                report.append(f"  95% HDI: [{res.hdi_95[0]:.4f}, {res.hdi_95[1]:.4f}]")
                report.append(f"  Prior: {res.prior}")
            report.append("")
        
        # Power analysis
        if 'power' in results:
            report.append("POWER ANALYSIS")
            report.append("-" * 40)
            for test, res in results['power'].items():
                report.append(f"\n{test}:")
                report.append(f"  Effect size: d = {res.effect_size:.3f}")
                report.append(f"  Sample size: n = {res.sample_size} per group")
                report.append(f"  Power: {res.power:.3f}")
                report.append(f"  Recommended n for 90% power: {res.recommended_n}")
            report.append("")
        
        # Sensitivity analysis
        if 'sensitivity' in results:
            report.append("SENSITIVITY ANALYSIS (Sobol Indices)")
            report.append("-" * 40)
            for param, indices in results['sensitivity'].items():
                report.append(f"\n{param}:")
                report.append(f"  First-order (S_i): {indices['first_order']:.4f}")
                report.append(f"  Total-effect (S_Ti): {indices['total_effect']:.4f}")
            report.append("")
        
        # Multiple testing
        if 'multiple_testing' in results:
            report.append("MULTIPLE HYPOTHESIS CORRECTION")
            report.append("-" * 40)
            method = results['multiple_testing'].get('method', 'unknown')
            report.append(f"Method: {method}")
            report.append(f"{'Hypothesis':<20} {'Raw p':<10} {'Adj p':<10} {'Significant':<12}")
            report.append("-" * 52)
            for row in results['multiple_testing'].get('results', []):
                report.append(f"{row['name']:<20} {row['raw_p']:<10.4f} {row['adj_p']:<10.4f} {'Yes' if row['significant'] else 'No':<12}")
        
        report_text = "\n".join(report)
        
        # Save to file
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        return report_text
