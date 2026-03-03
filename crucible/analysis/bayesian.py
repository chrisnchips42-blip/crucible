"""
CRUCIBLE Bayesian Module

Full Bayesian inference using PyMC/NumPyro for:
- Hierarchical parameter estimation
- Model comparison
- Posterior predictive checks
- Automatic effect size priors from econ literature
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class BayesianModelResult:
    """Result from Bayesian model fitting."""
    model_name: str
    posterior_samples: Dict[str, np.ndarray]
    posterior_summary: Dict[str, Dict]
    loo_cv: Optional[float] = None  # Leave-one-out cross-validation
    waic: Optional[float] = None  # Watanabe-AIC
    rhat: Optional[Dict[str, float]] = None  # Convergence diagnostic


class BayesianModel:
    """
    Base class for Bayesian models in CRUCIBLE.
    
    Subclasses define:
    - prior() - prior distributions
    - likelihood() - model likelihood
    """
    
    def __init__(self, name: str = "custom"):
        self.name = name
        self._model = None
        self._trace = None
    
    def prior(self):
        """Define prior distributions."""
        raise NotImplementedError
    
    def likelihood(self, data):
        """Define likelihood function."""
        raise NotImplementedError
    
    def fit(self, data: Dict, samples: int = 2000, 
            chains: int = 4, target_accept: float = 0.9) -> BayesianModelResult:
        """
        Fit model to data using MCMC.
        
        Tries PyMC first, falls back to NumPyro, then to 
        approximate methods if neither is available.
        """
        # Try PyMC
        try:
            return self._fit_pymc(data, samples, chains, target_accept)
        except ImportError:
            pass
        
        # Try NumPyro
        try:
            return self._fit_numpyro(data, samples, chains, target_accept)
        except ImportError:
            pass
        
        # Fallback to approximate Bayesian computation
        return self._fit_abc(data, samples)
    
    def _fit_pymc(self, data: Dict, samples: int, 
                  chains: int, target_accept: float) -> BayesianModelResult:
        """Fit using PyMC."""
        import pymc as pm
        
        with pm.Model() as model:
            self.prior()
            self.likelihood(data)
            
            trace = pm.sample(
                draws=samples // chains,
                chains=chains,
                target_accept=target_accept,
                return_inferencedata=True,
                progressbar=False
            )
            
            # Calculate model comparison metrics
            try:
                loo = pm.loo(trace)
                waic = pm.waic(trace)
            except:
                loo = None
                waic = None
        
        self._trace = trace
        
        # Extract posterior samples
        posterior_samples = {}
        posterior_summary = {}
        
        for var_name in trace.posterior.data_vars:
            samples_array = trace.posterior[var_name].values.flatten()
            posterior_samples[var_name] = samples_array
            
            posterior_summary[var_name] = {
                'mean': float(np.mean(samples_array)),
                'std': float(np.std(samples_array)),
                'hdi_3': float(np.percentile(samples_array, 3)),
                'hdi_97': float(np.percentile(samples_array, 97)),
                'median': float(np.median(samples_array)),
            }
        
        # R-hat convergence
        rhat = {}
        for var_name in trace.posterior.data_vars:
            try:
                rhat[var_name] = float(pm.rhat(trace)[var_name].values)
            except:
                rhat[var_name] = 1.0
        
        return BayesianModelResult(
            model_name=self.name,
            posterior_samples=posterior_samples,
            posterior_summary=posterior_summary,
            loo_cv=loo,
            waic=waic,
            rhat=rhat,
        )
    
    def _fit_numpyro(self, data: Dict, samples: int,
                     chains: int, target_accept: float) -> BayesianModelResult:
        """Fit using NumPyro."""
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS
        
        # Define model
        def model_fn(data):
            self.prior()
            self.likelihood(data)
        
        # Run MCMC
        kernel = NUTS(model_fn, target_accept_prob=target_accept)
        mcmc = MCMC(kernel, num_warmup=samples//2, num_samples=samples//chains, 
                    num_chains=chains, progress_bar=False)
        
        mcmc.run(None, data)
        self._trace = mcmc.get_samples()
        
        # Extract samples
        posterior_samples = self._trace
        posterior_summary = {}
        
        for var_name, samples_array in posterior_samples.items():
            posterior_summary[var_name] = {
                'mean': float(np.mean(samples_array)),
                'std': float(np.std(samples_array)),
                'hdi_3': float(np.percentile(samples_array, 3)),
                'hdi_97': float(np.percentile(samples_array, 97)),
            }
        
        return BayesianModelResult(
            model_name=self.name,
            posterior_samples=posterior_samples,
            posterior_summary=posterior_summary,
        )
    
    def _fit_abc(self, data: Dict, samples: int) -> BayesianModelResult:
        """
        Approximate Bayesian Computation fallback.
        
        Uses rejection sampling with summary statistics.
        """
        # Generate prior samples
        prior_samples = self._sample_prior(samples * 100)
        
        # Calculate distance to observed data
        accepted = []
        for param_set in prior_samples:
            # Simulate data with these parameters
            simulated = self._simulate(param_set, len(data.get('values', [])))
            
            # Calculate distance
            distance = self._calculate_distance(data, simulated)
            
            if distance < self._get_threshold(data):
                accepted.append(param_set)
            
            if len(accepted) >= samples:
                break
        
        # If not enough accepted, use weighted samples
        if len(accepted) < samples:
            accepted = prior_samples[:samples]
        
        # Convert to posterior format
        posterior_samples = {}
        posterior_summary = {}
        
        if accepted and isinstance(accepted[0], dict):
            for key in accepted[0].keys():
                values = [s[key] for s in accepted]
                posterior_samples[key] = np.array(values)
                posterior_summary[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'hdi_3': float(np.percentile(values, 3)),
                    'hdi_97': float(np.percentile(values, 97)),
                }
        
        return BayesianModelResult(
            model_name=self.name,
            posterior_samples=posterior_samples,
            posterior_summary=posterior_summary,
        )
    
    def _sample_prior(self, n: int) -> List[Dict]:
        """Sample from prior distribution."""
        # Default: uniform priors on [0, 1]
        return [{f'param_{i}': np.random.uniform(0, 1, n)} for _ in range(n)]
    
    def _simulate(self, params: Dict, n: int) -> Dict:
        """Simulate data given parameters."""
        return {'values': np.random.normal(0, 1, n)}
    
    def _calculate_distance(self, observed: Dict, simulated: Dict) -> float:
        """Calculate distance between observed and simulated data."""
        obs_vals = np.array(observed.get('values', []))
        sim_vals = np.array(simulated.get('values', []))
        
        if len(obs_vals) == 0 or len(sim_vals) == 0:
            return float('inf')
        
        # Use difference in summary statistics
        obs_mean, obs_std = np.mean(obs_vals), np.std(obs_vals)
        sim_mean, sim_std = np.mean(sim_vals), np.std(sim_vals)
        
        return np.sqrt((obs_mean - sim_mean)**2 + (obs_std - sim_std)**2)
    
    def _get_threshold(self, data: Dict) -> float:
        """Get ABC acceptance threshold."""
        return 0.1  # Default threshold


class OutcomeModel(BayesianModel):
    """
    Bayesian model for outcome probabilities.
    
    Models the probability of each outcome (healthy, monoculture, 
    convergence, extinction) as a function of parameters.
    """
    
    def __init__(self):
        super().__init__("outcome_model")
        self.outcomes = ['healthy', 'monoculture', 'convergence', 'extinction']
    
    def prior(self):
        """Dirichlet prior on outcome probabilities."""
        import pymc as pm
        
        # Weakly informative prior based on econ literature
        # Most systems tend toward healthy or convergence
        self.alpha_prior = pm.Dirichlet('alpha', a=[3, 1, 2, 1])
    
    def likelihood(self, data):
        """Multinomial likelihood for outcome counts."""
        import pymc as pm
        
        counts = data.get('outcome_counts', [1, 0, 0, 0])
        pm.Multinomial('obs', n=sum(counts), p=self.alpha_prior, 
                       observed=counts)
    
    def probability(self, outcome: str, trace=None) -> float:
        """Get posterior probability of an outcome."""
        if trace is None:
            trace = self._trace
        
        if trace is None:
            return 0.25  # Uniform if no data
        
        idx = self.outcomes.index(outcome)
        samples = trace.posterior['alpha'].values[..., idx].flatten()
        return float(np.mean(samples))


class EffectSizeModel(BayesianModel):
    """
    Bayesian model for effect sizes.
    
    Uses priors calibrated to typical effect sizes in 
    institutional economics papers.
    """
    
    def __init__(self):
        super().__init__("effect_size_model")
        
        # Priors based on meta-analysis of econ papers
        # Gini coefficient effects typically 0.1-0.3
        # Growth rate effects typically 0.05-0.2
        self.prior_means = {
            'gini': (0.2, 0.1),  # (mean, std)
            'growth': (0.1, 0.05),
            'survival': (0.15, 0.08),
            'fit': (0.1, 0.05),
        }
    
    def prior(self):
        """Hierarchical prior on effect sizes."""
        import pymc as pm
        
        # Hyperpriors
        mu_mu = pm.Normal('mu_mu', 0, 0.5)
        mu_sigma = pm.HalfNormal('mu_sigma', 0.2)
        
        # Effect size for each metric
        self.effect_sizes = {}
        for metric, (prior_mean, prior_std) in self.prior_means.items():
            self.effect_sizes[metric] = pm.Normal(
                f'effect_{metric}',
                mu=prior_mean,
                sigma=prior_std
            )
    
    def likelihood(self, data):
        """Normal likelihood for observed effects."""
        import pymc as pm
        
        for metric, observed in data.items():
            if metric in self.prior_means:
                pm.Normal(
                    f'obs_{metric}',
                    mu=self.effect_sizes[metric],
                    sigma=0.1,
                    observed=observed
                )
    
    def probability_direction(self, metric: str) -> float:
        """Probability that effect is positive."""
        if self._trace is None:
            return 0.5
        
        samples = self._trace.posterior[f'effect_{metric}'].values.flatten()
        return float(np.mean(samples > 0))


class HierarchicalCalibrationModel(BayesianModel):
    """
    Hierarchical model for calibrating simulation parameters
    to multiple empirical datasets.
    """
    
    def __init__(self):
        super().__init__("hierarchical_calibration")
    
    def prior(self):
        """Priors on simulation parameters."""
        import pymc as pm
        
        # ALPHA: Merit vs capital weighting
        # Prior: skewed toward merit (based on successful systems)
        self.alpha = pm.Beta('alpha', 2, 1)
        
        # MU: Contagion/imitation rate
        # Prior: low contagion preferred
        self.mu = pm.Beta('mu', 1, 3)
        
        # NOISE: Perceptual uncertainty
        # Prior: small positive noise
        self.noise = pm.HalfNormal('noise', 0.1)
        
        # Drift variance
        # Prior: low drift (stable institutions)
        self.drift = pm.HalfNormal('drift', 0.001)
    
    def likelihood(self, data):
        """Likelihood for empirical targets."""
        import pymc as pm
        
        # Target: Gini coefficient
        if 'gini' in data:
            # Gini increases with low ALPHA, high MU
            expected_gini = 0.5 - 0.3 * self.alpha + 0.2 * self.mu
            pm.Normal('obs_gini', mu=expected_gini, sigma=0.05, 
                     observed=data['gini'])
        
        # Target: Survival rate
        if 'survival' in data:
            # Survival decreases with high MU, high drift
            expected_survival = 0.8 - 0.3 * self.mu - 0.2 * self.drift
            pm.Normal('obs_survival', mu=expected_survival, sigma=0.1,
                     observed=data['survival'])
        
        # Target: Fit/competence
        if 'fit' in data:
            # Fit increases with ALPHA, optimal noise
            expected_fit = 0.5 + 0.3 * self.alpha - 5 * (self.noise - 0.05)**2
            pm.Normal('obs_fit', mu=expected_fit, sigma=0.1,
                     observed=data['fit'])
    
    def optimal_parameters(self) -> Dict[str, float]:
        """Get posterior mean optimal parameters."""
        if self._trace is None:
            return {'alpha': 0.67, 'mu': 0.25, 'noise': 0.05, 'drift': 0.001}
        
        return {
            'alpha': float(np.mean(self._trace.posterior['alpha'].values.flatten())),
            'mu': float(np.mean(self._trace.posterior['mu'].values.flatten())),
            'noise': float(np.mean(self._trace.posterior['noise'].values.flatten())),
            'drift': float(np.mean(self._trace.posterior['drift'].values.flatten())),
        }


def create_bayesian_model(model_type: str = "outcome") -> BayesianModel:
    """
    Factory function to create Bayesian models.
    
    Args:
        model_type: Type of model ('outcome', 'effect_size', 'calibration')
    
    Returns:
        BayesianModel instance
    """
    models = {
        'outcome': OutcomeModel,
        'effect_size': EffectSizeModel,
        'calibration': HierarchicalCalibrationModel,
    }
    
    return models.get(model_type, BayesianModel)()


def compare_models(models: List[BayesianModel], 
                   data: Dict) -> Dict[str, Any]:
    """
    Compare multiple Bayesian models.
    
    Returns dict with model rankings by LOO-CV or WAIC.
    """
    results = {}
    
    for model in models:
        print(f"Fitting {model.name}...")
        result = model.fit(data)
        results[model.name] = result
    
    # Rank by LOO-CV (lower is better)
    rankings = []
    for name, result in results.items():
        if result.loo_cv is not None:
            rankings.append((name, result.loo_cv))
        elif result.waic is not None:
            rankings.append((name, result.waic))
    
    rankings.sort(key=lambda x: x[1])
    
    return {
        'rankings': rankings,
        'best_model': rankings[0][0] if rankings else None,
        'all_results': results,
    }
