"""
CRUCIBLE Parameter Sweep System
Executes systematic parameter sweeps with parallel processing.
"""

import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Any, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import time

from ..config.config import Config
from .runner import ExperimentRunner


class ParameterSweep:
    """
    Systematic parameter sweep executor.
    
    Supports:
    - Grid sweeps over multiple parameters
    - Random sampling from parameter distributions
    - Parallel execution across multiple processes
    """
    
    def __init__(self, base_config: Config, output_dir: str = "data/sweeps"):
        self.base_config = base_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.sweep_results: List[Dict] = []
    
    def grid_sweep(self, param_grid: Dict[str, List], 
                   n_trials: int = 30,
                   n_workers: int = 4,
                   verbose: bool = True) -> List[Dict]:
        """
        Execute a full grid sweep over specified parameters.
        
        Args:
            param_grid: Dict mapping parameter names to lists of values
            n_trials: Number of trials per configuration
            n_workers: Number of parallel workers
            verbose: Print progress
        
        Returns:
            List of all summary dictionaries
        """
        # Generate all combinations
        keys = list(param_grid.keys())
        values = [param_grid[k] for k in keys]
        combinations = list(product(*values))
        
        total_configs = len(combinations)
        total_runs = total_configs * n_trials
        
        if verbose:
            print(f"Parameter Grid Sweep")
            print(f"  Parameters: {keys}")
            print(f"  Configurations: {total_configs}")
            print(f"  Trials per config: {n_trials}")
            print(f"  Total runs: {total_runs}")
            print(f"  Workers: {n_workers}")
        
        all_results = []
        config_idx = 0
        
        for combo in combinations:
            config_idx += 1
            
            # Create config for this combination
            cfg_dict = self.base_config.to_dict()
            for key, value in zip(keys, combo):
                cfg_dict[key] = value
            
            cfg = Config.from_dict(cfg_dict)
            
            if verbose:
                print(f"\nConfig {config_idx}/{total_configs}: {dict(zip(keys, combo))}")
            
            # Run trials for this config
            runner = ExperimentRunner(cfg, str(self.output_dir))
            
            for trial_idx in range(n_trials):
                seed = cfg.RANDOM_SEED + trial_idx + config_idx * 1000
                
                if verbose:
                    print(f"  Trial {trial_idx+1}/{n_trials} (seed={seed})")
                
                try:
                    summary = runner.run_single(seed=seed, verbose=False)
                    summary['sweep_params'] = dict(zip(keys, combo))
                    summary['config_idx'] = config_idx
                    summary['trial_idx'] = trial_idx
                    all_results.append(summary)
                except Exception as e:
                    print(f"    ERROR: {e}")
                    all_results.append({
                        'error': str(e),
                        'sweep_params': dict(zip(keys, combo)),
                        'config_idx': config_idx,
                        'trial_idx': trial_idx,
                        'seed': seed,
                    })
        
        self.sweep_results = all_results
        self._save_sweep_summary(all_results, param_grid)
        
        return all_results
    
    def parallel_grid_sweep(self, param_grid: Dict[str, List],
                            n_trials: int = 30,
                            n_workers: int = 4,
                            verbose: bool = True) -> List[Dict]:
        """
        Execute grid sweep with parallel processing.
        
        Note: Parallel execution uses separate processes for true parallelism.
        """
        # Generate all combinations
        keys = list(param_grid.keys())
        values = [param_grid[k] for k in keys]
        combinations = list(product(*values))
        
        total_configs = len(combinations)
        
        if verbose:
            print(f"Parallel Parameter Grid Sweep")
            print(f"  Parameters: {keys}")
            print(f"  Configurations: {total_configs}")
            print(f"  Trials per config: {n_trials}")
            print(f"  Total runs: {total_configs * n_trials}")
            print(f"  Workers: {n_workers}")
        
        # Create task list
        tasks = []
        for config_idx, combo in enumerate(combinations):
            cfg_dict = self.base_config.to_dict()
            for key, value in zip(keys, combo):
                cfg_dict[key] = value
            
            for trial_idx in range(n_trials):
                seed = cfg_dict['RANDOM_SEED'] + trial_idx + config_idx * 1000
                tasks.append({
                    'config_dict': cfg_dict.copy(),
                    'seed': seed,
                    'sweep_params': dict(zip(keys, combo)),
                    'config_idx': config_idx,
                    'trial_idx': trial_idx,
                })
        
        all_results = []
        completed = 0
        
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            # Submit all tasks
            future_to_task = {}
            for task in tasks:
                future = executor.submit(
                    _run_single_sweep_task,
                    task['config_dict'],
                    task['seed'],
                    str(self.output_dir),
                    task['sweep_params'],
                    task['config_idx'],
                    task['trial_idx'],
                )
                future_to_task[future] = task
            
            # Collect results
            for future in as_completed(future_to_task):
                completed += 1
                task = future_to_task[future]
                
                try:
                    result = future.result()
                    all_results.append(result)
                except Exception as e:
                    all_results.append({
                        'error': str(e),
                        **task
                    })
                
                if verbose and completed % 10 == 0:
                    print(f"  Progress: {completed}/{len(tasks)} runs completed")
        
        self.sweep_results = all_results
        self._save_sweep_summary(all_results, param_grid)
        
        return all_results
    
    def _save_sweep_summary(self, results: List[Dict], param_grid: Dict) -> None:
        """Save sweep summary and metadata."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # Save individual results
        summary_path = self.output_dir / f"sweep_{timestamp}.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'param_grid': param_grid,
                'base_config': self.base_config.to_dict(),
                'n_results': len(results),
                'timestamp': timestamp,
                'results': results,
            }, f, indent=2, default=str)
        
        # Save aggregated statistics
        self._save_aggregate_stats(results, param_grid, timestamp)
    
    def _save_aggregate_stats(self, results: List[Dict], 
                              param_grid: Dict, timestamp: str) -> None:
        """Save aggregated statistics for quick analysis."""
        import pandas as pd
        
        # Flatten results for analysis
        flat_data = []
        for r in results:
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
            return
        
        df = pd.DataFrame(flat_data)
        
        # Group by sweep parameters and aggregate
        if param_grid:
            group_cols = list(param_grid.keys())
            agg_stats = df.groupby(group_cols).agg({
                'final_active': ['mean', 'std', 'count'],
                'final_mean_fit': ['mean', 'std'],
                'final_gini': ['mean', 'std'],
                'mean_fit_over_time': ['mean', 'std'],
            }).round(4)
            
            # Save aggregated stats
            agg_path = self.output_dir / f"aggregate_{timestamp}.csv"
            agg_stats.to_csv(agg_path)
        
        # Save full flat data
        flat_path = self.output_dir / f"flat_{timestamp}.csv"
        df.to_csv(flat_path, index=False)


def _run_single_sweep_task(config_dict: dict, seed: int, output_dir: str,
                           sweep_params: dict, config_idx: int, 
                           trial_idx: int) -> dict:
    """
    Run a single sweep task (for parallel execution).
    
    This function must be at module level for pickle compatibility.
    """
    cfg = Config.from_dict(config_dict)
    runner = ExperimentRunner(cfg, output_dir)
    
    summary = runner.run_single(seed=seed, verbose=False)
    summary['sweep_params'] = sweep_params
    summary['config_idx'] = config_idx
    summary['trial_idx'] = trial_idx
    
    return summary


def create_param_grid(param_ranges: Dict[str, Tuple], 
                      n_points: int = 5) -> Dict[str, List]:
    """
    Create a parameter grid from ranges.
    
    Args:
        param_ranges: Dict mapping param names to (min, max) tuples
        n_points: Number of points per parameter
    
    Returns:
        Dict mapping param names to lists of values
    """
    grid = {}
    
    for param, (min_val, max_val) in param_ranges.items():
        if param in ['MU', 'ALPHA', 'LAMBDA_IMITATE', 'STAY_PROB', 
                     'INCUMBENT_SHARE', 'NOISE', 'REQ_DRIFT_VAR']:
            # Float parameters in [0, 1] range
            grid[param] = np.linspace(min_val, max_val, n_points).tolist()
        elif param in ['N_POSITIONS', 'N_FACTIONS', 'INCUMBENT_SIZE']:
            # Integer parameters
            grid[param] = np.linspace(min_val, max_val, n_points, dtype=int).tolist()
        else:
            # Default: linear spacing
            grid[param] = np.linspace(min_val, max_val, n_points).tolist()
    
    return grid
