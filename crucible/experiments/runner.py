"""
CRUCIBLE Experiment Runner

Executes single or multiple trials with proper logging.

Performance optimizations:
- Parallel trial execution using joblib or multiprocessing
- Progress tracking for long-running experiments
"""

import numpy as np
from pathlib import Path
from datetime import datetime
import json
import pandas as pd
from typing import Optional, Dict, Any, List
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

# Try to import joblib for better parallelism
try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

from ..config.config import Config
from ..core.model import Model


class ExperimentRunner:
    """
    Runs CRUCIBLE experiments with proper logging and output management.
    
    Performance optimizations:
    - Parallel trial execution using joblib or multiprocessing
    - Progress tracking for long-running experiments
    """

    def __init__(self, cfg: Config, output_dir: Optional[str] = None):
        self.cfg = cfg
        self.output_dir = Path(output_dir) if output_dir else Path(cfg.OUTPUT_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Determine optimal number of workers
        self.n_workers = min(mp.cpu_count(), 4)  # Cap at 4 to avoid memory issues
    
    def run_single(self, seed: Optional[int] = None,
                   verbose: bool = False) -> Dict[str, Any]:
        """
        Run a single trial.

        Returns summary dict with all results.
        """
        run_seed = seed if seed is not None else self.cfg.RANDOM_SEED

        # Create model with specific seed
        model = Model(self.cfg, seed=run_seed)

        # Run simulation
        if verbose:
            print(f"  Running seed {run_seed}...")
        summary = model.run()
        
        # Add run metadata
        summary['run_id'] = self._generate_run_id(run_seed)
        summary['timestamp'] = datetime.now().isoformat()
        summary['output_dir'] = str(self.output_dir)
        
        # Save outputs
        self._save_outputs(model, summary, run_seed)
        
        return summary
    
    def run_multiple(self, n_trials: Optional[int] = None,
                     seeds: Optional[List[int]] = None,
                     verbose: bool = False,
                     parallel: bool = False,
                     n_workers: Optional[int] = None,
                     progress_callback=None) -> List[Dict[str, Any]]:
        """
        Run multiple trials with different seeds.
        
        Parameters:
            n_trials: Number of trials to run
            seeds: Optional list of specific seeds to use
            verbose: Print progress messages
            parallel: Enable parallel execution
            n_workers: Number of parallel workers (default: min(cpu_count, 4))
            progress_callback: Optional callback function(current, total) for progress
        
        Returns:
            List of summary dicts
        """
        n = n_trials if n_trials else self.cfg.N_TRIALS

        if seeds is None:
            # Generate seeds based on base seed
            base = self.cfg.RANDOM_SEED
            seeds = [base + i for i in range(n)]

        # Use parallel execution if requested
        if parallel and len(seeds) > 1:
            return self._run_parallel(
                seeds=seeds,
                verbose=verbose,
                n_workers=n_workers,
                progress_callback=progress_callback
            )

        # Sequential execution with optional progress
        summaries = []
        total = len(seeds)

        for i, seed in enumerate(seeds):
            if verbose:
                print(f"Trial {i+1}/{total} (seed={seed})")
            
            if progress_callback:
                progress_callback(i + 1, total)

            summary = self.run_single(seed=seed, verbose=False)
            summaries.append(summary)

        return summaries
    
    def _run_parallel(self, seeds: List[int], verbose: bool = False,
                      n_workers: Optional[int] = None,
                      progress_callback=None) -> List[Dict[str, Any]]:
        """
        Run trials in parallel using joblib or multiprocessing.
        
        Parameters:
            seeds: List of seeds to use
            verbose: Print progress
            n_workers: Number of workers (default: self.n_workers)
            progress_callback: Optional callback for progress updates
        
        Returns:
            List of summary dicts
        """
        workers = n_workers or self.n_workers
        total = len(seeds)
        
        if verbose:
            print(f"Running {total} trials in parallel with {workers} workers...")
        
        # Use joblib if available (better progress tracking)
        if JOBLIB_AVAILABLE:
            summaries = Parallel(n_jobs=workers, verbose=10 if verbose else 0)(
                delayed(self._run_single_worker)(self.cfg, seed, str(self.output_dir))
                for seed in seeds
            )
        else:
            # Fallback to multiprocessing
            summaries = []
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(self._run_single_worker, self.cfg, seed, str(self.output_dir)): seed
                    for seed in seeds
                }
                
                completed = 0
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        summaries.append(result)
                        completed += 1
                        
                        if progress_callback:
                            progress_callback(completed, total)
                        
                        if verbose:
                            print(f"Completed {completed}/{total}")
                    except Exception as e:
                        print(f"Trial failed: {e}")
        
        # Sort by seed to maintain consistent ordering
        summaries.sort(key=lambda s: s.get('seed', 0))
        
        return summaries
    
    @staticmethod
    def _run_single_worker(cfg: Config, seed: int, output_dir: str) -> Dict[str, Any]:
        """
        Static method to run a single trial (for parallel execution).
        
        This is separate to avoid pickling issues with multiprocessing.
        """
        from crucible.config.config import Config as MutableConfig
        
        # Create fresh config from dict to avoid shared state
        cfg_dict = cfg.to_dict()
        worker_cfg = MutableConfig(**cfg_dict)
        
        # Create model with specific seed
        model = Model(worker_cfg, seed=seed)
        
        # Run simulation
        summary = model.run()
        
        # Add run metadata
        runner = ExperimentRunner(worker_cfg, output_dir=output_dir)
        summary['run_id'] = runner._generate_run_id(seed)
        summary['timestamp'] = datetime.now().isoformat()
        summary['output_dir'] = output_dir
        summary['seed'] = seed

        # Save outputs
        runner._save_outputs(model, summary, seed)

        return summary
    
    def _generate_run_id(self, seed: int) -> str:
        """Generate a unique run ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"run_{timestamp}_seed{seed}"
    
    def _save_outputs(self, model: Model, summary: dict, seed: int) -> None:
        """Save all outputs for a run."""
        run_id = summary['run_id']
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary JSON
        if self.cfg.SAVE_JSON_SUMMARY:
            with open(run_dir / "summary.json", 'w') as f:
                json.dump(summary, f, indent=2, default=str)
        
        # Save snapshot data as Parquet
        if self.cfg.SAVE_PARQUET and model.snapshot_log:
            df_snapshots = pd.DataFrame(model.snapshot_log)
            df_snapshots['run_id'] = run_id
            df_snapshots['seed'] = seed
            df_snapshots.to_parquet(run_dir / "snapshots.parquet", index=False)
        
        # Save faction data
        faction_data = model.get_faction_data()
        if faction_data:
            df_factions = pd.DataFrame(faction_data)
            df_factions['run_id'] = run_id
            df_factions['seed'] = seed
            df_factions.to_parquet(run_dir / "factions.parquet", index=False)
        
        # Save position data
        position_data = model.get_position_data()
        if position_data:
            df_positions = pd.DataFrame(position_data)
            df_positions['run_id'] = run_id
            df_positions['seed'] = seed
            df_positions.to_parquet(run_dir / "positions.parquet", index=False)
        
        # Save event log (hash chain)
        if self.cfg.HASH_CHAIN_LOG and model.event_log:
            # Save full event log
            with open(run_dir / "events.json", 'w') as f:
                json.dump(model.event_log, f, indent=2, default=str)
            
            # Save hash chain summary
            hash_summary = {
                'run_id': run_id,
                'seed': seed,
                'n_events': len(model.event_log),
                'final_hash': model.hash_chain[-1] if model.hash_chain else None,
                'hash_chain': model.hash_chain,
            }
            with open(run_dir / "hash_chain.json", 'w') as f:
                json.dump(hash_summary, f, indent=2)
        
        # Save config
        with open(run_dir / "config.json", 'w') as f:
            json.dump(self.cfg.to_dict(), f, indent=2)


def run_experiment(cfg: Config, output_dir: str = None, 
                   n_trials: int = 1, verbose: bool = False) -> List[Dict]:
    """
    Convenience function to run an experiment.
    
    Args:
        cfg: Configuration
        output_dir: Output directory path
        n_trials: Number of trials to run
        verbose: Print progress
    
    Returns:
        List of summary dictionaries
    """
    runner = ExperimentRunner(cfg, output_dir)
    
    if n_trials == 1:
        return [runner.run_single(verbose=verbose)]
    else:
        return runner.run_multiple(n_trials=n_trials, verbose=verbose)
