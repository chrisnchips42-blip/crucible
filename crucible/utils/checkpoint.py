"""
CRUCIBLE Experiment Checkpointing

Save and resume long-running experiments.
"""

import json
import pickle
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict


@dataclass
class Checkpoint:
    """Checkpoint data structure."""
    experiment_id: str
    timestamp: str
    tick: int
    config: dict
    model_state: dict
    results_so_far: List[dict]
    remaining_configs: List[dict]
    metadata: dict


class CheckpointManager:
    """
    Manage experiment checkpoints for long-running simulations.
    
    Features:
    - Periodic checkpointing
    - Resume from checkpoint
    - Checkpoint rotation
    - Progress tracking
    """
    
    def __init__(self, checkpoint_dir: str = "data/checkpoints",
                 rotation_count: int = 3):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.rotation_count = rotation_count
    
    def save_checkpoint(self, experiment_id: str, tick: int,
                        config: dict, model_state: dict,
                        results: List[dict], remaining_configs: List[dict],
                        metadata: Optional[dict] = None) -> str:
        """
        Save experiment checkpoint.
        
        Args:
            experiment_id: Unique experiment identifier
            tick: Current simulation tick
            config: Current configuration
            model_state: Serializable model state
            results: Results collected so far
            remaining_configs: Configurations still to run
            metadata: Additional metadata
        
        Returns:
            Path to checkpoint file
        """
        checkpoint = Checkpoint(
            experiment_id=experiment_id,
            timestamp=datetime.now().isoformat(),
            tick=tick,
            config=config,
            model_state=model_state,
            results_so_far=results,
            remaining_configs=remaining_configs,
            metadata=metadata or {},
        )
        
        # Save checkpoint
        checkpoint_file = self.checkpoint_dir / f"{experiment_id}_checkpoint.json"
        
        # Convert to serializable format
        checkpoint_data = {
            'experiment_id': checkpoint.experiment_id,
            'timestamp': checkpoint.timestamp,
            'tick': checkpoint.tick,
            'config': checkpoint.config,
            'model_state': self._serialize_model_state(checkpoint.model_state),
            'results_so_far': checkpoint.results_so_far,
            'remaining_configs': checkpoint.remaining_configs,
            'metadata': checkpoint.metadata,
        }
        
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2, default=str)
        
        # Rotate old checkpoints
        self._rotate_checkpoints(experiment_id)
        
        return str(checkpoint_file)
    
    def load_checkpoint(self, experiment_id: str) -> Optional[Checkpoint]:
        """
        Load checkpoint for experiment.
        
        Returns None if no checkpoint exists.
        """
        checkpoint_file = self.checkpoint_dir / f"{experiment_id}_checkpoint.json"
        
        if not checkpoint_file.exists():
            return None
        
        with open(checkpoint_file, 'r') as f:
            data = json.load(f)
        
        return Checkpoint(
            experiment_id=data['experiment_id'],
            timestamp=data['timestamp'],
            tick=data['tick'],
            config=data['config'],
            model_state=self._deserialize_model_state(data['model_state']),
            results_so_far=data['results_so_far'],
            remaining_configs=data['remaining_configs'],
            metadata=data.get('metadata', {}),
        )
    
    def delete_checkpoint(self, experiment_id: str) -> bool:
        """Delete checkpoint for experiment."""
        checkpoint_file = self.checkpoint_dir / f"{experiment_id}_checkpoint.json"
        
        if checkpoint_file.exists():
            checkpoint_file.unlink()
            return True
        return False
    
    def list_checkpoints(self) -> List[dict]:
        """List all available checkpoints."""
        checkpoints = []
        
        for f in self.checkpoint_dir.glob("*_checkpoint.json"):
            try:
                with open(f, 'r') as file:
                    data = json.load(file)
                
                checkpoints.append({
                    'experiment_id': data['experiment_id'],
                    'timestamp': data['timestamp'],
                    'tick': data['tick'],
                    'file': str(f),
                })
            except Exception:
                continue
        
        return checkpoints
    
    def get_progress(self, experiment_id: str) -> Optional[dict]:
        """Get progress information for an experiment."""
        checkpoint = self.load_checkpoint(experiment_id)
        
        if checkpoint is None:
            return None
        
        total_configs = len(checkpoint.results_so_far) + len(checkpoint.remaining_configs)
        completed = len(checkpoint.results_so_far)
        
        return {
            'experiment_id': experiment_id,
            'tick': checkpoint.tick,
            'configs_completed': completed,
            'configs_remaining': len(checkpoint.remaining_configs),
            'total_configs': total_configs,
            'progress_pct': completed / total_configs * 100 if total_configs > 0 else 0,
            'timestamp': checkpoint.timestamp,
        }
    
    def _serialize_model_state(self, state: dict) -> dict:
        """Serialize model state for JSON storage."""
        serialized = {}
        
        for key, value in state.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {
                    '_type': 'ndarray',
                    'data': value.tolist(),
                    'dtype': str(value.dtype),
                }
            elif isinstance(value, (np.integer, np.floating)):
                serialized[key] = float(value)
            elif isinstance(value, dict):
                serialized[key] = self._serialize_model_state(value)
            elif isinstance(value, list):
                serialized[key] = [
                    self._serialize_model_state(v) if isinstance(v, dict) else v
                    for v in value
                ]
            else:
                serialized[key] = value
        
        return serialized
    
    def _deserialize_model_state(self, state: dict) -> dict:
        """Deserialize model state from JSON."""
        deserialized = {}
        
        for key, value in state.items():
            if isinstance(value, dict) and value.get('_type') == 'ndarray':
                deserialized[key] = np.array(value['data'], dtype=value['dtype'])
            elif isinstance(value, dict):
                deserialized[key] = self._deserialize_model_state(value)
            elif isinstance(value, list):
                deserialized[key] = [
                    self._deserialize_model_state(v) if isinstance(v, dict) else v
                    for v in value
                ]
            else:
                deserialized[key] = value
        
        return deserialized
    
    def _rotate_checkpoints(self, experiment_id: str) -> None:
        """Rotate old checkpoints, keeping only the most recent."""
        pattern = f"{experiment_id}_checkpoint_*.json"
        existing = sorted(self.checkpoint_dir.glob(pattern))
        
        # Delete oldest if we have too many
        while len(existing) >= self.rotation_count:
            existing[0].unlink()
            existing = existing[1:]


class ResumableExperiment:
    """
    Wrapper for running resumable experiments.
    """
    
    def __init__(self, experiment_func, experiment_id: str,
                 checkpoint_dir: str = "data/checkpoints"):
        self.experiment_func = experiment_func
        self.experiment_id = experiment_id
        self.checkpoint_manager = CheckpointManager(checkpoint_dir)
        self.checkpoint_interval = 10  # Checkpoint every N configurations
    
    def run(self, configs: List[dict], 
            checkpoint_interval: int = 10,
            **kwargs) -> List[dict]:
        """
        Run experiment with checkpointing.
        
        Args:
            configs: List of configurations to run
            checkpoint_interval: How often to checkpoint
            **kwargs: Additional arguments for experiment function
        
        Returns:
            List of results
        """
        self.checkpoint_interval = checkpoint_interval
        
        # Check for existing checkpoint
        checkpoint = self.checkpoint_manager.load_checkpoint(self.experiment_id)
        
        if checkpoint:
            print(f"Resuming experiment {self.experiment_id} from tick {checkpoint.tick}")
            results = checkpoint.results_so_far
            remaining = checkpoint.remaining_configs
        else:
            print(f"Starting new experiment {self.experiment_id}")
            results = []
            remaining = configs
        
        # Run remaining configurations
        for i, config in enumerate(remaining):
            try:
                result = self.experiment_func(config, **kwargs)
                results.append(result)
                
                # Checkpoint periodically
                if (i + 1) % self.checkpoint_interval == 0:
                    self._checkpoint(
                        tick=i,
                        config=config,
                        results=results,
                        remaining=remaining[i+1:],
                    )
                    print(f"  Checkpoint saved at config {i+1}/{len(remaining)}")
                
            except Exception as e:
                print(f"  Error at config {i}: {e}")
                # Still checkpoint to preserve progress
                self._checkpoint(
                    tick=i,
                    config=config,
                    results=results,
                    remaining=remaining[i+1:],
                    metadata={'error': str(e)},
                )
        
        # Final checkpoint cleanup
        self.checkpoint_manager.delete_checkpoint(self.experiment_id)
        
        return results
    
    def _checkpoint(self, tick: int, config: dict, results: List[dict],
                    remaining: List[dict], metadata: Optional[dict] = None) -> None:
        """Save checkpoint."""
        self.checkpoint_manager.save_checkpoint(
            experiment_id=self.experiment_id,
            tick=tick,
            config=config,
            model_state={},  # Model state would go here
            results=results,
            remaining_configs=remaining,
            metadata=metadata,
        )
    
    def get_progress(self) -> Optional[dict]:
        """Get current progress."""
        return self.checkpoint_manager.get_progress(self.experiment_id)
    
    def cancel(self) -> None:
        """Cancel experiment and delete checkpoint."""
        self.checkpoint_manager.delete_checkpoint(self.experiment_id)
        print(f"Experiment {self.experiment_id} cancelled")
