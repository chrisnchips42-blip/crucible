"""
CRUCIBLE Theory Plugin System

Base classes and manager for alternative socio-economic theories.
"""

import importlib
import pkgutil
import inspect
from pathlib import Path
from typing import Dict, List, Any, Optional, Type, TYPE_CHECKING
from abc import ABC, abstractmethod
import json
import numpy as np

if TYPE_CHECKING:
    from crucible.config.config import Config
    from crucible.core.entities import Faction, Position
    from crucible.core.model import Model


class TheoryPlugin(ABC):
    """
    Base class for all CRUCIBLE theory plugins.
    
    A theory plugin can override:
    - Faction behavior (movement, bidding, resource accumulation)
    - Contest resolution rules
    - Economic dynamics (overhead, yield, costs)
    - Network evolution
    - Contagion/imitation mechanisms
    
    Theories are loaded at simulation start and can inject
    custom logic at key simulation hooks.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique theory identifier (e.g., 'marxist', 'behavioral')."""
        pass

    @property
    def display_name(self) -> str:
        """Human-readable theory name."""
        return self.name.title()

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def description(self) -> str:
        """Brief description of the theory."""
        return ""

    @property
    def config_schema(self) -> Dict[str, Any]:
        """
        JSON schema for theory-specific configuration parameters.
        
        Example:
        {
            "EXPLOITATION_RATE": {"type": "float", "default": 0.2, "min": 0, "max": 1},
            "CLASS_MOBILITY": {"type": "bool", "default": True}
        }
        """
        return {}

    @property
    def default_config(self) -> Dict[str, Any]:
        """Default values for theory-specific parameters."""
        schema = self.config_schema
        return {k: v.get('default', None) for k, v in schema.items()}

    def activate(self, model: 'Model') -> None:
        """
        Called when theory is activated at simulation start.
        
        Use this to:
        - Initialize theory-specific state
        - Modify initial faction properties
        - Set up tracking structures
        
        Args:
            model: The Model instance being initialized
        """
        pass

    def deactivate(self) -> None:
        """Called when simulation ends."""
        pass

    def initialize_faction(self, faction: 'Faction', model: 'Model', rng: np.random.Generator) -> None:
        """
        Called during faction initialization.
        
        Use this to set theory-specific faction properties
        (e.g., class membership, cognitive parameters).
        
        Args:
            faction: The Faction being initialized
            model: The Model instance
            rng: Random number generator
        """
        pass

    def on_faction_step(self, faction: 'Faction', model: 'Model', rng: np.random.Generator) -> None:
        """
        Called each tick for each faction, before standard behavior.
        
        Use this to inject custom faction behavior.
        
        Args:
            faction: The faction taking its turn
            model: The Model instance
            rng: Random number generator
        """
        pass

    def on_movement(self, faction: 'Faction', model: 'Model', rng: np.random.Generator) -> Optional[int]:
        """
        Called when faction chooses where to move.
        
        Return a position ID to override standard movement,
        or None to use standard behavior.
        
        Args:
            faction: The moving faction
            model: The Model instance
            rng: Random number generator
            
        Returns:
            Position ID to move to, or None for standard behavior
        """
        return None

    def on_bid_calculation(self, faction: 'Faction', fit: float, base_bid: float,
                           model: 'Model', rng: np.random.Generator) -> float:
        """
        Called when calculating bid score for contest.
        
        Return modified bid value.
        
        Args:
            faction: The bidding faction
            fit: Calculated fit score
            base_bid: Standard bid from Faction.bid_score()
            model: The Model instance
            rng: Random number generator
            
        Returns:
            Modified bid score
        """
        return base_bid

    def on_contest_result(self, winner: 'Faction', loser: 'Faction', 
                          position: 'Position', result: Any,
                          model: 'Model', rng: np.random.Generator) -> None:
        """
        Called after contest resolution.
        
        Use this to apply theory-specific consequences
        (e.g., class consciousness, reputation changes).
        
        Args:
            winner: Winning faction
            loser: Losing faction
            position: The contested position
            result: ContestResult object
            model: The Model instance
            rng: Random number generator
        """
        pass

    def on_contagion(self, influencer: 'Faction', target: 'Faction',
                     model: 'Model', rng: np.random.Generator) -> Optional[bool]:
        """
        Called during contagion/imitation phase.
        
        Return True/False to override standard contagion,
        or None to use standard behavior.
        
        Args:
            influencer: The faction being imitated
            target: The faction potentially imitating
            model: The Model instance
            rng: Random number generator
            
        Returns:
            True if imitation occurs, False if not, None for standard
        """
        return None

    def on_economic_update(self, faction: 'Faction', model: 'Model',
                           rng: np.random.Generator) -> Optional[bool]:
        """
        Called during economic resource update.
        
        Return True to skip standard economic update,
        or None to use standard behavior.
        
        Args:
            faction: The faction updating resources
            model: The Model instance
            rng: Random number generator
            
        Returns:
            True to skip standard update, None for standard
        """
        return None

    def get_metrics(self, model: 'Model') -> Dict[str, float]:
        """
        Return theory-specific metrics for logging.
        
        Args:
            model: The Model instance
            
        Returns:
            Dict of metric name -> value
        """
        return {}

    def to_dict(self) -> Dict[str, Any]:
        """Serialize theory state for checkpointing."""
        return {
            'name': self.name,
            'version': self.version,
            'config': self.default_config,
        }

    def from_dict(self, data: Dict[str, Any]) -> None:
        """Restore theory state from checkpoint."""
        pass


class TheoryManager:
    """
    Manages theory discovery, loading, and lifecycle.

    Auto-discovers theories from:
    - Built-in crucible/theories/ directory
    - User theories in ~/.crucible/theories/
    - Paths specified in CRUCIBLE_THEORIES env var

    NOTE: This class no longer uses the singleton pattern.
    Create instances explicitly or use create_theory_manager().
    """
    
    def __init__(self):
        self.theory_dirs: List[str] = []
        self.theories: Dict[str, TheoryPlugin] = {}
        self._active_theory: Optional[TheoryPlugin] = None

        self._add_default_dirs()

    @classmethod
    def create(cls) -> 'TheoryManager':
        """Create a new TheoryManager instance."""
        manager = cls()
        manager.discover()
        return manager
    
    def _add_default_dirs(self) -> None:
        """Add default theory directories."""
        # Built-in theories
        builtin_dir = Path(__file__).parent
        if builtin_dir.exists():
            self.theory_dirs.append(str(builtin_dir))
        
        # User theories
        user_dir = Path.home() / '.crucible' / 'theories'
        if user_dir.exists():
            self.theory_dirs.append(str(user_dir))
        
        # Environment variable paths
        import os
        env_paths = os.environ.get('CRUCIBLE_THEORIES', '')
        if env_paths:
            self.theory_dirs.extend(env_paths.split(':'))
    
    def discover(self) -> List[str]:
        """
        Discover all available theories.
        
        Returns list of loaded theory names.
        """
        loaded = []
        
        for theory_dir in self.theory_dirs:
            dir_path = Path(theory_dir)
            if not dir_path.exists():
                continue
            
            # Find all Python modules in directory
            for module_info in pkgutil.iter_modules([str(dir_path)]):
                module_name = module_info.name
                if module_name.startswith('_') or module_name == 'base':
                    continue
                
                try:
                    # Load module
                    spec = importlib.util.spec_from_file_location(
                        module_name,
                        dir_path / f"{module_name}.py"
                    )
                    if spec is None or spec.loader is None:
                        continue
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    
                    # Find TheoryPlugin subclasses
                    for name, obj in inspect.getmembers(module, inspect.isclass):
                        if issubclass(obj, TheoryPlugin) and obj != TheoryPlugin:
                            # Check if it has a concrete 'name' property
                            try:
                                instance = obj()
                                if instance.name and not instance.name.startswith('<'):
                                    self.register(instance)
                                    loaded.append(instance.name)
                            except (TypeError, NotImplementedError):
                                # Abstract class or missing name
                                pass
                    
                except Exception as e:
                    print(f"Warning: Failed to load theory {module_name}: {e}")
        
        return loaded
    
    def register(self, theory: TheoryPlugin) -> None:
        """Register a theory."""
        self.theories[theory.name] = theory
        theory.activate(None)  # Activate without model for initial registration
    
    def unregister(self, theory_name: str) -> None:
        """Unregister a theory."""
        if theory_name not in self.theories:
            return
        
        theory = self.theories[theory_name]
        theory.deactivate()
        del self.theories[theory_name]
        
        if self._active_theory and self._active_theory.name == theory_name:
            self._active_theory = None
    
    def get_theory(self, name: str) -> Optional[TheoryPlugin]:
        """Get a theory by name."""
        if name is None or name.lower() == 'classical':
            # Return classical as default
            if 'classical' in self.theories:
                return self.theories['classical']
            # Fallback: create classical inline
            from .classical import ClassicalTheory
            return ClassicalTheory()
        return self.theories.get(name.lower())
    
    def set_active_theory(self, name: str, model: 'Model') -> None:
        """
        Set the active theory for a simulation.
        
        Args:
            name: Theory name
            model: The Model instance
        """
        theory = self.get_theory(name)
        if theory is None:
            available = list(self.theories.keys())
            raise ValueError(f"Unknown theory '{name}'. Available: {available}")
        
        # Deactivate previous theory
        if self._active_theory:
            self._active_theory.deactivate()
        
        # Activate new theory
        self._active_theory = theory
        theory.activate(model)
    
    def get_active_theory(self) -> Optional[TheoryPlugin]:
        """Get the currently active theory."""
        return self._active_theory
    
    def list_theories(self) -> List[Dict[str, str]]:
        """List all available theories with metadata."""
        return [
            {
                'name': t.name,
                'display_name': t.display_name,
                'version': t.version,
                'description': t.description,
            }
            for t in self.theories.values()
        ]
    
    def get_config_schema(self, theory_name: str) -> Dict[str, Any]:
        """Get configuration schema for a theory."""
        theory = self.get_theory(theory_name)
        if theory:
            return theory.config_schema
        return {}


# Global convenience functions
# NOTE: Prefer creating TheoryManager explicitly for dependency injection

_default_theory_manager: Optional[TheoryManager] = None


def get_theory_manager() -> TheoryManager:
    """
    Get or create default theory manager.
    
    DEPRECATED: Prefer creating TheoryManager explicitly via TheoryManager.create().
    This function exists for backward compatibility.
    """
    global _default_theory_manager
    if _default_theory_manager is None:
        _default_theory_manager = TheoryManager.create()
    return _default_theory_manager


def create_theory_manager() -> TheoryManager:
    """
    Create a new TheoryManager instance.
    
    Preferred approach for dependency injection.
    
    Returns:
        New TheoryManager instance with theories discovered
    """
    return TheoryManager.create()


def get_theory(name: str) -> Optional[TheoryPlugin]:
    """Get a theory by name using the default manager."""
    return get_theory_manager().get_theory(name)


# Decorator for easy theory registration (uses default manager)
def theory_plugin(cls):
    """Decorator to automatically register a theory class."""
    instance = cls()
    get_theory_manager().register(instance)
    return cls
