"""
Marxist Theory - Class Struggle Dynamics

Extends CRUCIBLE with Marxist socio-economic concepts:
- Factions have inherent class (capitalist/worker)
- Exploitation: capitalists extract surplus from workers
- Class consciousness: workers may unite against capitalists
- Revolution: workers can overthrow capitalist dominance
- Capital accumulation differs by class

Key Parameters:
- MARXIST_EXPLOITATION_RATE: Fraction of worker yield taken by capitalists
- MARXIST_CLASS_MOBILITY: Whether factions can change class
- MARXIST_REVOLUTION_THRESHOLD: Capital inequality triggering revolution
- MARXIST_SOLIDARITY: Worker solidarity bonus in contests
"""

from typing import Dict, Any, Optional, TYPE_CHECKING
from enum import Enum
import numpy as np

from crucible.theories.base import TheoryPlugin

if TYPE_CHECKING:
    from crucible.core.entities import Faction, Position
    from crucible.core.model import Model


class ClassStatus(Enum):
    """Economic class membership."""
    CAPITALIST = "capitalist"
    WORKER = "worker"
    PETITE_BOURGEOISIE = "petite_bourgeoisie"  # Small owners


class MarxistTheory(TheoryPlugin):
    """
    Marxist class struggle theory.
    
    Factions are divided into economic classes with different
    accumulation dynamics. Capitalists exploit workers by
    extracting surplus value. Workers may develop class
    consciousness and unite against capitalist dominance.
    
    Key dynamics:
    - Exploitation: Workers lose fraction of yield to capitalists
    - Class solidarity: Workers get bonus against capitalists
    - Revolution: If inequality exceeds threshold, workers unite
    - Mobility: Small chance for workers to become capitalists
    """

    @property
    def name(self) -> str:
        return "marxist"

    @property
    def display_name(self) -> str:
        return "Marxist (Class Struggle)"

    @property
    def description(self) -> str:
        return "Class-based dynamics with exploitation, solidarity, and revolution"

    @property
    def config_schema(self) -> Dict[str, Any]:
        return {
            "MARXIST_EXPLOITATION_RATE": {
                "type": "float",
                "default": 0.3,
                "min": 0,
                "max": 1,
                "description": "Fraction of worker yield extracted by capitalists"
            },
            "MARXIST_CLASS_MOBILITY": {
                "type": "bool",
                "default": True,
                "description": "Allow class mobility (workers becoming capitalists)"
            },
            "MARXIST_MOBILITY_RATE": {
                "type": "float",
                "default": 0.01,
                "min": 0,
                "max": 0.5,
                "description": "Per-tick probability of class mobility"
            },
            "MARXIST_REVOLUTION_THRESHOLD": {
                "type": "float",
                "default": 0.8,
                "min": 0.5,
                "max": 1.0,
                "description": "Gini coefficient triggering worker solidarity"
            },
            "MARXIST_SOLIDARITY_BONUS": {
                "type": "float",
                "default": 0.2,
                "min": 0,
                "max": 1,
                "description": "Bid bonus for workers contesting capitalists"
            },
            "MARXIST_INITIAL_CAPITALIST_FRACTION": {
                "type": "float",
                "default": 0.2,
                "min": 0.05,
                "max": 0.5,
                "description": "Initial fraction of capitalist factions"
            },
        }

    @property
    def default_config(self) -> Dict[str, Any]:
        return {
            "MARXIST_EXPLOITATION_RATE": 0.3,
            "MARXIST_CLASS_MOBILITY": True,
            "MARXIST_MOBILITY_RATE": 0.01,
            "MARXIST_REVOLUTION_THRESHOLD": 0.8,
            "MARXIST_SOLIDARITY_BONUS": 0.2,
            "MARXIST_INITIAL_CAPITALIST_FRACTION": 0.2,
        }

    def __init__(self):
        self._class_data: Dict[int, ClassStatus] = {}
        # NOTE: _surplus_value tracks per-tick flow of extracted surplus, not accumulated stock
        # Surplus is reset after each distribution cycle (see on_economic_update line ~194)
        # This is intentional: represents flow of value, not stored capital
        self._surplus_value: Dict[int, float] = {}  # Capitalist ID -> extracted surplus (per-tick flow)
        self._class_consciousness: Dict[int, float] = {}  # Worker ID -> consciousness level
        self._revolution_active: bool = False

    def activate(self, model: Optional['Model']) -> None:
        """Reset theory state on activation."""
        self._class_data = {}
        self._surplus_value = {}
        self._class_consciousness = {}
        self._revolution_active = False

    def initialize_faction(self, faction: 'Faction', model: 'Model', rng: np.random.Generator) -> None:
        """Assign class membership during faction initialization."""
        cfg = model.cfg
        
        # Get theory-specific config
        capitalist_fraction = getattr(cfg, 'MARXIST_INITIAL_CAPITALIST_FRACTION', 
                                       self.default_config['MARXIST_INITIAL_CAPITALIST_FRACTION'])
        
        # Assign class based on initial capital and random assignment
        if rng.random() < capitalist_fraction:
            # Capitalist: higher starting capital
            faction.capital = rng.uniform(2.0, 5.0)
            self._class_data[faction.id] = ClassStatus.CAPITALIST
        else:
            # Worker: standard starting capital
            faction.capital = rng.uniform(0.5, 1.5)
            self._class_data[faction.id] = ClassStatus.WORKER
        
        # Initialize tracking
        self._surplus_value[faction.id] = 0.0
        self._class_consciousness[faction.id] = 0.0

    def on_economic_update(self, faction: 'Faction', model: 'Model',
                           rng: np.random.Generator) -> Optional[bool]:
        """
        Apply Marxist economic dynamics.
        
        - Workers lose fraction of yield to exploitation
        - Capitalists receive surplus value from workers
        """
        cfg = model.cfg
        exploitation_rate = getattr(cfg, 'MARXIST_EXPLOITATION_RATE',
                                     self.default_config['MARXIST_EXPLOITATION_RATE'])
        
        faction_class = self._class_data.get(faction.id, ClassStatus.WORKER)
        
        if faction_class == ClassStatus.WORKER and faction.position_id is not None:
            # Worker produces yield but loses fraction to exploitation
            position = model.positions[faction.position_id]
            if not position.is_failed:
                true_fit = 1.0 - abs(faction.agenda - position.requirement)
                true_fit = max(0, true_fit)
                
                # Calculate surplus value
                surplus = cfg.YIELD * true_fit * exploitation_rate
                self._surplus_value[faction.id] = surplus
                
                # Reduce worker capital by exploitation
                faction.capital = max(0, faction.capital - surplus)
                
                # Increase class consciousness based on exploitation
                self._class_consciousness[faction.id] = min(
                    1.0, 
                    self._class_consciousness[faction.id] + surplus * 0.1
                )
        
        elif faction_class == ClassStatus.CAPITALIST:
            # Capitalist receives surplus from all workers
            total_surplus = sum(self._surplus_value.values())
            n_capitalists = sum(1 for c in self._class_data.values() 
                               if c == ClassStatus.CAPITALIST)
            if n_capitalists > 0:
                faction.capital += total_surplus / n_capitalists
            
            # Reset surplus tracking
            self._surplus_value = {k: 0.0 for k in self._surplus_value}
        
        return None  # Continue with standard economic update

    def on_bid_calculation(self, faction: 'Faction', fit: float, base_bid: float,
                           model: 'Model', rng: np.random.Generator) -> float:
        """
        Apply class solidarity bonus.
        
        Workers get a bid bonus when contesting against capitalists.
        """
        cfg = model.cfg
        solidarity_bonus = getattr(cfg, 'MARXIST_SOLIDARITY_BONUS',
                                    self.default_config['MARXIST_SOLIDARITY_BONUS'])
        
        faction_class = self._class_data.get(faction.id, ClassStatus.WORKER)
        
        if faction_class == ClassStatus.WORKER and self._revolution_active:
            # Workers united: significant bonus
            return base_bid * (1 + solidarity_bonus * 2)
        elif faction_class == ClassStatus.WORKER:
            # Individual worker: small bonus based on consciousness
            consciousness = self._class_consciousness.get(faction.id, 0)
            return base_bid * (1 + solidarity_bonus * consciousness)
        
        return base_bid

    def on_faction_step(self, faction: 'Faction', model: 'Model', 
                        rng: np.random.Generator) -> None:
        """
        Handle class mobility and revolution conditions.
        """
        cfg = model.cfg
        
        # Check for revolution condition
        gini = model.metrics.get('gini', [])
        if gini:
            revolution_threshold = getattr(cfg, 'MARXIST_REVOLUTION_THRESHOLD',
                                           self.default_config['MARXIST_REVOLUTION_THRESHOLD'])
            if gini[-1] > revolution_threshold:
                self._revolution_active = True
                # Boost consciousness for all workers
                for fid in self._class_consciousness:
                    if self._class_data.get(fid) == ClassStatus.WORKER:
                        self._class_consciousness[fid] = min(1.0, 
                            self._class_consciousness[fid] + 0.05)
            else:
                self._revolution_active = False
        
        # Class mobility (workers becoming capitalists)
        class_mobility = getattr(cfg, 'MARXIST_CLASS_MOBILITY',
                                  self.default_config['MARXIST_CLASS_MOBILITY'])
        if class_mobility and faction.capital > 10.0:
            mobility_rate = getattr(cfg, 'MARXIST_MOBILITY_RATE',
                                    self.default_config['MARXIST_MOBILITY_RATE'])
            if self._class_data.get(faction.id) == ClassStatus.WORKER:
                if rng.random() < mobility_rate:
                    self._class_data[faction.id] = ClassStatus.CAPITALIST
                    self._class_consciousness[faction.id] = 0.0

    def get_metrics(self, model: 'Model') -> Dict[str, float]:
        """Return Marxist-specific metrics."""
        active = [f for f in model.factions.values() if not f.is_extinct]
        if not active:
            return {}
        
        n_capitalists = sum(1 for f in active 
                           if self._class_data.get(f.id) == ClassStatus.CAPITALIST)
        n_workers = sum(1 for f in active 
                       if self._class_data.get(f.id) == ClassStatus.WORKER)
        
        avg_consciousness = np.mean([
            self._class_consciousness.get(f.id, 0) 
            for f in active 
            if self._class_data.get(f.id) == ClassStatus.WORKER
        ]) if n_workers > 0 else 0.0
        
        return {
            'n_capitalists': n_capitalists,
            'n_workers': n_workers,
            'class_ratio': n_capitalists / max(1, n_workers),
            'avg_class_consciousness': avg_consciousness,
            'revolution_active': 1.0 if self._revolution_active else 0.0,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize theory state."""
        return {
            **super().to_dict(),
            'class_data': {str(k): v.value for k, v in self._class_data.items()},
            'class_consciousness': self._class_consciousness,
            'revolution_active': self._revolution_active,
        }

    def from_dict(self, data: Dict[str, Any]) -> None:
        """Restore theory state."""
        if 'class_data' in data:
            self._class_data = {
                int(k): ClassStatus(v) for k, v in data['class_data'].items()
            }
        if 'class_consciousness' in data:
            self._class_consciousness = data['class_consciousness']
        if 'revolution_active' in data:
            self._revolution_active = data['revolution_active']
