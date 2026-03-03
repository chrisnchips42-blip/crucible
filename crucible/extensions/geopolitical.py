"""
CRUCIBLE Geopolitical Model Extension

Wraps MultiDimensionalModel with three named dimensions for geopolitical modeling:
- Dimension 0: ECONOMIC (0=planned/closed, 1=market/open)
- Dimension 1: GOVERNANCE (0=authoritarian, 1=democratic)
- Dimension 2: FOREIGN_POLICY (0=isolationist, 1=interventionist)

Uses weighted Euclidean distance with configurable dimension weights.
"""

from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

# Use absolute imports to avoid relative import issues
from crucible.extensions.multidimensional import (
    MultiDimensionalModel,
    MultiDimensionalConfig,
    MultiDimensionalFaction,
    MultiDimensionalPosition,
)


class GeopoliticalDimension(Enum):
    """Named dimensions for geopolitical modeling."""
    ECONOMIC = 0          # 0=planned/closed, 1=market/open
    GOVERNANCE = 1        # 0=authoritarian, 1=democratic
    FOREIGN_POLICY = 2    # 0=isolationist, 1=interventionist


@dataclass
class GeopoliticalConfig:
    """
    Configuration for geopolitical simulations.
    
    Attributes:
        economic_weight: Weight for economic dimension (default 0.3)
        governance_weight: Weight for governance dimension (default 0.4)
        foreign_policy_weight: Weight for foreign policy dimension (default 0.3)
        n_positions: Number of positions in the network
        n_factions: Number of factions in the simulation
        seed: Random seed for reproducibility
        noise_std: Standard deviation for perceptual noise
        capital_weight: Weight for capital in bid calculations
    """
    economic_weight: float = 0.3
    governance_weight: float = 0.4
    foreign_policy_weight: float = 0.3
    n_positions: int = 25
    n_factions: int = 60
    seed: int = 42
    noise_std: float = 0.0
    capital_weight: float = 0.5
    
    def __post_init__(self):
        """Validate weights sum to 1.0."""
        total = (self.economic_weight + self.governance_weight + 
                 self.foreign_policy_weight)
        if not np.isclose(total, 1.0):
            raise ValueError(
                f"Dimension weights must sum to 1.0, got {total}"
            )
    
    @property
    def weights_array(self) -> np.ndarray:
        """Get weights as numpy array."""
        return np.array([
            self.economic_weight,
            self.governance_weight,
            self.foreign_policy_weight
        ])
    
    def to_multidimensional_config(self) -> MultiDimensionalConfig:
        """Convert to MultiDimensionalConfig."""
        return MultiDimensionalConfig(
            n_dimensions=3,
            agenda_dim_weights=list(self.weights_array),
            distance_metric='euclidean',
        )


class GeopoliticalFaction(MultiDimensionalFaction):
    """
    Faction with geopolitical agenda vector and named dimension access.
    
    Extends MultiDimensionalFaction with convenience methods for
    accessing specific geopolitical dimensions.
    """
    
    def __init__(self, id: int, agenda: np.ndarray, 
                 capital: float = 1.0, name: str = ""):
        super().__init__(id, agenda, capital)
        self.name = name or f"Faction_{id}"
        
        # Validate 3D agenda
        if len(agenda) != 3:
            raise ValueError(
                f"GeopoliticalFaction requires 3D agenda, got {len(agenda)}"
            )
    
    @property
    def economic_position(self) -> float:
        """Get economic dimension position (0=planned, 1=market)."""
        return self.agenda[GeopoliticalDimension.ECONOMIC.value]
    
    @property
    def governance_position(self) -> float:
        """Get governance dimension position (0=authoritarian, 1=democratic)."""
        return self.agenda[GeopoliticalDimension.GOVERNANCE.value]
    
    @property
    def foreign_policy_position(self) -> float:
        """Get foreign policy dimension position (0=isolationist, 1=interventionist)."""
        return self.agenda[GeopoliticalDimension.FOREIGN_POLICY.value]
    
    def get_dimension(self, dimension: GeopoliticalDimension) -> float:
        """Get position on a specific dimension."""
        return self.agenda[dimension.value]
    
    def set_dimension(self, dimension: GeopoliticalDimension, 
                      value: float) -> None:
        """Set position on a specific dimension."""
        self.agenda[dimension.value] = np.clip(value, 0, 1)
    
    def describe_position(self) -> str:
        """Get human-readable description of faction's position."""
        eco_desc = "market" if self.economic_position > 0.5 else "planned"
        gov_desc = "democratic" if self.governance_position > 0.5 else "authoritarian"
        fp_desc = "interventionist" if self.foreign_policy_position > 0.5 else "isolationist"
        
        return f"{self.name}: {eco_desc} economy, {gov_desc} governance, {fp_desc} foreign policy"


class GeopoliticalPosition(MultiDimensionalPosition):
    """
    Position with geopolitical requirements and named dimension access.
    """
    
    def __init__(self, id: int, requirements: np.ndarray,
                 capacity: float = 1.0, resistance: float = 0.1,
                 name: str = ""):
        super().__init__(id, requirements, capacity, resistance)
        self.name = name or f"Position_{id}"
        
        # Validate 3D requirements
        if len(requirements) != 3:
            raise ValueError(
                f"GeopoliticalPosition requires 3D requirements, got {len(requirements)}"
            )
    
    @property
    def economic_requirement(self) -> float:
        """Get economic dimension requirement."""
        return self.requirements[GeopoliticalDimension.ECONOMIC.value]
    
    @property
    def governance_requirement(self) -> float:
        """Get governance dimension requirement."""
        return self.requirements[GeopoliticalDimension.GOVERNANCE.value]
    
    @property
    def foreign_policy_requirement(self) -> float:
        """Get foreign policy dimension requirement."""
        return self.requirements[GeopoliticalDimension.FOREIGN_POLICY.value]


class GeopoliticalModel:
    """
    Geopolitical simulation model with three named dimensions.
    
    This class wraps MultiDimensionalModel and provides:
    - Named dimension access (ECONOMIC, GOVERNANCE, FOREIGN_POLICY)
    - Weighted Euclidean distance metric
    - Real-world faction template integration
    - Geopolitical analysis methods
    
    Example:
        >>> config = GeopoliticalConfig(seed=42)
        >>> model = GeopoliticalModel(config)
        >>> model.add_faction_from_template('united_states')
        >>> model.add_faction_from_template('china')
        >>> results = model.run(n_ticks=1000)
    """
    
    # Default weights as specified
    DEFAULT_WEIGHTS = {
        'economic': 0.3,
        'governance': 0.4,
        'foreign_policy': 0.3
    }
    
    def __init__(self, config: Optional[GeopoliticalConfig] = None):
        """
        Initialize the GeopoliticalModel.
        
        Args:
            config: GeopoliticalConfig instance. If None, uses defaults.
        """
        self.config = config or GeopoliticalConfig()
        
        # Create underlying MultiDimensionalModel
        self._model = MultiDimensionalModel(
            n_positions=self.config.n_positions,
            n_factions=self.config.n_factions,
            n_dimensions=3,
            seed=self.config.seed,
            config=self.config.to_multidimensional_config()
        )
        
        # Replace positions and factions with geopolitical versions
        self._convert_to_geopolitical()
        
        # Faction name mapping
        self._faction_names: Dict[int, str] = {}
        
        # Event history
        self.event_history: List[Dict[str, Any]] = []
    
    def _convert_to_geopolitical(self) -> None:
        """Convert internal model structures to geopolitical versions."""
        # Convert positions
        new_positions = {}
        for pos_id, pos in self._model.positions.items():
            new_positions[pos_id] = GeopoliticalPosition(
                id=pos.id,
                requirements=pos.requirements,
                capacity=pos.capacity,
                resistance=pos.resistance
            )
        self._model.positions = new_positions
        
        # Convert factions
        new_factions = {}
        for fac_id, fac in self._model.factions.items():
            new_factions[fac_id] = GeopoliticalFaction(
                id=fac.id,
                agenda=fac.agenda,
                capital=fac.capital
            )
        self._model.factions = new_factions
    
    @property
    def positions(self) -> Dict[int, GeopoliticalPosition]:
        """Get positions dictionary."""
        return self._model.positions
    
    @property
    def factions(self) -> Dict[int, GeopoliticalFaction]:
        """Get factions dictionary."""
        return self._model.factions
    
    @property
    def tick(self) -> int:
        """Get current tick."""
        return self._model.tick
    
    @property
    def rng(self) -> np.random.Generator:
        """Get random number generator."""
        return self._model.rng
    
    def add_faction(self, id: int, agenda: List[float], 
                    capital: float = 1.0, name: str = "") -> GeopoliticalFaction:
        """
        Add a faction with specified agenda.
        
        Args:
            id: Faction ID
            agenda: 3D agenda vector [economic, governance, foreign_policy]
            capital: Initial capital
            name: Optional faction name
            
        Returns:
            Created GeopoliticalFaction
        """
        agenda_array = np.array(agenda, dtype=np.float64)
        if len(agenda_array) != 3:
            raise ValueError("Agenda must be 3D vector")
        
        faction = GeopoliticalFaction(
            id=id,
            agenda=agenda_array,
            capital=capital,
            name=name
        )
        
        self.factions[id] = faction
        self._faction_names[id] = name or f"Faction_{id}"
        
        # Place on random position
        pos_id = self.rng.choice(list(self.positions.keys()))
        faction.position_id = pos_id
        self.positions[pos_id].add_occupant(id)
        
        return faction
    
    def add_faction_from_template(self, template_name: str,
                                   faction_loader=None) -> GeopoliticalFaction:
        """
        Add a faction from a real-world template.
        
        Args:
            template_name: Name of faction template (e.g., 'united_states')
            faction_loader: Optional FactionTemplateLoader instance
            
        Returns:
            Created GeopoliticalFaction
        """
        if faction_loader is None:
            from ..data.faction_loader import FactionTemplateLoader
            faction_loader = FactionTemplateLoader()
        
        template = faction_loader.get_template(template_name)
        if template is None:
            raise ValueError(f"Template '{template_name}' not found")
        
        # Get next available ID
        next_id = max(self.factions.keys(), default=-1) + 1
        
        # Create faction from template
        faction = self.add_faction(
            id=next_id,
            agenda=template.agenda,
            capital=template.capital / 100.0,  # Scale to 0-1
            name=template.display_name
        )
        
        # Store template metadata
        faction.metadata = template.metadata
        
        return faction
    
    def calculate_distance(self, agenda1: np.ndarray, 
                           agenda2: np.ndarray) -> float:
        """
        Calculate weighted Euclidean distance between two agendas.
        
        Args:
            agenda1: First agenda vector
            agenda2: Second agenda vector
            
        Returns:
            Weighted Euclidean distance
        """
        weights = self.config.weights_array
        diff = agenda1 - agenda2
        weighted_diff = diff * weights
        return np.sqrt(np.sum(weighted_diff ** 2))
    
    def calculate_fit(self, faction: GeopoliticalFaction,
                      position: GeopoliticalPosition) -> float:
        """
        Calculate fit between faction agenda and position requirements.
        
        Uses weighted Euclidean distance, converted to fit score.
        
        Args:
            faction: Faction to evaluate
            position: Position to evaluate against
            
        Returns:
            Fit score in [0, 1] where 1 is perfect fit
        """
        distance = self.calculate_distance(
            faction.agenda, 
            position.requirements
        )
        # Convert distance to fit (max distance is sqrt(3) for unit cube)
        max_distance = np.sqrt(3)
        fit = 1.0 - min(distance / max_distance, 1.0)
        return fit
    
    def step(self) -> Dict[str, Any]:
        """
        Execute one simulation tick.
        
        Returns:
            Dictionary with tick information
        """
        result = self._model.step()
        
        # Record events for narrative generation
        self._record_events()
        
        return result
    
    def _record_events(self) -> None:
        """Record significant events for narrative generation."""
        # Check for faction extinctions
        for fac_id, faction in self.factions.items():
            if hasattr(faction, 'is_extinct') and faction.is_extinct:
                self.event_history.append({
                    'event_type': 'FACTION_EXTINCT',
                    'tick': self.tick,
                    'data': {
                        'faction_id': fac_id,
                        'faction_name': self._faction_names.get(fac_id, f'Faction_{fac_id}')
                    }
                })
    
    def run(self, n_ticks: int = 1000) -> Dict[str, Any]:
        """
        Run simulation to completion.
        
        Args:
            n_ticks: Number of ticks to simulate
            
        Returns:
            Simulation summary dictionary
        """
        for _ in range(n_ticks):
            self.step()
        
        return self.get_summary()
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get simulation summary.
        
        Returns:
            Dictionary with simulation results
        """
        base_summary = self._model.get_summary()
        
        # Add geopolitical-specific metrics
        active_factions = [f for f in self.factions.values() 
                          if not getattr(f, 'is_extinct', False)]
        
        # Calculate bloc formation (clustering by governance)
        if len(active_factions) >= 2:
            democratic = [f for f in active_factions 
                         if f.governance_position > 0.5]
            authoritarian = [f for f in active_factions 
                            if f.governance_position <= 0.5]
            
            bloc_metrics = {
                'democratic_bloc_size': len(democratic),
                'authoritarian_bloc_size': len(authoritarian),
                'democratic_avg_capital': np.mean([f.capital for f in democratic]) if democratic else 0,
                'authoritarian_avg_capital': np.mean([f.capital for f in authoritarian]) if authoritarian else 0,
            }
        else:
            bloc_metrics = {
                'democratic_bloc_size': 0,
                'authoritarian_bloc_size': 0,
                'democratic_avg_capital': 0,
                'authoritarian_avg_capital': 0,
            }
        
        return {
            **base_summary,
            'event_history': self.event_history,
            'faction_names': self._faction_names.copy(),
            **bloc_metrics
        }
    
    def get_faction_trajectories(self) -> Dict[int, Dict[str, List[float]]]:
        """
        Get capital trajectories for all factions.
        
        Returns:
            Dictionary mapping faction IDs to trajectory data
        """
        trajectories = {}
        for fac_id, faction in self.factions.items():
            if hasattr(faction, 'fit_history'):
                trajectories[fac_id] = {
                    'capital': [faction.capital],  # Would need to track over time
                    'fit': faction.fit_history,
                    'name': self._faction_names.get(fac_id, f'Faction_{fac_id}')
                }
        return trajectories
    
    def analyze_dimension_importance(self) -> Dict[str, float]:
        """
        Analyze which dimensions most affect faction success.
        
        Returns:
            Dictionary with importance scores per dimension
        """
        active = [f for f in self.factions.values() 
                 if not getattr(f, 'is_extinct', False)]
        
        if len(active) < 2:
            return {
                'economic': 0.0,
                'governance': 0.0,
                'foreign_policy': 0.0
            }
        
        # Correlation between each dimension and capital
        capitals = np.array([f.capital for f in active])
        
        correlations = {}
        for dim in GeopoliticalDimension:
            values = np.array([f.get_dimension(dim) for f in active])
            corr = np.corrcoef(values, capitals)[0, 1]
            correlations[dim.name.lower()] = abs(corr) if not np.isnan(corr) else 0.0
        
        return correlations
    
    def visualize_agenda_space(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get agenda positions for visualization.
        
        Returns:
            Tuple of (faction_agendas, position_requirements)
        """
        return self._model.visualize_agenda_space()


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_geopolitical_model(
    factions: Optional[List[str]] = None,
    n_ticks: int = 1000,
    seed: int = 42,
    config: Optional[GeopoliticalConfig] = None
) -> Tuple[GeopoliticalModel, Dict[str, Any]]:
    """
    Create and run a geopolitical model with specified factions.
    
    Args:
        factions: List of faction template names. If None, uses random initialization.
        n_ticks: Number of ticks to simulate
        seed: Random seed
        config: Optional GeopoliticalConfig
        
    Returns:
        Tuple of (model, results)
    """
    if config is None:
        config = GeopoliticalConfig(seed=seed)
    else:
        config.seed = seed
    
    model = GeopoliticalModel(config)
    
    # Add factions from templates if specified
    if factions:
        from ..data.faction_loader import FactionTemplateLoader
        loader = FactionTemplateLoader()
        
        for name in factions:
            model.add_faction_from_template(name, loader)
    
    results = model.run(n_ticks)
    
    return model, results
