"""
CRUCIBLE Multi-Dimensional Agenda Extension

Extends the core model to support vector-valued agendas and requirements.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import networkx as nx


@dataclass
class MultiDimensionalConfig:
    """Configuration for multi-dimensional simulation."""
    n_dimensions: int = 2
    agenda_dim_weights: Optional[List[float]] = None  # Weight per dimension
    distance_metric: str = 'euclidean'  # euclidean, manhattan, chebyshev
    correlation_matrix: Optional[np.ndarray] = None  # Agenda dimension correlations


class MultiDimensionalPosition:
    """
    Position with multi-dimensional requirements.
    """
    
    def __init__(self, id: int, requirements: np.ndarray,
                 capacity: float = 1.0, resistance: float = 0.1):
        self.id = id
        self.requirements = requirements  # Vector of requirements
        self.n_dims = len(requirements)
        self.capacity = capacity
        self.resistance = resistance
        self.occupants: List[int] = []
        self.is_failed = False
    
    def get_fit(self, agenda: np.ndarray, 
                weights: Optional[np.ndarray] = None) -> float:
        """
        Calculate fit between agenda and requirements.
        
        Args:
            agenda: Faction's agenda vector
            weights: Optional dimension weights
        
        Returns:
            Fit score in [0, 1]
        """
        if weights is None:
            weights = np.ones(self.n_dims) / self.n_dims
        
        # Weighted distance
        diff = np.abs(self.requirements - agenda)
        weighted_diff = diff * weights
        
        # Normalize to [0, 1] where 1 is perfect fit
        distance = np.sum(weighted_diff)
        fit = 1.0 - min(distance, 1.0)
        
        return fit
    
    def add_occupant(self, faction_id: int) -> None:
        self.occupants.append(faction_id)
    
    def remove_occupant(self, faction_id: int) -> None:
        if faction_id in self.occupants:
            self.occupants.remove(faction_id)


class MultiDimensionalFaction:
    """
    Faction with multi-dimensional agenda.
    """
    
    def __init__(self, id: int, agenda: np.ndarray, capital: float = 1.0):
        self.id = id
        self.agenda = agenda  # Vector of positions
        self.n_dims = len(agenda)
        self.capital = capital
        self.position_id: Optional[int] = None
        self.is_extinct = False
        self.fit_history: List[float] = []
    
    def get_perceived_requirements(self, position: MultiDimensionalPosition,
                                    noise_std: float = 0.0) -> np.ndarray:
        """Get requirements with perceptual noise."""
        if noise_std > 0:
            return position.requirements + np.random.normal(0, noise_std, self.n_dims)
        return position.requirements.copy()
    
    def bid_score(self, fit: float, capital_weight: float = 0.5) -> float:
        """Calculate bid score."""
        normalized_capital = self.capital / (self.capital + 1)
        return (normalized_capital ** (1 - capital_weight)) * (fit ** capital_weight)


class MultiDimensionalModel:
    """
    Model orchestrator for multi-dimensional simulations.
    """
    
    def __init__(self, n_positions: int = 25, n_factions: int = 60,
                 n_dimensions: int = 2, seed: int = 42,
                 config: Optional[MultiDimensionalConfig] = None):
        self.n_positions = n_positions
        self.n_factions = n_factions
        self.n_dims = n_dimensions
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.config = config or MultiDimensionalConfig(n_dimensions=n_dimensions)
        
        self.positions: Dict[int, MultiDimensionalPosition] = {}
        self.factions: Dict[int, MultiDimensionalFaction] = {}
        self.graph: nx.Graph = None
        
        self.tick = 0
        self.metrics: Dict[str, List] = {
            'mean_fit': [],
            'agenda_diversity': [],
            'n_active': [],
        }
        
        self._initialize()
    
    def _initialize(self) -> None:
        """Initialize the simulation."""
        self._build_graph()
        self._initialize_positions()
        self._initialize_factions()
    
    def _build_graph(self) -> None:
        """Build network graph."""
        self.graph = nx.barabasi_albert_graph(self.n_positions, 2, seed=self.seed)
        
        # Relabel nodes
        mapping = {old: new for new, old in enumerate(sorted(self.graph.nodes()))}
        self.graph = nx.relabel_nodes(self.graph, mapping)
    
    def _initialize_positions(self) -> None:
        """Initialize positions with multi-dimensional requirements."""
        for node_id in self.graph.nodes():
            # Sample requirements from correlated distribution
            if self.config.correlation_matrix is not None:
                requirements = self.rng.multivariate_normal(
                    mean=np.ones(self.n_dims) * 0.5,
                    cov=self.config.correlation_matrix
                )
            else:
                requirements = self.rng.uniform(0, 1, self.n_dims)
            
            requirements = np.clip(requirements, 0, 1)
            
            self.positions[node_id] = MultiDimensionalPosition(
                id=node_id,
                requirements=requirements,
            )
    
    def _initialize_factions(self) -> None:
        """Initialize factions with multi-dimensional agendas."""
        for i in range(self.n_factions):
            # Sample agendas - can be correlated or independent
            if self.config.correlation_matrix is not None:
                agenda = self.rng.multivariate_normal(
                    mean=np.ones(self.n_dims) * 0.5,
                    cov=self.config.correlation_matrix
                )
            else:
                agenda = self.rng.uniform(0, 1, self.n_dims)
            
            agenda = np.clip(agenda, 0, 1)
            
            self.factions[i] = MultiDimensionalFaction(
                id=i,
                agenda=agenda,
            )
            
            # Place on random position
            pos_id = self.rng.choice(list(self.positions.keys()))
            self.factions[i].position_id = pos_id
            self.positions[pos_id].add_occupant(i)
    
    def step(self) -> dict:
        """Execute one simulation tick."""
        self.tick += 1
        
        # Process each faction
        faction_ids = list(self.factions.keys())
        self.rng.shuffle(faction_ids)
        
        for fid in faction_ids:
            faction = self.factions[fid]
            if faction.is_extinct:
                continue
            
            # Apply overhead
            faction.capital = max(0, faction.capital - 0.01)
            
            # Calculate fit and yield
            if faction.position_id is not None:
                position = self.positions[faction.position_id]
                
                if not position.is_failed:
                    weights = (np.ones(self.n_dims) / self.n_dims 
                              if self.config.agenda_dim_weights is None 
                              else np.array(self.config.agenda_dim_weights))
                    
                    fit = position.get_fit(faction.agenda, weights)
                    faction.fit_history.append(fit)
                    
                    # Yield based on fit
                    faction.capital += 0.15 * fit
            
            # Check extinction
            if faction.capital <= 0:
                faction.is_extinct = True
        
        # Record metrics
        self._record_metrics()
        
        return {'tick': self.tick}
    
    def _record_metrics(self) -> None:
        """Record simulation metrics."""
        active = [f for f in self.factions.values() if not f.is_extinct]
        
        if not active:
            return
        
        # Mean fit
        fits = [np.mean(f.fit_history) if f.fit_history else 0 for f in active]
        self.metrics['mean_fit'].append(np.mean(fits))
        
        # Agenda diversity (trace of covariance matrix)
        agendas = np.array([f.agenda for f in active])
        if len(agendas) > 1:
            cov = np.cov(agendas.T)
            self.metrics['agenda_diversity'].append(np.trace(cov))
        else:
            self.metrics['agenda_diversity'].append(0)
        
        # Active count
        self.metrics['n_active'].append(len(active))
    
    def run(self, n_ticks: int = 1000) -> dict:
        """Run simulation to completion."""
        for _ in range(n_ticks):
            self.step()
        
        return self.get_summary()
    
    def get_summary(self) -> dict:
        """Get simulation summary."""
        active = [f for f in self.factions.values() if not f.is_extinct]
        
        return {
            'total_ticks': self.tick,
            'final_active': len(active),
            'final_mean_fit': self.metrics['mean_fit'][-1] if self.metrics['mean_fit'] else 0,
            'final_diversity': self.metrics['agenda_diversity'][-1] if self.metrics['agenda_diversity'] else 0,
        }
    
    def visualize_agenda_space(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get agenda positions for visualization.
        
        Returns:
            Tuple of (agenda_array, position_requirement_array)
        """
        active = [f for f in self.factions.values() if not f.is_extinct]
        
        agendas = np.array([f.agenda for f in active])
        requirements = np.array([p.requirements for p in self.positions.values()])
        
        return agendas, requirements


def create_correlated_agendas(n_factions: int, n_dims: int,
                              correlation: float = 0.5,
                              seed: int = 42) -> np.ndarray:
    """
    Generate correlated agenda vectors.
    
    Args:
        n_factions: Number of factions
        n_dims: Number of dimensions
        correlation: Correlation between dimensions
        seed: Random seed
    
    Returns:
        Array of agenda vectors
    """
    rng = np.random.default_rng(seed)
    
    # Create correlation matrix
    corr_matrix = np.full((n_dims, n_dims), correlation)
    np.fill_diagonal(corr_matrix, 1.0)
    
    # Generate correlated samples
    mean = np.ones(n_dims) * 0.5
    agendas = rng.multivariate_normal(mean, corr_matrix, n_factions)
    
    return np.clip(agendas, 0, 1)


def analyze_dimension_importance(results: List[dict], 
                                 n_dims: int) -> np.ndarray:
    """
    Analyze which dimensions most affect outcomes.
    
    Args:
        results: List of simulation results with agenda/fit data
        n_dims: Number of dimensions
    
    Returns:
        Array of importance scores per dimension
    """
    importance = np.zeros(n_dims)
    
    for result in results:
        if 'agendas' not in result or 'fits' not in result:
            continue
        
        agendas = np.array(result['agendas'])
        fits = np.array(result['fits'])
        
        # Correlation between each dimension and fit
        for d in range(n_dims):
            corr = np.corrcoef(agendas[:, d], fits)[0, 1]
            if not np.isnan(corr):
                importance[d] += abs(corr)
    
    return importance / len(results) if results else importance
