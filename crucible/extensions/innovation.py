"""
CRUCIBLE Technical Acceleration & Innovation Extension

Comprehensive innovation mechanics for CRUCIBLE simulations.
Models technological change, R&D competition, knowledge spillovers,
and productivity dynamics.

This extension captures:
- Endogenous innovation (R&D investment decisions)
- Technology diffusion and spillovers
- Creative destruction (obsolescence)
- Innovation races between factions
- Multiple technology types
- Network effects in knowledge production
- AI/automation as general purpose technology

Usage:
    from crucible.extensions.innovation import (
        InnovationConfig,
        InnovationSystem,
        TechnologyType,
    )
    
    config = InnovationConfig(
        enabled=True,
        innovation_rate=0.02,
        spillover_strength=0.3,
        ai_productivity_boost=0.15,
    )
    
    innovation_system = InnovationSystem(config)
    
    # In simulation loop
    for tick in range(n_ticks):
        innovation_system.step(tick, factions, positions)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, Set
from enum import Enum
import numpy as np
from pathlib import Path


class TechnologyType(Enum):
    """Types of technology/innovation."""
    PROCESS = "process"           # Production efficiency
    PRODUCT = "product"           # New capabilities
    ORGANIZATIONAL = "organizational"  # Management/coordination
    GENERAL_PURPOSE = "general_purpose"  # AI, electricity, steam
    DIGITAL = "digital"           # Information technology
    GREEN = "green"               # Environmental technology


class InnovationRegime(Enum):
    """Innovation system regimes."""
    INCREMENTAL = "incremental"     # Small improvements
    RADICAL = "radical"             # Breakthrough innovations
    DISRUPTIVE = "disruptive"       # Market-creating innovations
    AI_ACCELERATED = "ai_accelerated"  # AI-driven rapid change


@dataclass
class InnovationConfig:
    """
    Configuration for innovation mechanics.
    """
    enabled: bool = False
    innovation_rate: float = 0.01
    capital_productivity: float = 0.1
    spillover_strength: float = 0.2
    obsolescence_rate: float = 0.02
    productivity_gain: float = 0.05
    innovation_variance: float = 0.5
    leader_advantage: float = 0.1
    catch_up_potential: float = 0.15
    ai_productivity_boost: float = 0.15
    ai_adoption_rate: float = 0.01
    network_effect_strength: float = 0.3
    research_collaboration: float = 0.1
    patent_strength: float = 0.0
    innovation_regime: InnovationRegime = InnovationRegime.INCREMENTAL
    technology_types: List[TechnologyType] = field(default_factory=lambda: [
        TechnologyType.PROCESS,
        TechnologyType.PRODUCT,
    ])
    gpt_trigger: float = 0.5
    singularity_threshold: float = 0.8
    # Knowledge production function parameters
    knowledge_production_alpha: float = 0.5
    knowledge_production_beta: float = 0.3
    # Market integration
    apply_to_yield: bool = True
    affect_market_hhi: bool = True
    # Geopolitical integration
    tech_competition: bool = True
    # Policy integration
    rnd_subsidy_rate: float = 0.0
    patent_life: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'enabled': self.enabled,
            'innovation_rate': self.innovation_rate,
            'capital_productivity': self.capital_productivity,
            'spillover_strength': self.spillover_strength,
            'obsolescence_rate': self.obsolescence_rate,
            'productivity_gain': self.productivity_gain,
            'innovation_variance': self.innovation_variance,
            'leader_advantage': self.leader_advantage,
            'catch_up_potential': self.catch_up_potential,
            'ai_productivity_boost': self.ai_productivity_boost,
            'ai_adoption_rate': self.ai_adoption_rate,
            'network_effect_strength': self.network_effect_strength,
            'research_collaboration': self.research_collaboration,
            'patent_strength': self.patent_strength,
            'innovation_regime': self.innovation_regime.value,
            'technology_types': [t.value for t in self.technology_types],
            'gpt_trigger': self.gpt_trigger,
            'singularity_threshold': self.singularity_threshold,
            'knowledge_production_alpha': self.knowledge_production_alpha,
            'knowledge_production_beta': self.knowledge_production_beta,
            'apply_to_yield': self.apply_to_yield,
            'affect_market_hhi': self.affect_market_hhi,
            'tech_competition': self.tech_competition,
            'rnd_subsidy_rate': self.rnd_subsidy_rate,
            'patent_life': self.patent_life,
        }


@dataclass
class Technology:
    """
    Represents a specific technology.
    
    Attributes:
        tech_id: Unique identifier
        name: Technology name
        tech_type: Type of technology
        productivity_effect: Productivity multiplier
        adoption_cost: Cost to adopt this technology
        spillover_rate: How much knowledge spills over
        obsolescence_rate: Decay rate for this technology
        network_effect: Strength of network externalities
        is_gpt: Whether this is a general purpose technology
        discovered_tick: When this technology was discovered
        discoverer_id: Faction that discovered it
    """
    tech_id: str
    name: str
    tech_type: TechnologyType
    productivity_effect: float = 1.0
    adoption_cost: float = 0.5
    spillover_rate: float = 0.3
    obsolescence_rate: float = 0.02
    network_effect: float = 0.1
    is_gpt: bool = False
    discovered_tick: int = 0
    discoverer_id: Optional[int] = None
    
    def effective_productivity(self, n_adopters: int) -> float:
        """Calculate productivity with network effects."""
        network_bonus = 1 + self.network_effect * np.log(n_adopters + 1)
        return self.productivity_effect * network_bonus


@dataclass
class FactionInnovationState:
    """
    Innovation state for a single faction.
    
    Attributes:
        technology_stock: Accumulated technology level [0, 1]
        rnd_investment: Current R&D spending
        adopted_technologies: Set of adopted technology IDs
        innovation_history: List of innovations discovered
        knowledge_base: Internal knowledge stock
        absorptive_capacity: Ability to absorb spillovers
        ai_adoption_level: Level of AI/automation adoption
        last_innovation_tick: Last tick with innovation
        innovation_streak: Consecutive ticks with innovation
    """
    technology_stock: float = 0.0
    rnd_investment: float = 0.0
    adopted_technologies: Set[str] = field(default_factory=set)
    innovation_history: List[Dict[str, Any]] = field(default_factory=list)
    knowledge_base: float = 0.0
    absorptive_capacity: float = 0.5
    ai_adoption_level: float = 0.0
    last_innovation_tick: int = -1
    innovation_streak: int = 0
    
    def get_productivity_multiplier(self, technologies: Dict[str, Technology]) -> float:
        """Calculate total productivity multiplier from technologies."""
        if not self.adopted_technologies:
            return 1.0 + self.technology_stock * 0.1
        
        multiplier = 1.0
        for tech_id in self.adopted_technologies:
            if tech_id in technologies:
                tech = technologies[tech_id]
                # Count adopters for network effect
                n_adopters = sum(
                    1 for _, state in enumerate([])
                    if tech_id in state.adopted_technologies
                )
                multiplier *= tech.effective_productivity(n_adopters)
        
        # Add base technology stock effect
        multiplier *= (1.0 + self.technology_stock * 0.1)
        
        return multiplier


@dataclass
class InnovationState:
    """
    Global innovation system state.
    
    Attributes:
        available_technologies: Pool of discoverable technologies
        technology_frontier: Current best technology level
        avg_technology_stock: Average across factions
        innovation_rate_history: Historical innovation rates
        gpt_discovered: Whether general purpose tech exists
        singularity_approaching: Whether rapid acceleration is near
        total_rnd_spending: Aggregate R&D investment
        spillover_pool: Available knowledge for spillovers
        technology_network: Network of technology relationships
    """
    available_technologies: Dict[str, Technology] = field(default_factory=dict)
    technology_frontier: float = 0.0
    avg_technology_stock: float = 0.0
    innovation_rate_history: List[float] = field(default_factory=list)
    gpt_discovered: bool = False
    singularity_approaching: bool = False
    total_rnd_spending: float = 0.0
    spillover_pool: float = 0.0
    technology_network: Dict[str, Set[str]] = field(default_factory=dict)
    gpt_tick: int = -1
    breakthrough_count: int = 0


class InnovationMechanism(ABC):
    """
    Abstract base class for innovation mechanisms.
    """
    
    def __init__(self, config: InnovationConfig):
        self.config = config
        self.name = self.__class__.__name__
    
    @abstractmethod
    def calculate_innovation_probability(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """Calculate probability of innovation this tick."""
        pass
    
    @abstractmethod
    def calculate_spillover(
        self,
        faction_state: FactionInnovationState,
        other_states: List[FactionInnovationState],
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """Calculate knowledge spillover received."""
        pass
    
    @abstractmethod
    def generate_technology(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        rng: np.random.Generator,
        **kwargs
    ) -> Optional[Technology]:
        """Generate a new technology."""
        pass


class IncrementalInnovation(InnovationMechanism):
    """
    Incremental innovation regime.
    
    Many small improvements, cumulative progress.
    """
    
    def calculate_innovation_probability(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """Innovation probability based on R&D and existing stock."""
        base_prob = self.config.innovation_rate
        
        # R&D increases probability
        rnd_effect = faction_state.rnd_investment * self.config.capital_productivity
        
        # Diminishing returns to technology stock
        stock_effect = (1 - faction_state.technology_stock) * 0.1
        
        # Leader advantage
        if faction_state.technology_stock >= global_state.avg_technology_stock:
            leader_bonus = self.config.leader_advantage
        else:
            leader_bonus = 0
        
        prob = base_prob + rnd_effect + stock_effect + leader_bonus
        
        return np.clip(prob, 0, 1)
    
    def calculate_spillover(
        self,
        faction_state: FactionInnovationState,
        other_states: List[FactionInnovationState],
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """Spillovers proportional to technology gap."""
        if not other_states:
            return 0.0
        
        # Average technology of others
        avg_other_tech = np.mean([s.technology_stock for s in other_states])
        
        # Catch-up potential (learn more from leaders)
        if avg_other_tech > faction_state.technology_stock:
            gap = avg_other_tech - faction_state.technology_stock
            spillover = gap * self.config.spillover_strength
            spillover *= faction_state.absorptive_capacity
        else:
            spillover = 0.0
        
        return spillover
    
    def generate_technology(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        rng: np.random.Generator,
        **kwargs
    ) -> Optional[Technology]:
        """Generate incremental technology improvement."""
        # Small productivity improvement
        improvement = rng.uniform(0.01, 0.05)
        
        tech_type = rng.choice([t.value for t in self.config.technology_types])
        
        tech = Technology(
            tech_id=f"tech_{global_state.breakthrough_count}_{faction_state.last_innovation_tick}",
            name=f"Process Improvement {global_state.breakthrough_count}",
            tech_type=TechnologyType(tech_type),
            productivity_effect=1.0 + improvement,
            spillover_rate=self.config.spillover_strength,
            obsolescence_rate=self.config.obsolescence_rate,
        )
        
        return tech


class RadicalInnovation(InnovationMechanism):
    """
    Radical innovation regime.
    
    Occasional breakthroughs with large effects.
    """
    
    def __init__(self, config: InnovationConfig):
        super().__init__(config)
        self.breakthrough_threshold = 0.95  # High bar for breakthroughs
    
    def calculate_innovation_probability(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """Low base rate, but R&D can trigger breakthroughs."""
        base_prob = self.config.innovation_rate * 0.5  # Lower base rate
        
        # R&D has higher impact in radical regime
        rnd_effect = faction_state.rnd_investment * self.config.capital_productivity * 2
        
        # Innovation streak increases breakthrough chance
        streak_bonus = min(faction_state.innovation_streak * 0.01, 0.2)
        
        # Approaching singularity increases rate
        if global_state.singularity_approaching:
            singularity_bonus = 0.1
        else:
            singularity_bonus = 0
        
        prob = base_prob + rnd_effect + streak_bonus + singularity_bonus
        
        return np.clip(prob, 0, 1)
    
    def calculate_spillover(
        self,
        faction_state: FactionInnovationState,
        other_states: List[FactionInnovationState],
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """Spillovers from breakthrough events."""
        if not global_state.available_technologies:
            return 0.0
        
        # Spillover from recent breakthroughs
        recent_techs = [
            t for t in global_state.available_technologies.values()
            if t.is_gpt or t.productivity_effect > 1.2
        ]
        
        if not recent_techs:
            return 0.0
        
        # Average spillover from breakthroughs
        total_spillover = sum(
            t.spillover_rate * t.productivity_effect
            for t in recent_techs
        ) / len(recent_techs)
        
        spillover = total_spillover * self.config.spillover_strength
        spillover *= faction_state.absorptive_capacity
        
        return spillover
    
    def generate_technology(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        rng: np.random.Generator,
        **kwargs
    ) -> Optional[Technology]:
        """Generate breakthrough technology."""
        # Determine if this is a breakthrough
        is_breakthrough = rng.random() < self.breakthrough_threshold
        
        if is_breakthrough:
            # Large productivity improvement
            improvement = rng.uniform(0.15, 0.50)
            
            # Chance of GPT
            is_gpt = rng.random() < 0.1 and not global_state.gpt_discovered
            
            tech_type = TechnologyType.GENERAL_PURPOSE if is_gpt else rng.choice(
                [t for t in self.config.technology_types]
            )
            
            tech = Technology(
                tech_id=f"breakthrough_{global_state.breakthrough_count}",
                name=f"Breakthrough {global_state.breakthrough_count}",
                tech_type=tech_type,
                productivity_effect=1.0 + improvement,
                spillover_rate=0.5,  # High spillovers for breakthroughs
                obsolescence_rate=0.01,  # Slow obsolescence
                is_gpt=is_gpt,
                discovered_tick=faction_state.last_innovation_tick,
                discoverer_id=faction_state.last_innovation_tick,
            )
            
            if is_gpt:
                global_state.gpt_discovered = True
                global_state.gpt_tick = faction_state.last_innovation_tick
            
            return tech
        else:
            # Regular incremental innovation
            return IncrementalInnovation(self.config).generate_technology(
                faction_state, global_state, rng
            )


class AIAcceleratedInnovation(InnovationMechanism):
    """
    AI-accelerated innovation regime.
    
    AI systems accelerate the pace of innovation itself.
    """
    
    def calculate_innovation_probability(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """AI adoption dramatically increases innovation rate."""
        base_prob = self.config.innovation_rate
        
        # AI adoption multiplier
        ai_multiplier = 1 + faction_state.ai_adoption_level * self.config.ai_productivity_boost * 10
        
        # Network effects from AI
        avg_ai = np.mean([s.ai_adoption_level for s in [faction_state]])
        network_bonus = 1 + avg_ai * self.config.network_effect_strength
        
        # Recursive self-improvement near singularity
        if global_state.singularity_approaching:
            recursion_bonus = 2.0
        else:
            recursion_bonus = 1.0
        
        # R&D still matters
        rnd_effect = faction_state.rnd_investment * self.config.capital_productivity
        
        prob = base_prob * ai_multiplier * network_bonus * recursion_bonus + rnd_effect
        
        return np.clip(prob, 0, min(prob, 0.5))  # Cap at 50% per tick
    
    def calculate_spillover(
        self,
        faction_state: FactionInnovationState,
        other_states: List[FactionInnovationState],
        global_state: InnovationState,
        **kwargs
    ) -> float:
        """AI enables faster knowledge diffusion."""
        base_spillover = IncrementalInnovation(self.config).calculate_spillover(
            faction_state, other_states, global_state
        )
        
        # AI amplifies spillovers
        ai_amplifier = 1 + faction_state.ai_adoption_level * 2
        
        return base_spillover * ai_amplifier
    
    def generate_technology(
        self,
        faction_state: FactionInnovationState,
        global_state: InnovationState,
        rng: np.random.Generator,
        **kwargs
    ) -> Optional[Technology]:
        """AI-generated technologies."""
        # AI enables more digital and GPT technologies
        if rng.random() < faction_state.ai_adoption_level:
            tech_type = TechnologyType.DIGITAL
        else:
            tech_type = rng.choice([t.value for t in self.config.technology_types])
        
        # AI increases improvement magnitude
        base_improvement = rng.uniform(0.02, 0.10)
        ai_bonus = faction_state.ai_adoption_level * 0.1
        improvement = base_improvement + ai_bonus
        
        tech = Technology(
            tech_id=f"ai_tech_{faction_state.last_innovation_tick}",
            name=f"AI-Generated Tech {faction_state.last_innovation_tick}",
            tech_type=TechnologyType(tech_type),
            productivity_effect=1.0 + improvement,
            spillover_rate=0.4,  # AI tech spreads fast
            obsolescence_rate=0.05,  # But also becomes obsolete faster
            network_effect=0.2,  # Strong network effects
        )
        
        return tech


class InnovationRegistry:
    """
    Registry for innovation mechanisms.
    """
    
    _registry: Dict[InnovationRegime, type] = {
        InnovationRegime.INCREMENTAL: IncrementalInnovation,
        InnovationRegime.RADICAL: RadicalInnovation,
        InnovationRegime.AI_ACCELERATED: AIAcceleratedInnovation,
    }
    
    @classmethod
    def get(cls, regime: InnovationRegime) -> type:
        """Get innovation mechanism class."""
        if regime not in cls._registry:
            raise ValueError(f"Unknown innovation regime: {regime}")
        return cls._registry[regime]
    
    @classmethod
    def create(cls, regime: InnovationRegime, config: InnovationConfig) -> InnovationMechanism:
        """Create innovation mechanism instance."""
        mechanism_class = cls.get(regime)
        return mechanism_class(config)


class InnovationSystem:
    """
    Main innovation system orchestrator.
    
    Manages innovation dynamics across all factions.
    """
    
    def __init__(self, config: InnovationConfig):
        self.config = config
        self.state = InnovationState()
        self.mechanism = InnovationRegistry.create(config.innovation_regime, config)
        self.faction_states: Dict[int, FactionInnovationState] = {}
        self.tick = 0
        self._initialize_technology_pool()
    
    def _initialize_technology_pool(self) -> None:
        """Initialize pool of potential technologies."""
        base_technologies = [
            Technology("automation", "Automation", TechnologyType.PROCESS, 1.05),
            Technology("digitization", "Digitization", TechnologyType.DIGITAL, 1.08),
            Technology("ai_basic", "Basic AI", TechnologyType.DIGITAL, 1.12),
            Technology("renewable", "Renewable Energy", TechnologyType.GREEN, 1.10),
            Technology("biotech", "Biotechnology", TechnologyType.PRODUCT, 1.15),
        ]
        
        for tech in base_technologies:
            self.state.available_technologies[tech.tech_id] = tech
            self.state.technology_network[tech.tech_id] = set()
    
    def initialize_faction(self, faction_id: int) -> FactionInnovationState:
        """Initialize innovation state for a faction."""
        state = FactionInnovationState()
        self.faction_states[faction_id] = state
        return state
    
    def step(
        self,
        tick: int,
        factions: List[Any],
        positions: Dict[int, Any],
        rng: Optional[np.random.Generator] = None
    ) -> Dict[str, Any]:
        """
        Execute one innovation tick.
        
        Args:
            tick: Current simulation tick
            factions: List of factions
            positions: Dictionary of positions
            rng: Random number generator
            
        Returns:
            Innovation state summary
        """
        self.tick = tick
        
        if rng is None:
            rng = np.random.default_rng(tick)
        
        # Initialize any new factions
        for faction in factions:
            if faction.id not in self.faction_states:
                self.initialize_faction(faction.id)
        
        # Update global state
        self._update_global_state(factions)
        
        # Process each faction
        innovations_this_tick = []
        for faction in factions:
            if faction.id not in self.faction_states:
                continue
            
            faction_state = self.faction_states[faction.id]
            other_states = [
                s for fid, s in self.faction_states.items()
                if fid != faction.id
            ]
            
            # Determine R&D investment (fraction of capital)
            rnd_fraction = self.config.capital_productivity * 0.1
            faction_state.rnd_investment = getattr(faction, 'capital', 1.0) * rnd_fraction
            self.state.total_rnd_spending += faction_state.rnd_investment
            
            # Calculate innovation probability
            innovation_prob = self.mechanism.calculate_innovation_probability(
                faction_state, self.state
            )
            
            # Attempt innovation
            if rng.random() < innovation_prob:
                innovation_result = self._process_innovation(
                    faction, faction_state, rng
                )
                if innovation_result:
                    innovations_this_tick.append(innovation_result)
            
            # Apply spillovers
            spillover = self.mechanism.calculate_spillover(
                faction_state, other_states, self.state
            )
            faction_state.technology_stock = np.clip(
                faction_state.technology_stock + spillover, 0, 1
            )
            
            # AI adoption dynamics
            self._update_ai_adoption(faction, faction_state, rng)
            
            # Technology obsolescence
            self._apply_obsolescence(faction_state)
            
            # Update knowledge base
            faction_state.knowledge_base += faction_state.rnd_investment * 0.01
        
        # Update spillover pool
        self.state.spillover_pool = sum(
            s.technology_stock * self.config.spillover_strength
            for s in self.faction_states.values()
        )
        
        # Check for singularity approach
        if self.state.technology_frontier >= self.config.singularity_threshold:
            self.state.singularity_approaching = True
        
        # Record history
        if innovations_this_tick:
            innovation_rate = len(innovations_this_tick) / len(factions)
        else:
            innovation_rate = 0.0
        self.state.innovation_rate_history.append(innovation_rate)
        
        return self.get_summary()
    
    def _update_global_state(self, factions: List[Any]) -> None:
        """Update global innovation state."""
        if not self.faction_states:
            return
        
        # Average technology stock
        self.state.avg_technology_stock = np.mean([
            s.technology_stock for s in self.faction_states.values()
        ])
        
        # Technology frontier
        self.state.technology_frontier = max(
            s.technology_stock for s in self.faction_states.values()
        ) if self.faction_states else 0
    
    def _process_innovation(
        self,
        faction: Any,
        faction_state: FactionInnovationState,
        rng: np.random.Generator
    ) -> Optional[Dict[str, Any]]:
        """Process successful innovation event."""
        # Generate new technology
        new_tech = self.mechanism.generate_technology(
            faction_state, self.state, rng
        )
        
        if new_tech is None:
            return None
        
        # Add to global pool
        self.state.available_technologies[new_tech.tech_id] = new_tech
        self.state.breakthrough_count += 1
        
        # Faction adopts the technology
        faction_state.adopted_technologies.add(new_tech.tech_id)
        faction_state.technology_stock = np.clip(
            faction_state.technology_stock + 0.05, 0, 1
        )
        
        # Update streak
        if faction_state.last_innovation_tick == self.tick - 1:
            faction_state.innovation_streak += 1
        else:
            faction_state.innovation_streak = 1
        faction_state.last_innovation_tick = self.tick
        
        # Record innovation
        innovation_record = {
            'tick': self.tick,
            'faction_id': faction.id,
            'technology': new_tech.tech_id,
            'tech_type': new_tech.tech_type.value,
            'productivity_effect': new_tech.productivity_effect,
            'is_gpt': new_tech.is_gpt,
        }
        faction_state.innovation_history.append(innovation_record)
        
        # Add to spillover pool
        self.state.spillover_pool += new_tech.spillover_rate
        
        return innovation_record
    
    def _update_ai_adoption(
        self,
        faction: Any,
        faction_state: FactionInnovationState,
        rng: np.random.Generator
    ) -> None:
        """Update AI adoption level."""
        if TechnologyType.DIGITAL not in self.config.technology_types:
            return
        
        # Base adoption rate
        adoption_prob = self.config.ai_adoption_rate
        
        # Higher tech stock increases adoption
        adoption_prob *= (1 + faction_state.technology_stock * 2)
        
        # Network effects
        avg_ai = np.mean([s.ai_adoption_level for s in self.faction_states.values()])
        adoption_prob *= (1 + avg_ai * self.config.network_effect_strength)
        
        if rng.random() < adoption_prob:
            faction_state.ai_adoption_level = np.clip(
                faction_state.ai_adoption_level + 0.01, 0, 1
            )
    
    def _apply_obsolescence(self, faction_state: FactionInnovationState) -> None:
        """Apply technology obsolescence."""
        # Decay technology stock
        faction_state.technology_stock *= (1 - self.config.obsolescence_rate)
        
        # Some technologies may become obsolete
        obsolete_techs = set()
        for tech_id in faction_state.adopted_technologies:
            if tech_id in self.state.available_technologies:
                tech = self.state.available_technologies[tech_id]
                if np.random.random() < tech.obsolescence_rate:
                    obsolete_techs.add(tech_id)
        
        faction_state.adopted_technologies -= obsolete_techs
    
    def get_productivity_multiplier(self, faction_id: int) -> float:
        """Get productivity multiplier for a faction."""
        if faction_id not in self.faction_states:
            return 1.0
        
        faction_state = self.faction_states[faction_id]
        return faction_state.get_productivity_multiplier(self.state.available_technologies)
    
    def apply_productivity_to_yield(self, faction_id: int, base_yield: float) -> float:
        """
        Apply innovation productivity multiplier to yield.
        
        This is the key integration point with the core model.
        
        Args:
            faction_id: Faction identifier
            base_yield: Base yield from mechanics.py
            
        Returns:
            Adjusted yield with productivity multiplier
        """
        if not self.config.enabled or not self.config.apply_to_yield:
            return base_yield
        
        multiplier = self.get_productivity_multiplier(faction_id)
        return base_yield * multiplier
    
    def calculate_rnd_subsidy(self, faction_id: int) -> float:
        """
        Calculate R&D subsidy for a faction.
        
        Integration point with policy_shocks extension.
        
        Args:
            faction_id: Faction identifier
            
        Returns:
            Subsidy amount
        """
        if not self.config.enabled or self.config.rnd_subsidy_rate <= 0:
            return 0.0
        
        if faction_id not in self.faction_states:
            return 0.0
        
        rnd_spending = self.faction_states[faction_id].rnd_investment
        return rnd_spending * self.config.rnd_subsidy_rate
    
    def get_market_hhi_adjustment(self, base_hhi: float) -> float:
        """
        Calculate HHI adjustment from technology concentration.
        
        Integration point with market_mechanisms extension.
        
        Args:
            base_hhi: Base HHI from market system
            
        Returns:
            Adjusted HHI considering tech concentration
        """
        if not self.config.enabled or not self.config.affect_market_hhi:
            return base_hhi
        
        # Calculate technology concentration
        if not self.faction_states:
            return base_hhi
        
        tech_shares = [
            s.technology_stock for s in self.faction_states.values()
            if s.technology_stock > 0
        ]
        
        if not tech_shares:
            return base_hhi
        
        # Normalize to shares
        total_tech = sum(tech_shares)
        if total_tech == 0:
            return base_hhi
        
        shares = [t / total_tech for t in tech_shares]
        tech_hhi = sum(s**2 for s in shares)
        
        # Blend market and tech concentration
        return 0.7 * base_hhi + 0.3 * tech_hhi
    
    def get_summary(self) -> Dict[str, Any]:
        """Get innovation state summary."""
        n_innovations = len(self.state.innovation_rate_history)
        avg_innovation_rate = (
            np.mean(self.state.innovation_rate_history[-100:])
            if self.state.innovation_rate_history else 0
        )
        
        return {
            'tick': self.tick,
            'technology_frontier': self.state.technology_frontier,
            'avg_technology_stock': self.state.avg_technology_stock,
            'n_technologies': len(self.state.available_technologies),
            'gpt_discovered': self.state.gpt_discovered,
            'gpt_tick': self.state.gpt_tick,
            'singularity_approaching': self.state.singularity_approaching,
            'total_rnd_spending': self.state.total_rnd_spending,
            'spillover_pool': self.state.spillover_pool,
            'avg_innovation_rate': avg_innovation_rate,
            'breakthrough_count': self.state.breakthrough_count,
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_innovation_system(
    regime: str = "incremental",
    enabled: bool = True,
    **kwargs
) -> InnovationSystem:
    """
    Create an innovation system with specified configuration.
    
    Args:
        regime: Innovation regime ('incremental', 'radical', 'ai_accelerated')
        enabled: Whether innovation is active
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured InnovationSystem
    """
    config = InnovationConfig(
        enabled=enabled,
        innovation_regime=InnovationRegime(regime),
        **kwargs
    )
    return InnovationSystem(config)


def get_available_regimes() -> List[str]:
    """List available innovation regimes."""
    return [r.value for r in InnovationRegime]
