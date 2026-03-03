"""
CRUCIBLE Core Simulation Module - Improved
Position, Faction classes with thread-safety and event emission.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING, Callable, Any
from dataclasses import dataclass, field
import threading

from .events import EventType, Event, CapitalChangedEvent, AgendaChangedEvent, FactionExtinctEvent

if TYPE_CHECKING:
    from ..config.config import Config
    from .events import EventBus


@dataclass
class PositionState:
    """Immutable snapshot of position state."""
    id: int
    requirement: float
    is_failed: bool
    occupant_count: int
    resource_stock: float
    sector: str


class Position:
    """
    A position (node) on the network that factions compete to occupy.
    
    Thread-safe implementation with event emission for state changes.
    """
    
    def __init__(self, 
                 id: int,
                 requirement: float,
                 requirement_target: float,
                 capacity: float = 1.0,
                 resistance: float = 0.1,
                 failure_threshold: float = 2.0,
                 recovery_time: int = 10,
                 resource_stock: float = 100.0,
                 resource_type: float = 0.5,
                 sector: str = "general",
                 influence_weight: float = 1.0,
                 sector_volatility: float = 0.1,
                 sector_capital_importance: float = 0.5):
        self.id = id
        self.requirement = requirement
        self.requirement_target = requirement_target
        self.capacity = capacity
        self.resistance = resistance
        self.failure_threshold = failure_threshold
        self.recovery_time = recovery_time
        self.current_congestion = 0.0
        self.is_failed = False
        self.ticks_until_recovery = 0
        self._occupants: list = []  # Private list
        self.resource_stock = resource_stock
        self.resource_type = resource_type
        self.sector = sector
        self.influence_weight = influence_weight
        self.sector_volatility = sector_volatility
        self.sector_capital_importance = sector_capital_importance
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Event callback (set by Model)
        self._event_callback: Optional[Callable] = None
    
    def set_event_callback(self, callback: Callable) -> None:
        """Set callback for emitting events."""
        self._event_callback = callback
    
    @property
    def occupants(self) -> list:
        """Thread-safe access to occupants list."""
        with self._lock:
            return self._occupants.copy()
    
    @property
    def occupant_count(self) -> int:
        """Get number of occupants."""
        with self._lock:
            return len(self._occupants)
    
    def step(self, cfg: 'Config', rng: np.random.Generator, tick: int = 0) -> None:
        """
        Update position state for one tick.
        """
        with self._lock:
            if self.is_failed:
                self._handle_recovery()
            else:
                self._apply_drift(cfg, rng)
                self._update_congestion(cfg)

            # Resource regeneration (if enabled)
            if cfg.RESOURCE_MODEL_ENABLED:
                self._regenerate_resource(cfg)
    
    def _apply_drift(self, cfg: 'Config', rng: np.random.Generator) -> None:
        """Apply Gaussian random walk with optional mean-reversion."""
        if cfg.REQ_DRIFT_VAR > 0:
            drift = rng.normal(0, np.sqrt(cfg.REQ_DRIFT_VAR))
            if cfg.REQ_DRIFT_MEAN_REVERSION > 0:
                drift += cfg.REQ_DRIFT_MEAN_REVERSION * (self.requirement_target - self.requirement)
            self.requirement = np.clip(self.requirement + drift, 0.0, cfg.P_MAX)
    
    def _update_congestion(self, cfg: 'Config') -> None:
        """Update congestion based on number of occupants."""
        n_occupants = len(self._occupants)
        self.current_congestion = n_occupants / self.capacity if self.capacity > 0 else n_occupants

        if cfg.RESOURCE_MODEL_ENABLED:
            if cfg.CONGESTION_TYPE == "binary":
                if self.current_congestion >= self.failure_threshold:
                    self.is_failed = True
                    self.ticks_until_recovery = self.recovery_time
            elif cfg.CONGESTION_TYPE == "graded":
                pass  # Yield calculation handles this
            elif cfg.CONGESTION_TYPE == "competitive":
                pass  # Handled in contest resolution
        else:
            if self.current_congestion >= self.failure_threshold:
                self.is_failed = True
                self.ticks_until_recovery = self.recovery_time
    
    def _handle_recovery(self) -> None:
        """Handle recovery from failure state."""
        self.ticks_until_recovery -= 1
        if self.ticks_until_recovery <= 0:
            old_failed = self.is_failed
            self.is_failed = False
            self.current_congestion = 0.0
            if old_failed and self._event_callback:
                self._emit_recovery_event()
    
    def _emit_recovery_event(self):
        """Emit position recovered event."""
        # EventType, Event already imported at module level
        self._event_callback(Event(
            event_type=EventType.POSITION_RECOVERED,
            tick=0,
            source=f"position_{self.id}",
            data={'position_id': self.id}
        ))
    
    def _regenerate_resource(self, cfg: 'Config') -> None:
        """Regenerate resource stock based on mode."""
        if cfg.RESOURCE_AVAILABILITY_MODE == "infinite":
            self.resource_stock = cfg.RESOURCE_INITIAL_STOCK
        elif cfg.RESOURCE_AVAILABILITY_MODE == "regenerating":
            self.resource_stock = min(
                cfg.RESOURCE_INITIAL_STOCK,
                self.resource_stock + cfg.RESOURCE_REGENERATION_RATE * cfg.RESOURCE_INITIAL_STOCK
            )
    
    def get_congestion_multiplier(self, cfg: 'Config') -> float:
        """Get yield multiplier based on congestion level."""
        with self._lock:
            if not cfg.RESOURCE_MODEL_ENABLED:
                return 0.0 if self.is_failed else 1.0

            n_occupants = len(self._occupants)

            if cfg.CONGESTION_TYPE == "binary":
                return 0.0 if self.is_failed else 1.0
            elif cfg.CONGESTION_TYPE == "graded":
                if n_occupants <= cfg.CONGESTION_SOFT_CAPACITY:
                    return 1.0
                else:
                    excess = n_occupants - cfg.CONGESTION_SOFT_CAPACITY
                    multiplier = 1.0 - (excess * cfg.CONGESTION_DIMINISHING_RETURN)
                    return max(0.0, multiplier)
            elif cfg.CONGESTION_TYPE == "competitive":
                if n_occupants == 0:
                    return 0.0
                base_share = 1.0 / n_occupants
                competition_loss = (n_occupants - 1) * cfg.CONGESTION_COMPETITION_INTENSITY * 0.1
                return max(0.0, base_share - competition_loss)
            return 1.0
    
    def get_resource_availability_factor(self, cfg: 'Config') -> float:
        """Get resource availability factor based on stock level."""
        with self._lock:
            if cfg.RESOURCE_AVAILABILITY_MODE == "infinite":
                return 1.0
            if self.resource_stock <= 0:
                return 0.0
            stock_ratio = self.resource_stock / cfg.RESOURCE_INITIAL_STOCK
            if stock_ratio > cfg.RESOURCE_DEPLETION_THRESHOLD:
                return 1.0
            return stock_ratio / cfg.RESOURCE_DEPLETION_THRESHOLD
    
    def get_specialization_match(self, faction_agenda: float) -> float:
        """Calculate how well a faction's agenda matches this position's resource type."""
        distance = abs(faction_agenda - self.resource_type)
        return 1.0 - distance
    
    def extract_resource(self, amount: float, cfg: 'Config', tick: int = 0) -> float:
        """Extract resource from this position."""
        with self._lock:
            if cfg.RESOURCE_AVAILABILITY_MODE == "infinite":
                return amount
            actual = min(amount, max(0, self.resource_stock))
            old_stock = self.resource_stock
            self.resource_stock -= actual
            
            if self._event_callback and actual > 0:
                # EventType, Event already imported at module level
                self._event_callback(Event(
                    event_type=EventType.RESOURCE_EXTRACTED,
                    tick=tick,
                    source=f"position_{self.id}",
                    data={
                        'position_id': self.id,
                        'amount': actual,
                        'old_stock': old_stock,
                        'new_stock': self.resource_stock
                    }
                ))
            return actual
    
    def add_occupant(self, faction_id: int, tick: int = 0) -> None:
        """Add a faction to this position."""
        with self._lock:
            if faction_id not in self._occupants:
                self._occupants.append(faction_id)
                if self._event_callback:
                    # EventType, Event already imported at module level
                    self._event_callback(Event(
                        event_type=EventType.POSITION_OCCUPIED,
                        tick=tick,
                        source=f"position_{self.id}",
                        data={
                            'position_id': self.id,
                            'faction_id': faction_id,
                            'occupant_count': len(self._occupants)
                        }
                    ))
    
    def remove_occupant(self, faction_id: int, tick: int = 0) -> None:
        """Remove a faction from this position."""
        with self._lock:
            if faction_id in self._occupants:
                self._occupants.remove(faction_id)
                if self._event_callback:
                    # EventType, Event already imported at module level
                    self._event_callback(Event(
                        event_type=EventType.POSITION_VACATED,
                        tick=tick,
                        source=f"position_{self.id}",
                        data={
                            'position_id': self.id,
                            'faction_id': faction_id,
                            'occupant_count': len(self._occupants)
                        }
                    ))
    
    def get_perceived_requirement(self, cfg: 'Config', rng: np.random.Generator) -> float:
        """Get requirement with perceptual noise applied."""
        with self._lock:
            if cfg.NOISE > 0:
                return np.clip(self.requirement + rng.normal(0, cfg.NOISE), 0.0, cfg.P_MAX)
            return self.requirement
    
    def get_state_snapshot(self) -> PositionState:
        """Get immutable snapshot of current state."""
        with self._lock:
            return PositionState(
                id=self.id,
                requirement=self.requirement,
                is_failed=self.is_failed,
                occupant_count=len(self._occupants),
                resource_stock=self.resource_stock,
                sector=self.sector
            )
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        with self._lock:
            return {
                'id': self.id,
                'requirement': self.requirement,
                'capacity': self.capacity,
                'resistance': self.resistance,
                'is_failed': self.is_failed,
                'current_congestion': self.current_congestion,
                'n_occupants': len(self._occupants),
            }


@dataclass
class FactionState:
    """Immutable snapshot of faction state."""
    id: int
    agenda: float
    capital: float
    position_id: Optional[int]
    is_extinct: bool
    social_capital: float
    theory: str


class Faction:
    """
    A faction (agent) that competes for positions.
    
    Thread-safe implementation with event emission for state changes.
    """
    
    def __init__(self,
                 id: int,
                 agenda: float,
                 capital: float = 1.0,
                 entry_tick: int = 0,
                 theory: str = "classical",
                 theory_params: Optional[dict] = None,
                 current_sensitivities: Optional[dict] = None,
                 sector: Optional[str] = None):
        self.id = id
        self._agenda = agenda
        self._capital = capital
        self.position_id: Optional[int] = None
        self.is_extinct = False
        self.total_wins = 0
        self.total_losses = 0
        self.fit_history: list = []
        self.social_capital = 0.5
        self.outcome_memory: list = []
        self.entry_tick = entry_tick
        self.is_exited = False
        self.theory = theory
        self.theory_params = theory_params if theory_params else {}
        self.current_sensitivities = current_sensitivities if current_sensitivities else {}
        self.sector = sector
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Event callback
        self._event_callback: Optional[Callable] = None
    
    def set_event_callback(self, callback: Callable) -> None:
        """Set callback for emitting events."""
        self._event_callback = callback
    
    @property
    def agenda(self) -> float:
        """Get current agenda."""
        with self._lock:
            return self._agenda
    
    @agenda.setter
    def agenda(self, value: float) -> None:
        """Set agenda with validation."""
        with self._lock:
            old_value = self._agenda
            self._agenda = np.clip(value, 0.0, 1.0)
            if self._event_callback and abs(old_value - self._agenda) > 1e-10:
                # Already imported
                self._event_callback(AgendaChangedEvent(
                    event_type=EventType.AGENDA_CHANGED,
                    tick=0,
                    source=f"faction_{self.id}",
                    faction_id=self.id,
                    old_value=old_value,
                    new_value=self._agenda,
                    change_type="external"
                ))
    
    @property
    def capital(self) -> float:
        """Get current capital."""
        with self._lock:
            return self._capital
    
    @capital.setter
    def capital(self, value: float) -> None:
        """Set capital with validation and event emission."""
        with self._lock:
            old_value = self._capital
            self._capital = max(0.0, value)
            if self._event_callback and abs(old_value - self._capital) > 1e-10:
                # Already imported
                self._event_callback(CapitalChangedEvent(
                    event_type=EventType.CAPITAL_CHANGED,
                    tick=0,
                    source=f"faction_{self.id}",
                    faction_id=self.id,
                    old_value=old_value,
                    new_value=self._capital,
                    change_type="external"
                ))
    
    def modify_capital(self, delta: float, change_type: str = "other", tick: int = 0) -> float:
        """
        Modify capital by delta amount with event emission.
        
        Returns the actual change amount.
        """
        with self._lock:
            old_value = self._capital
            new_value = max(0.0, old_value + delta)
            actual_change = new_value - old_value
            self._capital = new_value
            
            if self._event_callback and abs(actual_change) > 1e-10:
                # Already imported
                self._event_callback(CapitalChangedEvent(
                    event_type=EventType.CAPITAL_CHANGED,
                    tick=tick,
                    source=f"faction_{self.id}",
                    faction_id=self.id,
                    old_value=old_value,
                    new_value=self._capital,
                    change_type=change_type
                ))
            return actual_change
    
    def step(self, cfg: 'Config', model, rng: np.random.Generator, tick: int = 0) -> None:
        """Execute one tick of faction behavior."""
        with self._lock:
            if self.is_extinct or self.is_exited:
                return

            # Apply overhead
            self.modify_capital(-cfg.OVERHEAD, "overhead", tick)

            # Apply base draw
            self.modify_capital(-cfg.DRAW, "draw", tick)

            # Decay social capital
            self.social_capital *= cfg.SOCIAL_CAPITAL_DECAY
            self.social_capital = np.clip(self.social_capital, 0, 1)

            # Decay outcome memory
            self._decay_memory(cfg)

            # If occupying a position, calculate yield
            if self.position_id is not None:
                position = model.positions[self.position_id]

                if cfg.RESOURCE_MODEL_ENABLED:
                    yield_amount = self._calculate_resource_yield(position, cfg)
                else:
                    if not position.is_failed:
                        true_fit = 1.0 - abs(self._agenda - position.requirement)
                        true_fit = max(0, true_fit)
                        self.fit_history.append(true_fit)
                        yield_amount = cfg.YIELD * true_fit
                    else:
                        yield_amount = 0.0

                self.modify_capital(yield_amount, "yield", tick)

            # Check for extinction
            if self._capital <= 0:
                self.is_extinct = True
                self.position_id = None
                if cfg.EXIT_BARRIER > 0:
                    self.is_exited = True
                    if self._event_callback:
                        from .events import FactionExtinctEvent
                        self._event_callback(FactionExtinctEvent(
                            event_type=EventType.FACTION_EXTINCT,
                            tick=tick,
                            source=f"faction_{self.id}",
                            faction_id=self.id,
                            final_capital=self._capital,
                            final_position=None
                        ))
    
    def _calculate_resource_yield(self, position: 'Position', cfg: 'Config') -> float:
        """Calculate yield using resource-based model."""
        spec_match = position.get_specialization_match(self._agenda)
        if cfg.RESOURCE_SPECIALIZATION_STRENGTH > 0:
            spec_factor = cfg.RESOURCE_SPECIALIZATION_STRENGTH * spec_match + \
                         (1 - cfg.RESOURCE_SPECIALIZATION_STRENGTH)
        else:
            spec_factor = 1.0

        congestion_mult = position.get_congestion_multiplier(cfg)
        availability = position.get_resource_availability_factor(cfg)
        base_yield = cfg.YIELD

        if not position.is_failed:
            true_fit = 1.0 - abs(self._agenda - position.requirement)
            true_fit = max(0, true_fit)
            self.fit_history.append(true_fit)

        yield_amount = base_yield * spec_factor * congestion_mult * availability

        if cfg.RESOURCE_AVAILABILITY_MODE != "infinite":
            position.extract_resource(yield_amount, cfg)

        return yield_amount
    
    def _decay_memory(self, cfg: 'Config') -> None:
        """Apply memory decay to outcome history."""
        if not self.outcome_memory:
            return
        self.outcome_memory = [
            (tick, weight * cfg.MEMORY_DECAY)
            for tick, weight in self.outcome_memory
            if weight * cfg.MEMORY_DECAY > 0.01
        ]
    
    def record_outcome(self, outcome: float, tick: int) -> None:
        """Record a contest outcome in memory."""
        with self._lock:
            self.outcome_memory.append((tick, outcome))
    
    def get_weighted_outcome_average(self) -> float:
        """Get memory-weighted average of recent outcomes."""
        with self._lock:
            if not self.outcome_memory:
                return 0.5
            total_weight = sum(w for _, w in self.outcome_memory)
            if total_weight == 0:
                return 0.5
            return sum(w * o for o, w in self.outcome_memory) / total_weight
    
    def resist_agenda_change(self, proposed_change: float, cfg: 'Config') -> float:
        """Apply identity strength resistance to agenda change."""
        if cfg.IDENTITY_STRENGTH <= 0:
            return proposed_change
        resistance = cfg.IDENTITY_STRENGTH
        actual_change = proposed_change * (1 - resistance)
        return actual_change
    
    def apply_cultural_currents(self, cfg: 'Config', rng: np.random.Generator, tick: int = 0) -> None:
        """Apply cultural current influences to agenda."""
        with self._lock:
            if not cfg.CULTURAL_CURRENTS_ENABLED or not self.current_sensitivities:
                return

            total_shift = 0.0
            old_agenda = self._agenda

            for current_name, current_data in cfg.CULTURAL_CURRENTS.items():
                sensitivity = self.current_sensitivities.get(current_name, 0.0)
                if sensitivity <= 0:
                    continue

                strength = current_data.get('strength', 0.0)
                direction = current_data.get('direction', 'neutral')

                if direction == 'anti_establishment':
                    shift = (self._agenda - 0.5) * strength * sensitivity
                elif direction == 'expertise':
                    shift = (0.6 - self._agenda) * strength * sensitivity
                elif direction == 'protectionist':
                    shift = (0.8 - self._agenda) * strength * sensitivity
                elif direction == 'integration':
                    shift = (0.3 - self._agenda) * strength * sensitivity
                else:
                    shift = rng.normal(0, strength * sensitivity * 0.1)

                total_shift += shift

            if total_shift != 0:
                noise = rng.normal(0, cfg.CURRENT_DRIFT_RATE * 0.5)
                self._agenda = np.clip(self._agenda + total_shift + noise, 0.0, 1.0)
                
                if self._event_callback and abs(old_agenda - self._agenda) > 1e-10:
                    # Already imported
                    self._event_callback(AgendaChangedEvent(
                        event_type=EventType.AGENDA_CHANGED,
                        tick=tick,
                        source=f"faction_{self.id}",
                        faction_id=self.id,
                        old_value=old_agenda,
                        new_value=self._agenda,
                        change_type="cultural_current"
                    ))
    
    def get_theory_bonus(self, position: 'Position', cfg: 'Config') -> float:
        """Get theory-specific bonus for contest at this position."""
        if not cfg.HETEROGENEOUS_THEORIES:
            return 1.0

        sector = getattr(position, 'sector', None)
        if sector is None:
            return 1.0

        affinities = {
            'classical': {'finance': 1.2, 'tech': 1.1, 'manufacturing': 1.1},
            'marxist': {'manufacturing': 1.2, 'government': 1.1},
            'behavioral': {'media': 1.2, 'tech': 1.1},
            'institutionalist': {'government': 1.2, 'academia': 1.1, 'healthcare': 1.1},
        }

        return affinities.get(self.theory, {}).get(sector, 1.0)
    
    def choose_target(self, cfg: 'Config', model, rng: np.random.Generator) -> Optional[int]:
        """Choose a target position to move to."""
        if cfg.MOVEMENT_TYPE == "random_walk":
            return self._random_walk(cfg, model, rng)
        elif cfg.MOVEMENT_TYPE == "greedy_perceived":
            return self._greedy_perceived(cfg, model, rng)
        else:
            return self._random_walk(cfg, model, rng)
    
    def _random_walk(self, cfg: 'Config', model, rng: np.random.Generator) -> Optional[int]:
        """Random walk movement with stay probability."""
        if rng.random() < cfg.STAY_PROB:
            return None
        if self.position_id is not None:
            neighbors = list(model.graph.neighbors(self.position_id))
            if not neighbors:
                return None
            return rng.choice(neighbors)
        else:
            return rng.choice(list(model.positions.keys()))
    
    def _greedy_perceived(self, cfg: 'Config', model, rng: np.random.Generator) -> Optional[int]:
        """Move to position with best perceived fit."""
        if rng.random() < cfg.STAY_PROB:
            return None

        best_pos = None
        best_fit = -1

        candidates = [self.position_id] if self.position_id is not None else []
        if self.position_id is not None:
            candidates.extend(model.graph.neighbors(self.position_id))
        else:
            candidates = list(model.positions.keys())

        for pos_id in candidates:
            if pos_id is None:
                continue
            pos = model.positions[pos_id]
            if pos.is_failed:
                continue

            perceived_req = pos.get_perceived_requirement(cfg, rng)
            fit = 1.0 - abs(self._agenda - perceived_req)

            if fit > best_fit:
                best_fit = fit
                best_pos = pos_id

        return best_pos
    
    def bid_score(self, cfg: 'Config', fit: float) -> float:
        """Calculate bid score for contest."""
        with self._lock:
            normalized_capital = self._capital / (self._capital + 1)

            if cfg.BID_FORMULA == "multiplicative":
                return (normalized_capital ** (1 - cfg.ALPHA)) * (fit ** cfg.ALPHA)
            elif cfg.BID_FORMULA == "additive":
                return (1 - cfg.ALPHA) * normalized_capital + cfg.ALPHA * fit
            elif cfg.BID_FORMULA == "ratio":
                if fit <= 0:
                    return normalized_capital * 0.001
                return (normalized_capital ** (1 - cfg.ALPHA)) / (fit ** (-cfg.ALPHA))
            else:
                return normalized_capital
    
    def get_state_snapshot(self) -> FactionState:
        """Get immutable snapshot of current state."""
        with self._lock:
            return FactionState(
                id=self.id,
                agenda=self._agenda,
                capital=self._capital,
                position_id=self.position_id,
                is_extinct=self.is_extinct,
                social_capital=self.social_capital,
                theory=self.theory
            )
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        with self._lock:
            return {
                'id': self.id,
                'agenda': self._agenda,
                'capital': self._capital,
                'position_id': self.position_id,
                'is_extinct': self.is_extinct,
                'total_wins': self.total_wins,
                'total_losses': self.total_losses,
                'mean_fit': np.mean(self.fit_history) if self.fit_history else 0.0,
            }
