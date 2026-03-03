"""
CRUCIBLE Strategic Learning Extension (Experimental)

Optional extension for agents with short-term memory and Q-learning capabilities.

WARNING: This is an EXPERIMENTAL feature. It turns the toy model into a more
complex simulator. Reproducibility and simplicity are reduced.

Default: OFF (core factions remain reactive)

Features:
- StrategicFaction: Base class inheriting from Faction with learning capabilities
- Short-term memory: Last 10 outcomes per position
- Q-learning: For movement choice and contest bidding
- Config flags: STRATEGIC_ENABLED, LEARNING_RATE, DISCOUNT, EPSILON

Thread-safe and integrates with existing EventBus.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import threading
from collections import deque

from ..core.entities import Faction
from ..core.events import EventBus, get_event_bus, EventType, Event
from ..config.config import Config


@dataclass
class StrategicConfig:
    """Configuration for strategic learning."""
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    exploration_rate: float = 0.1
    exploration_decay: float = 0.995
    min_exploration: float = 0.01
    memory_size: int = 10  # Last N outcomes per position
    seed: Optional[int] = None  # For reproducible RNG


class StrategicFaction(Faction):
    """
    Strategic faction with short-term memory and Q-learning.

    Extends base Faction with:
    - Short-term memory: Last 10 outcomes per position
    - Q-tables: position → expected value, action → bid adjustment
    - Learning: Updates Q-values based on outcomes

    Thread-safe with event bus integration.
    """

    def __init__(self,
                 id: int,
                 agenda: float,
                 capital: float = 1.0,
                 entry_tick: int = 0,
                 theory: str = "classical",
                 theory_params: Optional[dict] = None,
                 current_sensitivities: Optional[dict] = None,
                 sector: Optional[str] = None,
                 strategic_config: Optional[StrategicConfig] = None,
                 seed: Optional[int] = None):
        # Initialize base Faction
        super().__init__(
            id=id,
            agenda=agenda,
            capital=capital,
            entry_tick=entry_tick,
            theory=theory,
            theory_params=theory_params,
            current_sensitivities=current_sensitivities,
            sector=sector
        )

        # Strategic learning config
        self.strategic_config = strategic_config or StrategicConfig()

        # Seeded RNG for reproducibility (FIX: was using np.random.random())
        # Uses config seed if provided, otherwise faction ID-based seed
        rng_seed = seed if seed is not None else (self.strategic_config.seed if self.strategic_config.seed else id + 1000)
        self.rng = np.random.default_rng(rng_seed)

        # Short-term memory: position_id -> deque of (tick, outcome, reward)
        self._position_memory: Dict[int, deque] = {}
        self._memory_lock = threading.RLock()

        # Q-tables
        # State: (fit_level, capital_level, congestion_level) -> action -> value
        # Actions: 'stay', 'move', 'contest_high', 'contest_low'
        self._q_table_movement: Dict[Tuple, Dict[str, float]] = {}
        self._q_table_bidding: Dict[Tuple, Dict[str, float]] = {}
        self._q_lock = threading.RLock()

        # Current state for learning
        self._last_state: Optional[Tuple] = None
        self._last_action: Optional[str] = None
        self._last_bid_state: Optional[Tuple] = None
        self._last_bid_action: Optional[str] = None

        # Exploration rate (decays over time)
        self._epsilon = self.strategic_config.exploration_rate

        # Event bus reference
        self._event_bus: Optional[EventBus] = None

    def set_event_bus(self, event_bus: EventBus) -> None:
        """Set event bus for learning from events."""
        self._event_bus = event_bus

    def _get_position_memory(self, position_id: int) -> List[Tuple[int, float, float]]:
        """Get memory for a specific position."""
        with self._memory_lock:
            if position_id not in self._position_memory:
                self._position_memory[position_id] = deque(
                    maxlen=self.strategic_config.memory_size
                )
            return list(self._position_memory[position_id])

    def _add_to_memory(self, position_id: int, tick: int,
                       outcome: float, reward: float) -> None:
        """Add outcome to position memory."""
        with self._memory_lock:
            if position_id not in self._position_memory:
                self._position_memory[position_id] = deque(
                    maxlen=self.strategic_config.memory_size
                )
            self._position_memory[position_id].append((tick, outcome, reward))

    def _discretize_state(self, fit: float, capital: float,
                          congestion: int) -> Tuple[str, str, str]:
        """Discretize continuous state for Q-table lookup."""
        # Fit level
        if fit < 0.33:
            fit_level = 'low'
        elif fit < 0.66:
            fit_level = 'medium'
        else:
            fit_level = 'high'

        # Capital level (relative to initial)
        if capital < 0.5:
            cap_level = 'low'
        elif capital < 1.5:
            cap_level = 'medium'
        else:
            cap_level = 'high'

        # Congestion level
        cong_level = 'high' if congestion > 2 else 'low'

        return (fit_level, cap_level, cong_level)

    def _get_q_value(self, q_table: Dict, state: Tuple,
                     action: str, default: float = 0.0) -> float:
        """Get Q-value for state-action pair."""
        with self._q_lock:
            if state not in q_table:
                q_table[state] = {'stay': 0.0, 'move': 0.0,
                                  'contest_high': 0.0, 'contest_low': 0.0}
            return q_table[state].get(action, default)

    def _update_q_value(self, q_table: Dict, state: Tuple, action: str,
                        reward: float, next_state: Tuple,
                        gamma: float, alpha: float) -> None:
        """Update Q-value using Q-learning update rule."""
        with self._q_lock:
            if state not in q_table:
                q_table[state] = {'stay': 0.0, 'move': 0.0,
                                  'contest_high': 0.0, 'contest_low': 0.0}
            if next_state not in q_table:
                q_table[next_state] = {'stay': 0.0, 'move': 0.0,
                                       'contest_high': 0.0, 'contest_low': 0.0}

            # Q-learning update: Q(s,a) ← Q(s,a) + α[r + γ·max_a'Q(s',a') - Q(s,a)]
            current_q = q_table[state].get(action, 0.0)
            max_next_q = max(q_table[next_state].values())
            new_q = current_q + alpha * (reward + gamma * max_next_q - current_q)
            q_table[state][action] = new_q

    def _choose_action(self, q_table: Dict, state: Tuple,
                       actions: List[str]) -> str:
        """Choose action using epsilon-greedy policy."""
        with self._q_lock:
            if state not in q_table:
                q_table[state] = {a: 0.0 for a in actions}

            # Exploration
            if self.rng.random() < self._epsilon:
                return self.rng.choice(actions)

            # Exploitation
            q_values = q_table[state]
            max_q = max(q_values.get(a, 0.0) for a in actions)
            best_actions = [a for a in actions if q_values.get(a, 0.0) == max_q]
            return self.rng.choice(best_actions)

    def choose_target(self, cfg: 'Config', model,
                      rng: np.random.Generator) -> Optional[int]:
        """
        Choose target position using Q-learning.

        Falls back to base class behavior if STRATEGIC_ENABLED is False.
        """
        # Check if strategic learning is enabled
        if not getattr(cfg, 'STRATEGIC_ENABLED', False):
            return super().choose_target(cfg, model, rng)

        if self.position_id is None:
            return super().choose_target(cfg, model, rng)

        position = model.positions.get(self.position_id)
        if position is None:
            return super().choose_target(cfg, model, rng)

        # Get current state
        fit = 1.0 - abs(self.agenda - position.requirement)
        state = self._discretize_state(fit, self.capital, position.occupant_count)

        # Store last state for learning
        self._last_state = state

        # Choose movement action
        actions = ['stay', 'move']
        action = self._choose_action(self._q_table_movement, state, actions)
        self._last_action = action

        # Execute action
        if action == 'stay' or rng.random() < cfg.STAY_PROB:
            return None

        # Move: choose neighbor with highest expected value
        neighbors = list(model.graph.neighbors(self.position_id))
        if not neighbors:
            return None

        # Evaluate neighbors
        best_neighbor = None
        best_value = -np.inf

        for neighbor_id in neighbors:
            neighbor = model.positions.get(neighbor_id)
            if neighbor is None or neighbor.is_failed:
                continue

            n_fit = 1.0 - abs(self.agenda - neighbor.requirement)
            n_state = self._discretize_state(n_fit, self.capital,
                                             neighbor.occupant_count)
            value = self._get_q_value(self._q_table_movement, n_state, 'stay')

            # Add memory-based bonus
            memory = self._get_position_memory(neighbor_id)
            if memory:
                avg_reward = np.mean([r for _, _, r in memory])
                value += 0.1 * avg_reward

            if value > best_value:
                best_value = value
                best_neighbor = neighbor_id

        return best_neighbor if best_neighbor is not None else rng.choice(neighbors)

    def get_bid_adjustment(self, position_id: int, base_bid: float,
                           contest_intensity: str = 'normal') -> float:
        """
        Get Q-learning based bid adjustment.

        contest_intensity: 'low', 'normal', 'high'
        """
        if not getattr(self, 'strategic_config', None):
            return base_bid

        # Get state for bidding
        state = (contest_intensity,)

        # Choose bid action
        actions = ['bid_normal', 'bid_aggressive', 'bid_conservative']
        action = self._choose_action(self._q_table_bidding, state, actions)
        self._last_bid_state = state
        self._last_bid_action = action

        # Apply adjustment
        if action == 'bid_aggressive':
            return base_bid * 1.2
        elif action == 'bid_conservative':
            return base_bid * 0.8
        return base_bid

    def record_outcome(self, outcome: float, tick: int,
                       position_id: Optional[int] = None,
                       reward: Optional[float] = None) -> None:
        """
        Record contest outcome and update Q-values.

        outcome: 1.0 for win, 0.0 for loss
        reward: Optional custom reward (default: outcome - 0.5)
        """
        if not getattr(cfg := None, 'STRATEGIC_ENABLED', False):
            # Try to get from strategic_config
            pass

        if reward is None:
            reward = outcome - 0.5  # Positive for wins, negative for losses

        # Store in position memory
        if position_id is not None:
            self._add_to_memory(position_id, tick, outcome, reward)

        # Update Q-values for movement
        if self._last_state is not None and self._last_action is not None:
            # Estimate next state (use current position as proxy)
            next_state = self._last_state  # Simplified
            self._update_q_value(
                self._q_table_movement,
                self._last_state,
                self._last_action,
                reward,
                next_state,
                self.strategic_config.discount_factor,
                self.strategic_config.learning_rate
            )

        # Update Q-values for bidding
        if self._last_bid_state is not None and self._last_bid_action is not None:
            self._update_q_value(
                self._q_table_bidding,
                self._last_bid_state,
                self._last_bid_action,
                reward,
                self._last_bid_state,
                self.strategic_config.discount_factor,
                self.strategic_config.learning_rate
            )

        # Call parent method
        super().record_outcome(outcome, tick)

    def step(self, cfg: 'Config', model,
             rng: np.random.Generator, tick: int = 0) -> None:
        """Execute one tick with strategic learning."""
        # Decay exploration rate
        if getattr(cfg, 'STRATEGIC_ENABLED', False):
            self._epsilon = max(
                self.strategic_config.min_exploration,
                self._epsilon * self.strategic_config.exploration_decay
            )

        # Call base step
        super().step(cfg, model, rng, tick)

    def get_memory_summary(self) -> Dict[str, Any]:
        """Get summary of position memories."""
        with self._memory_lock:
            summary = {
                'positions_tracked': len(self._position_memory),
                'total_memories': sum(len(m) for m in self._position_memory.values()),
            }

            # Average reward per position
            avg_rewards = {}
            for pos_id, memory in self._position_memory.items():
                if memory:
                    avg_rewards[pos_id] = np.mean([r for _, _, r in memory])
            summary['avg_rewards'] = avg_rewards

            return summary

    def get_q_table_summary(self) -> Dict[str, Any]:
        """Get summary of Q-tables."""
        with self._q_lock:
            return {
                'movement_states': len(self._q_table_movement),
                'bidding_states': len(self._q_table_bidding),
                'current_epsilon': self._epsilon,
            }


class StrategicTheoryPlugin:
    """
    Theory plugin that swaps in StrategicFaction when enabled.

    When STRATEGIC_ENABLED=True, creates StrategicFaction instead of base Faction.
    Otherwise, behaves as classical theory (no modifications).
    """

    def __init__(self, strategic_config: Optional[StrategicConfig] = None):
        self.strategic_config = strategic_config or StrategicConfig()
        self._enabled = False

    def is_enabled(self, cfg: 'Config') -> bool:
        """Check if strategic learning is enabled."""
        return getattr(cfg, 'STRATEGIC_ENABLED', False)

    def create_faction(self, id: int, agenda: float,
                       capital: float = 1.0, **kwargs) -> Faction:
        """
        Create faction instance.

        Returns StrategicFaction if enabled, otherwise base Faction.
        """
        if self._enabled:
            return StrategicFaction(
                id=id,
                agenda=agenda,
                capital=capital,
                strategic_config=self.strategic_config,
                **kwargs
            )
        return Faction(id=id, agenda=agenda, capital=capital, **kwargs)

    def modify_bid(self, faction: Faction, base_bid: float,
                   position: Any, cfg: 'Config') -> float:
        """Modify bid based on strategic learning."""
        if isinstance(faction, StrategicFaction) and self._enabled:
            contest_intensity = 'normal'  # Could be computed from position
            return faction.get_bid_adjustment(
                position.id if hasattr(position, 'id') else 0,
                base_bid,
                contest_intensity
            )
        return base_bid

    def on_contest_result(self, faction: Faction, outcome: float,
                          tick: int, position_id: int,
                          cfg: 'Config') -> None:
        """Notify faction of contest result for learning."""
        if isinstance(faction, StrategicFaction) and self._enabled:
            faction.record_outcome(outcome, tick, position_id)

    def enable(self) -> None:
        """Enable strategic learning."""
        self._enabled = True

    def disable(self) -> None:
        """Disable strategic learning."""
        self._enabled = False


def create_strategic_faction(id: int, agenda: float, capital: float = 1.0,
                             learning_rate: float = 0.1,
                             discount_factor: float = 0.95,
                             exploration_rate: float = 0.1,
                             seed: Optional[int] = None,
                             **kwargs) -> StrategicFaction:
    """
    Factory function to create a StrategicFaction.

    Args:
        id: Faction ID
        agenda: Initial agenda position [0, 1]
        capital: Initial capital
        learning_rate: Q-learning rate (alpha)
        discount_factor: Future reward discount (gamma)
        exploration_rate: Exploration probability (epsilon)
        seed: Random seed for reproducibility (default: id + 1000)
        **kwargs: Additional Faction arguments

    Returns:
        Configured StrategicFaction instance
    """
    config = StrategicConfig(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        exploration_rate=exploration_rate,
        seed=seed,
    )
    return StrategicFaction(
        id=id,
        agenda=agenda,
        capital=capital,
        strategic_config=config,
        seed=seed,
        **kwargs
    )


# Convenience function for getting strategic plugin
def get_strategic_plugin(config: Optional[StrategicConfig] = None) -> StrategicTheoryPlugin:
    """Get a configured StrategicTheoryPlugin."""
    return StrategicTheoryPlugin(config)
