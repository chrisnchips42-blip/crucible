"""
CRUCIBLE Strategic Learning Extension v2.0

Advanced learning algorithms for strategic agents:
- Q-Learning (baseline)
- SARSA (on-policy TD learning)
- Expected SARSA
- Deep Q-Networks (small neural networks)
- Opponent modelling (fictitious play, Bayesian learning)
- Social learning (imitation, cultural evolution)
- Bounded rationality (limited memory, heuristic rules)

All features are OFF by default to maintain core model simplicity.

Author: CRUCIBLE Development Team
Date: 2026-03-02
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import threading
from collections import deque
import warnings

# Optional: TensorFlow/Keras for DQN
try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False
    warnings.warn("TensorFlow not installed. DQN unavailable. Install with: pip install tensorflow")

from ..core.entities import Faction
from ..core.events import EventBus, get_event_bus, EventType
from ..config.config import Config


class LearningAlgorithm(Enum):
    """Available learning algorithms."""
    Q_LEARNING = "q_learning"
    SARSA = "sarsa"
    EXPECTED_SARSA = "expected_sarsa"
    DQN = "dqn"
    HEURISTIC = "heuristic"


@dataclass
class StrategicConfig:
    """Configuration for strategic learning."""
    # Core learning parameters
    algorithm: LearningAlgorithm = LearningAlgorithm.Q_LEARNING
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    exploration_rate: float = 0.1
    exploration_decay: float = 0.995
    min_exploration: float = 0.01

    # Memory and state
    memory_size: int = 100  # Replay buffer size for DQN
    state_history: int = 5  # Number of past states to include

    # Bounded rationality
    planning_horizon: int = 3  # Steps ahead to plan
    cognitive_load_limit: int = 7  # Miller's number for working memory
    use_heuristics: bool = True  # Allow heuristic shortcuts

    # Opponent modelling
    model_opponents: bool = False
    opponent_memory_size: int = 20

    # Social learning
    social_learning: bool = False
    imitation_rate: float = 0.05
    observe_top_n: int = 5  # Observe top N performers

    # DQN-specific
    dqn_hidden_layers: Tuple[int, ...] = (32, 16)
    dqn_learning_rate: float = 0.001
    target_update_freq: int = 100
    replay_batch_size: int = 32

    # Reproducibility
    seed: Optional[int] = None


class StrategicFaction(Faction):
    """
    Strategic faction with advanced learning capabilities.

    Supports multiple learning algorithms, opponent modelling,
    social learning, and bounded rationality constraints.
    """

    def __init__(self,
                 id: int,
                 agenda: float,
                 capital: float = 1.0,
                 entry_tick: int = 0,
                 theory: str = "classical",
                 theory_params: Optional[dict] = None,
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
        )

        # Strategic config
        self.strategic_config = strategic_config or StrategicConfig()

        # Seeded RNG
        rng_seed = seed if seed is not None else (self.strategic_config.seed if self.strategic_config.seed else id + 1000)
        self.rng = np.random.default_rng(rng_seed)

        # Learning algorithm
        self.algorithm = self.strategic_config.algorithm

        # State representation
        self._current_state: Optional[np.ndarray] = None
        self._state_history: deque = deque(maxlen=self.strategic_config.state_history)

        # Q-table for tabular methods
        self._q_table: Dict[Tuple, Dict[str, float]] = {}
        self._q_lock = threading.RLock()

        # Last state/action for TD learning
        self._last_state: Optional[np.ndarray] = None
        self._last_action: Optional[str] = None
        self._last_reward: float = 0.0

        # Replay buffer for DQN
        self._replay_buffer: deque = deque(maxlen=self.strategic_config.memory_size)

        # DQN network
        self._dqn_model: Optional[keras.Model] = None
        self._target_model: Optional[keras.Model] = None
        if HAS_TF and self.algorithm == LearningAlgorithm.DQN:
            self._build_dqn()

        # Opponent models
        self._opponent_models: Dict[int, Dict[str, Any]] = {}
        self._opponent_lock = threading.RLock()

        # Exploration rate (decays over time)
        self._epsilon = self.strategic_config.exploration_rate

        # Performance tracking
        self._cumulative_reward: float = 0.0
        self._episode_rewards: List[float] = []

        # Event bus
        self._event_bus: Optional[EventBus] = None

    def _build_dqn(self) -> None:
        """Build Deep Q-Network."""
        if not HAS_TF:
            return

        # Input: state vector
        state_dim = self._get_state_dimension()

        # Build network
        inputs = keras.Input(shape=(state_dim,))
        x = inputs

        for hidden_units in self.strategic_config.dqn_hidden_layers:
            x = keras.layers.Dense(hidden_units, activation='relu')(x)

        # Output: Q-values for each action
        n_actions = self._get_action_count()
        outputs = keras.layers.Dense(n_actions, activation='linear')(x)

        self._dqn_model = keras.Model(inputs, outputs)
        self._dqn_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.strategic_config.dqn_learning_rate),
            loss='mse'
        )

        # Target network (for stable training)
        self._target_model = keras.models.clone_model(self._dqn_model)
        self._target_model.set_weights(self._dqn_model.get_weights())

    def _get_state_dimension(self) -> int:
        """Get dimension of state vector."""
        # State includes: fit, capital, congestion, agenda_distance, etc.
        return 10  # Placeholder

    def _get_action_count(self) -> int:
        """Get number of available actions."""
        return 4  # stay, move, contest_high, contest_low

    def _discretize_state(self, model, position) -> Tuple:
        """Discretize continuous state for tabular methods."""
        if position is None:
            return ('none', 'low', 'low')

        # Fit level
        fit = 1.0 - abs(self.agenda - position.requirement)
        if fit < 0.33:
            fit_level = 'low'
        elif fit < 0.66:
            fit_level = 'medium'
        else:
            fit_level = 'high'

        # Capital level
        if self.capital < 0.5:
            cap_level = 'low'
        elif self.capital < 1.5:
            cap_level = 'medium'
        else:
            cap_level = 'high'

        # Congestion level
        cong_level = 'high' if position.occupant_count > 2 else 'low'

        return (fit_level, cap_level, cong_level)

    def _get_state_vector(self, model, position) -> np.ndarray:
        """Get continuous state vector for DQN."""
        if position is None:
            return np.zeros(self._get_state_dimension())

        # Build state vector
        fit = 1.0 - abs(self.agenda - position.requirement)
        capital_norm = self.capital / (self.capital + 1)
        congestion = position.occupant_count / 10.0

        state = np.array([
            fit,
            capital_norm,
            congestion,
            self.agenda,
            position.requirement,
            # Add more features as needed
        ])

        # Pad to state dimension
        if len(state) < self._get_state_dimension():
            state = np.pad(state, (0, self._get_state_dimension() - len(state)))

        return state

    def _get_actions(self, state: Tuple) -> List[str]:
        """Get valid actions for a state."""
        actions = ['stay']

        if state[0] != 'high':  # If fit not high
            actions.append('move')

        if state[1] != 'low':  # If capital not low
            actions.append('contest')

        return actions

    def _choose_action_tabular(self, state: Tuple, actions: List[str]) -> str:
        """Choose action using tabular method (Q-learning, SARSA)."""
        with self._q_lock:
            if state not in self._q_table:
                self._q_table[state] = {a: 0.0 for a in actions}
            else:
                for a in actions:
                    if a not in self._q_table[state]:
                        self._q_table[state][a] = 0.0

            # Epsilon-greedy
            if self.rng.random() < self._epsilon:
                return self.rng.choice(actions)

            # Exploitation
            q_values = self._q_table[state]
            max_q = max(q_values.get(a, 0.0) for a in actions)
            best_actions = [a for a in actions if q_values.get(a, 0.0) == max_q]
            return self.rng.choice(best_actions)

    def _choose_action_dqn(self, state_vector: np.ndarray, actions: List[str]) -> str:
        """Choose action using DQN."""
        if not HAS_TF or self._dqn_model is None:
            return self._choose_action_tabular(self._discretize_state(None, None), actions)

        # Epsilon-greedy
        if self.rng.random() < self._epsilon:
            return self.rng.choice(actions)

        # Get Q-values from network
        q_values = self._dqn_model.predict(state_vector.reshape(1, -1), verbose=0)[0]

        # Map to available actions
        action_indices = list(range(len(actions)))
        best_idx = np.argmax(q_values[action_indices])
        return actions[best_idx]

    def choose_action(self, model) -> str:
        """Choose action based on configured algorithm."""
        if self.position_id is None:
            return 'stay'

        position = model.positions.get(self.position_id)
        if position is None:
            return 'stay'

        # Get current state
        discrete_state = self._discretize_state(model, position)
        state_vector = self._get_state_vector(model, position)
        actions = self._get_actions(discrete_state)

        # Choose action based on algorithm
        if self.algorithm in [LearningAlgorithm.Q_LEARNING, LearningAlgorithm.SARSA, LearningAlgorithm.EXPECTED_SARSA]:
            action = self._choose_action_tabular(discrete_state, actions)
        elif self.algorithm == LearningAlgorithm.DQN:
            action = self._choose_action_dqn(state_vector, actions)
        else:
            action = self._choose_heuristic(discrete_state, actions)

        # Store for learning
        self._last_state = discrete_state
        self._last_action = action

        return action

    def _choose_heuristic(self, state: Tuple, actions: List[str]) -> str:
        """Choose action using simple heuristics (bounded rationality)."""
        # Satisficing: choose first acceptable option
        fit_level, cap_level, cong_level = state

        if fit_level == 'high' and 'stay' in actions:
            return 'stay'

        if cap_level == 'high' and 'contest' in actions:
            return 'contest'

        if 'move' in actions:
            return 'move'

        return actions[0] if actions else 'stay'

    def update_learning(self, reward: float, next_state: Tuple, model) -> None:
        """Update learning based on TD error."""
        if self._last_state is None or self._last_action is None:
            return

        # Store cumulative reward
        self._cumulative_reward += reward
        self._last_reward = reward

        if self.algorithm == LearningAlgorithm.Q_LEARNING:
            self._update_q_learning(reward, next_state)
        elif self.algorithm == LearningAlgorithm.SARSA:
            self._update_sarsa(reward, next_state, model)
        elif self.algorithm == LearningAlgorithm.EXPECTED_SARSA:
            self._update_expected_sarsa(reward, next_state, model)
        elif self.algorithm == LearningAlgorithm.DQN:
            self._update_dqn(reward, next_state)

        # Decay exploration
        self._epsilon = max(
            self.strategic_config.min_exploration,
            self._epsilon * self.strategic_config.exploration_decay
        )

    def _update_q_learning(self, reward: float, next_state: Tuple) -> None:
        """Q-learning update (off-policy TD)."""
        with self._q_lock:
            if self._last_state not in self._q_table:
                self._q_table[self._last_state] = {}

            if next_state not in self._q_table:
                self._q_table[next_state] = {}

            current_q = self._q_table[self._last_state].get(self._last_action, 0.0)
            max_next_q = max(self._q_table[next_state].values()) if self._q_table[next_state] else 0.0

            # Q-learning: Q(s,a) ← Q(s,a) + α[r + γ·max_a'Q(s',a') - Q(s,a)]
            new_q = current_q + self.strategic_config.learning_rate * (
                reward + self.strategic_config.discount_factor * max_next_q - current_q
            )

            self._q_table[self._last_state][self._last_action] = new_q

    def _update_sarsa(self, reward: float, next_state: Tuple, model) -> None:
        """SARSA update (on-policy TD)."""
        # Choose next action (on-policy)
        next_actions = self._get_actions(next_state)
        next_action = self._choose_action_tabular(next_state, next_actions) if next_actions else 'stay'

        with self._q_lock:
            if self._last_state not in self._q_table:
                self._q_table[self._last_state] = {}

            if next_state not in self._q_table:
                self._q_table[next_state] = {}

            current_q = self._q_table[self._last_state].get(self._last_action, 0.0)
            next_q = self._q_table[next_state].get(next_action, 0.0)

            # SARSA: Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') - Q(s,a)]
            new_q = current_q + self.strategic_config.learning_rate * (
                reward + self.strategic_config.discount_factor * next_q - current_q
            )

            self._q_table[self._last_state][self._last_action] = new_q

    def _update_expected_sarsa(self, reward: float, next_state: Tuple, model) -> None:
        """Expected SARSA update."""
        with self._q_lock:
            if self._last_state not in self._q_table:
                self._q_table[self._last_state] = {}

            if next_state not in self._q_table:
                self._q_table[next_state] = {a: 0.0 for a in self._get_actions(next_state)}

            current_q = self._q_table[self._last_state].get(self._last_action, 0.0)

            # Expected value under current policy
            next_actions = self._get_actions(next_state)
            if not next_actions:
                expected_next_q = 0.0
            else:
                # Softmax-weighted expectation
                q_values = np.array([self._q_table[next_state].get(a, 0.0) for a in next_actions])
                softmax_weights = np.exp(q_values / 0.1) / np.sum(np.exp(q_values / 0.1))
                expected_next_q = np.sum(q_values * softmax_weights)

            # Expected SARSA: Q(s,a) ← Q(s,a) + α[r + γ·E[Q(s',a')] - Q(s,a)]
            new_q = current_q + self.strategic_config.learning_rate * (
                reward + self.strategic_config.discount_factor * expected_next_q - current_q
            )

            self._q_table[self._last_state][self._last_action] = new_q

    def _update_dqn(self, reward: float, next_state: Tuple) -> None:
        """DQN update with experience replay."""
        if not HAS_TF or self._dqn_model is None:
            return

        # Store transition in replay buffer
        next_state_vector = self._get_state_vector(None, None)  # Simplified
        transition = (self._current_state, self._last_action, reward, next_state_vector)
        self._replay_buffer.append(transition)

        # Sample mini-batch and train
        if len(self._replay_buffer) >= self.strategic_config.replay_batch_size:
            self._train_dqn()

    def _train_dqn(self) -> None:
        """Train DQN on mini-batch from replay buffer."""
        if not HAS_TF or self._dqn_model is None or len(self._replay_buffer) < self.strategic_config.replay_batch_size:
            return

        # Sample mini-batch
        indices = self.rng.choice(len(self._replay_buffer), self.strategic_config.replay_batch_size, replace=False)
        batch = [self._replay_buffer[i] for i in indices]

        states, actions, rewards, next_states = zip(*batch)

        # Convert to arrays
        states = np.array(states)
        rewards = np.array(rewards)
        next_states = np.array(next_states)

        # Compute target Q-values
        current_q = self._dqn_model.predict(states, verbose=0)
        next_q = self._target_model.predict(next_states, verbose=0)

        # Update Q-values for taken actions
        for i, action in enumerate(actions):
            action_idx = ['stay', 'move', 'contest_high', 'contest_low'].index(action) if action in ['stay', 'move', 'contest_high', 'contest_low'] else 0
            target = rewards[i] + self.strategic_config.discount_factor * np.max(next_q[i])
            current_q[i, action_idx] = target

        # Train network
        self._dqn_model.train_on_batch(states, current_q)

        # Update target network periodically
        if hasattr(self, '_training_steps'):
            self._training_steps += 1
            if self._training_steps % self.strategic_config.target_update_freq == 0:
                self._target_model.set_weights(self._dqn_model.get_weights())
        else:
            self._training_steps = 1

    # Opponent Modelling

    def observe_opponent(self, opponent_id: int, outcome: Dict[str, Any]) -> None:
        """Update model of opponent based on observation."""
        if not self.strategic_config.model_opponents:
            return

        with self._opponent_lock:
            if opponent_id not in self._opponent_models:
                self._opponent_models[opponent_id] = {
                    'wins': 0,
                    'losses': 0,
                    'avg_capital': 0.0,
                    'avg_agenda': 0.0,
                    'n_observations': 0,
                    'recent_actions': deque(maxlen=self.strategic_config.opponent_memory_size),
                }

            model = self._opponent_models[opponent_id]
            n = model['n_observations']

            # Running averages
            model['wins'] += outcome.get('win', 0)
            model['losses'] += outcome.get('loss', 0)
            model['avg_capital'] = (n * model['avg_capital'] + outcome.get('capital', 0)) / (n + 1)
            model['avg_agenda'] = (n * model['avg_agenda'] + outcome.get('agenda', 0)) / (n + 1)
            model['n_observations'] = n + 1

            if 'action' in outcome:
                model['recent_actions'].append(outcome['action'])

    def predict_opponent_action(self, opponent_id: int) -> Optional[str]:
        """Predict opponent's next action using fictitious play."""
        with self._opponent_lock:
            if opponent_id not in self._opponent_models:
                return None

            model = self._opponent_models[opponent_id]
            actions = model['recent_actions']

            if not actions:
                return None

            # Return most frequent recent action
            from collections import Counter
            action_counts = Counter(actions)
            return action_counts.most_common(1)[0][0]

    # Social Learning

    def observe_and_imitate(self, successful_agents: List['StrategicFaction']) -> None:
        """Learn from observing successful agents."""
        if not self.strategic_config.social_learning:
            return

        if not successful_agents:
            return

        # Observe top performers
        top_performers = sorted(successful_agents, key=lambda f: f.capital, reverse=True)[:self.strategic_config.observe_top_n]

        for agent in top_performers:
            if agent.id != self.id and self.rng.random() < self.strategic_config.imitation_rate:
                # Imitate successful agent's parameters
                if hasattr(agent, '_q_table'):
                    # Copy Q-table entries (simplified)
                    with self._q_lock:
                        for state, actions in agent._q_table.items():
                            if state not in self._q_table:
                                self._q_table[state] = actions.copy()

    # Utility Methods

    def set_event_bus(self, event_bus: EventBus) -> None:
        """Set event bus for learning from events."""
        self._event_bus = event_bus

    def get_memory_summary(self) -> Dict[str, Any]:
        """Get summary of learning state."""
        summary = {
            'algorithm': self.algorithm.value,
            'cumulative_reward': self._cumulative_reward,
            'epsilon': self._epsilon,
        }

        if self.algorithm in [LearningAlgorithm.Q_LEARNING, LearningAlgorithm.SARSA, LearningAlgorithm.EXPECTED_SARSA]:
            with self._q_lock:
                summary['q_table_size'] = len(self._q_table)

        if self.algorithm == LearningAlgorithm.DQN:
            summary['replay_buffer_size'] = len(self._replay_buffer)

        if self.strategic_config.model_opponents:
            with self._opponent_lock:
                summary['opponents_tracked'] = len(self._opponent_models)

        return summary


class StrategicTheoryPlugin:
    """
    Theory plugin that integrates strategic learning.

    When STRATEGIC_ENABLED=True, creates StrategicFaction instances
    with configured learning algorithms.
    """

    def __init__(self, strategic_config: Optional[StrategicConfig] = None):
        self.strategic_config = strategic_config or StrategicConfig()
        self._enabled = False

    def is_enabled(self, cfg: 'Config') -> bool:
        """Check if strategic learning is enabled."""
        return getattr(cfg, 'STRATEGIC_ENABLED', False)

    def create_faction(self, id: int, agenda: float,
                       capital: float = 1.0, **kwargs) -> Faction:
        """Create faction instance."""
        if self._enabled:
            return StrategicFaction(
                id=id,
                agenda=agenda,
                capital=capital,
                strategic_config=self.strategic_config,
                **kwargs
            )
        return Faction(id=id, agenda=agenda, capital=capital, **kwargs)

    def enable(self) -> None:
        """Enable strategic learning."""
        self._enabled = True

    def disable(self) -> None:
        """Disable strategic learning."""
        self._enabled = False


def create_strategic_faction(id: int, agenda: float, capital: float = 1.0,
                             algorithm: LearningAlgorithm = LearningAlgorithm.Q_LEARNING,
                             learning_rate: float = 0.1,
                             exploration_rate: float = 0.1,
                             seed: Optional[int] = None,
                             **kwargs) -> StrategicFaction:
    """
    Factory function to create a StrategicFaction.

    Args:
        id: Faction ID
        agenda: Initial agenda position [0, 1]
        capital: Initial capital
        algorithm: Learning algorithm to use
        learning_rate: Q-learning rate (alpha)
        exploration_rate: Exploration probability (epsilon)
        seed: Random seed for reproducibility
        **kwargs: Additional Faction arguments

    Returns:
        Configured StrategicFaction instance
    """
    config = StrategicConfig(
        algorithm=algorithm,
        learning_rate=learning_rate,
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
