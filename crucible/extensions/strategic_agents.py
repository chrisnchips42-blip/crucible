"""
CRUCIBLE Learning Agent Extensions

Optional extensions for agents with memory and adaptive behavior.

Note: These are optional extensions. Core CRUCIBLE agents do not possess
memory or strategic behavior.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from ..core.entities import Faction
    from ..core.model import Model
    from ..config.config import Config


@dataclass
class QLearningConfig:
    """Configuration for Q-learning agent."""
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    exploration_rate: float = 0.1
    exploration_decay: float = 0.995
    min_exploration: float = 0.01


class StrategicFaction:
    """
    Base class for strategic factions with learning capabilities.
    
    Extends basic Faction with:
    - Memory of past interactions
    - Strategy selection
    - Adaptive behavior
    """
    
    def __init__(self, faction_id: int, agenda: float, capital: float = 1.0):
        self.id = faction_id
        self.agenda = agenda
        self.capital = capital
        self.position_id: Optional[int] = None
        self.is_extinct = False
        
        # Memory
        self.history: List[dict] = []
        self.opponent_models: Dict[int, dict] = {}  # Track other factions
        
        # Strategy
        self.current_strategy: str = 'default'
        self.strategy_weights: Dict[str, float] = {}
    
    def observe(self, event: dict) -> None:
        """Record an observation for learning."""
        self.history.append(event)
        
        # Limit history size
        if len(self.history) > 1000:
            self.history = self.history[-500:]
    
    def update_opponent_model(self, opponent_id: int, 
                              observation: dict) -> None:
        """Update internal model of an opponent."""
        if opponent_id not in self.opponent_models:
            self.opponent_models[opponent_id] = {
                'wins': 0,
                'losses': 0,
                'avg_capital': 0,
                'avg_agenda_distance': 0,
                'n_observations': 0,
            }
        
        model = self.opponent_models[opponent_id]
        n = model['n_observations']
        
        # Running averages
        model['wins'] += observation.get('win', 0)
        model['losses'] += observation.get('loss', 0)
        model['avg_capital'] = (n * model['avg_capital'] + 
                                observation.get('capital', 0)) / (n + 1)
        model['avg_agenda_distance'] = (n * model['avg_agenda_distance'] + 
                                        observation.get('agenda_distance', 0)) / (n + 1)
        model['n_observations'] = n + 1
    
    def choose_strategy(self, context: dict) -> str:
        """Choose a strategy based on context."""
        raise NotImplementedError


class QLearningFaction(StrategicFaction):
    """
    Faction with Q-learning for movement and contest decisions.
    
    State space:
    - Position fit (low/medium/high)
    - Capital level (low/medium/high)
    - Congestion (low/high)
    
    Actions:
    - Stay
    - Move to neighbor
    - Challenge (if occupied)
    """
    
    def __init__(self, faction_id: int, agenda: float, capital: float = 1.0,
                 qlr_config: Optional[QLearningConfig] = None):
        super().__init__(faction_id, agenda, capital)
        
        self.qlr_config = qlr_config or QLearningConfig()
        self.epsilon = self.qlr_config.exploration_rate
        
        # Q-table: state -> action -> value
        self.q_table: Dict[tuple, Dict[str, float]] = {}
        
        # Last state and action for learning
        self.last_state: Optional[tuple] = None
        self.last_action: Optional[str] = None
    
    def _discretize_state(self, model: 'Model') -> tuple:
        """Convert continuous state to discrete representation."""
        if self.position_id is None:
            return ('none', 'low', 'low')
        
        position = model.positions[self.position_id]
        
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
        cong_level = 'high' if len(position.occupants) > 2 else 'low'
        
        return (fit_level, cap_level, cong_level)
    
    def _get_actions(self, state: tuple) -> List[str]:
        """Get valid actions for a state."""
        actions = ['stay']
        
        if state[0] != 'high':  # If fit not high, consider moving
            actions.append('move')
        
        if state[1] != 'low':  # If capital not low, consider challenging
            actions.append('challenge')
        
        return actions
    
    def choose_action(self, model: 'Model') -> str:
        """Choose action using epsilon-greedy policy."""
        state = self._discretize_state(model)
        actions = self._get_actions(state)
        
        # Initialize Q-values for new states
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in actions}
        else:
            # Add any new actions
            for a in actions:
                if a not in self.q_table[state]:
                    self.q_table[state][a] = 0.0
        
        # Epsilon-greedy
        if np.random.random() < self.epsilon:
            action = np.random.choice(actions)
        else:
            q_values = {a: self.q_table[state].get(a, 0) for a in actions}
            action = max(q_values, key=q_values.get)
        
        self.last_state = state
        self.last_action = action
        
        return action
    
    def update_q_value(self, reward: float, next_state: tuple, 
                       model: 'Model') -> None:
        """Update Q-value using temporal difference learning."""
        if self.last_state is None or self.last_action is None:
            return
        
        # Get max Q-value for next state
        next_actions = self._get_actions(next_state)
        
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in next_actions}
        
        max_next_q = max(self.q_table[next_state].get(a, 0) for a in next_actions)
        
        # Q-learning update
        current_q = self.q_table[self.last_state].get(self.last_action, 0)
        
        new_q = current_q + self.qlr_config.learning_rate * (
            reward + self.qlr_config.discount_factor * max_next_q - current_q
        )
        
        self.q_table[self.last_state][self.last_action] = new_q
        
        # Decay exploration
        self.epsilon = max(
            self.qlr_config.min_exploration,
            self.epsilon * self.qlr_config.exploration_decay
        )
    
    def calculate_reward(self, old_capital: float, old_fit: float,
                         new_capital: float, new_fit: float,
                         contest_result: Optional[str] = None) -> float:
        """Calculate reward for reinforcement learning."""
        reward = 0.0
        
        # Capital change
        reward += (new_capital - old_capital) * 10
        
        # Fit improvement
        reward += (new_fit - old_fit) * 5
        
        # Contest outcomes
        if contest_result == 'win':
            reward += 2.0
        elif contest_result == 'loss':
            reward -= 1.0
        
        # Survival bonus
        if not self.is_extinct:
            reward += 0.1
        
        return reward


class AdaptiveFaction(StrategicFaction):
    """
    Faction that adapts its agenda based on environmental feedback.
    
    Uses Bayesian updating to estimate optimal agenda position.
    """
    
    def __init__(self, faction_id: int, agenda: float, capital: float = 1.0):
        super().__init__(faction_id, agenda, capital)
        
        # Beliefs about optimal agenda
        self.believed_optimal_mean = agenda
        self.believed_optimal_var = 0.1
        
        # Track success by agenda region
        self.success_by_region: Dict[float, List[float]] = {}
        
        # Adaptation parameters
        self.adaptation_rate = 0.1
        self.exploration_variance = 0.05
    
    def record_outcome(self, position_requirement: float, 
                       success: bool, reward: float) -> None:
        """Record outcome for belief updating."""
        # Bin by position requirement
        region = round(position_requirement, 1)
        
        if region not in self.success_by_region:
            self.success_by_region[region] = []
        
        self.success_by_region[region].append(reward if success else -reward)
    
    def update_beliefs(self) -> None:
        """Update beliefs about optimal agenda position."""
        if not self.success_by_region:
            return
        
        # Find region with highest average reward
        best_region = None
        best_avg = float('-inf')
        
        for region, rewards in self.success_by_region.items():
            avg = np.mean(rewards)
            if avg > best_avg:
                best_avg = avg
                best_region = region
        
        if best_region is not None:
            # Bayesian update
            prior_precision = 1 / self.believed_optimal_var
            likelihood_precision = 1 / self.exploration_variance
            
            posterior_precision = prior_precision + likelihood_precision
            posterior_mean = (
                prior_precision * self.believed_optimal_mean +
                likelihood_precision * best_region
            ) / posterior_precision
            
            self.believed_optimal_mean = posterior_mean
            self.believed_optimal_var = 1 / posterior_precision
    
    def adapt_agenda(self) -> None:
        """Adjust agenda toward believed optimum with exploration."""
        # Move toward believed optimum
        self.agenda += self.adaptation_rate * (
            self.believed_optimal_mean - self.agenda
        )
        
        # Add exploration noise
        self.agenda += np.random.normal(0, self.exploration_variance)
        
        # Clamp to valid range
        self.agenda = np.clip(self.agenda, 0, 1)


class CoalitionFaction(StrategicFaction):
    """
    Faction capable of forming and maintaining coalitions.
    
    Tracks coalition members and coordinates actions.
    """
    
    def __init__(self, faction_id: int, agenda: float, capital: float = 1.0):
        super().__init__(faction_id, agenda, capital)
        
        self.coalition_members: set = {faction_id}
        self.coalition_leader: Optional[int] = faction_id
        self.coalition_wealth_share: float = 1.0  # Target share for coalition
        
        # Trust levels with other factions
        self.trust: Dict[int, float] = {}
        
        # Coalition contribution history
        self.contributions: List[float] = []
    
    def propose_coalition(self, target_id: int, 
                          target_agenda: float) -> bool:
        """Decide whether to propose coalition with target."""
        agenda_distance = abs(self.agenda - target_agenda)
        
        # More likely to coalition with similar agendas
        compatibility = 1.0 - agenda_distance
        
        # Check trust if known
        target_trust = self.trust.get(target_id, 0.5)
        
        return np.random.random() < compatibility * target_trust
    
    def accept_coalition_proposal(self, proposer_id: int,
                                   proposer_agenda: float) -> bool:
        """Decide whether to accept a coalition proposal."""
        agenda_distance = abs(self.agenda - proposer_agenda)
        compatibility = 1.0 - agenda_distance
        
        # Check proposer's coalition history
        proposer_trust = self.trust.get(proposer_id, 0.5)
        
        # Accept if compatible and trusted
        return np.random.random() < compatibility * proposer_trust
    
    def update_trust(self, faction_id: int, cooperation: float) -> None:
        """Update trust level based on cooperation."""
        if faction_id not in self.trust:
            self.trust[faction_id] = 0.5
        
        # Exponential moving average
        self.trust[faction_id] = (
            0.9 * self.trust[faction_id] + 0.1 * cooperation
        )
    
    def coordinate_action(self, coalition_members: List['CoalitionFaction'],
                          model: 'Model') -> Dict[int, str]:
        """
        Coordinate actions among coalition members.
        
        Returns dict mapping faction_id to action.
        """
        if not coalition_members:
            return {}
        
        # Leader coordinates
        if self.id != self.coalition_leader:
            return {}
        
        actions = {}
        
        # Simple coordination: spread out to cover different positions
        position_ids = list(model.positions.keys())
        
        for i, member in enumerate(coalition_members):
            if i < len(position_ids):
                # Assign different positions to each member
                actions[member.id] = f'move_to_{position_ids[i]}'
            else:
                actions[member.id] = 'stay'
        
        return actions
    
    def share_resources(self, coalition_members: List['CoalitionFaction']) -> None:
        """Redistribute resources among coalition members."""
        if not coalition_members:
            return
        
        # Calculate total coalition capital
        total_capital = sum(m.capital for m in coalition_members)
        
        # Redistribute based on target share
        target_per_member = total_capital / len(coalition_members)
        
        for member in coalition_members:
            if member.capital > target_per_member:
                # Give to coalition pool
                member.contributions.append(member.capital - target_per_member)
                member.capital = target_per_member * 0.9  # 10% "tax"
            else:
                # Receive from coalition pool
                member.capital = min(
                    member.capital + (target_per_member - member.capital) * 0.5,
                    target_per_member
                )


class MetaStrategyFaction(StrategicFaction):
    """
    Faction that learns which strategy type works best.
    
    Maintains multiple strategy instances and switches based on performance.
    """
    
    def __init__(self, faction_id: int, agenda: float, capital: float = 1.0):
        super().__init__(faction_id, agenda, capital)
        
        # Strategy instances
        self.strategies = {
            'qlearning': QLearningFaction(faction_id, agenda, capital),
            'adaptive': AdaptiveFaction(faction_id, agenda, capital),
            'random': StrategicFaction(faction_id, agenda, capital),
        }
        
        # Strategy performance tracking
        self.strategy_rewards: Dict[str, List[float]] = {
            'qlearning': [],
            'adaptive': [],
            'random': [],
        }
        
        # Current active strategy
        self.active_strategy = 'qlearning'
        
        # Strategy switching parameters
        self.switch_threshold = 50  # Evaluate every N ticks
        self.last_switch = 0
    
    def step(self, cfg: 'Config', model: 'Model', 
             rng: np.random.Generator) -> None:
        """Execute step using active strategy."""
        # Get action from active strategy
        strategy = self.strategies[self.active_strategy]
        
        if isinstance(strategy, QLearningFaction):
            action = strategy.choose_action(model)
            # Execute action...
        elif isinstance(strategy, AdaptiveFaction):
            strategy.adapt_agenda()
            self.agenda = strategy.agenda
    
    def record_reward(self, reward: float) -> None:
        """Record reward for active strategy."""
        self.strategy_rewards[self.active_strategy].append(reward)
        
        # Check if we should switch strategies
        if len(self.strategy_rewards[self.active_strategy]) >= self.switch_threshold:
            self._evaluate_strategies()
    
    def _evaluate_strategies(self) -> None:
        """Evaluate and potentially switch strategy."""
        avg_rewards = {}
        
        for strategy, rewards in self.strategy_rewards.items():
            if rewards:
                # Weighted average (recent rewards weighted more)
                weights = np.exp(np.linspace(0, 1, len(rewards)))
                avg_rewards[strategy] = np.average(rewards, weights=weights)
        
        # Switch to best performing strategy
        if avg_rewards:
            best_strategy = max(avg_rewards, key=avg_rewards.get)
            
            if best_strategy != self.active_strategy:
                self.active_strategy = best_strategy
                self.last_switch = len(self.strategy_rewards[best_strategy])
        
        # Reset rewards for evaluation
        for strategy in self.strategy_rewards:
            self.strategy_rewards[strategy] = []


# Factory function for creating strategic factions
def create_strategic_faction(faction_type: str, faction_id: int,
                             agenda: float, capital: float = 1.0,
                             **kwargs) -> StrategicFaction:
    """
    Factory function to create strategic factions.
    
    Args:
        faction_type: Type of strategic faction
        faction_id: Unique identifier
        agenda: Initial agenda position
        capital: Initial capital
        **kwargs: Additional arguments for specific types
    
    Returns:
        StrategicFaction instance
    """
    if faction_type == 'qlearning':
        config = kwargs.get('qlr_config', QLearningConfig())
        return QLearningFaction(faction_id, agenda, capital, config)
    elif faction_type == 'adaptive':
        return AdaptiveFaction(faction_id, agenda, capital)
    elif faction_type == 'coalition':
        return CoalitionFaction(faction_id, agenda, capital)
    elif faction_type == 'meta':
        return MetaStrategyFaction(faction_id, agenda, capital)
    else:
        return StrategicFaction(faction_id, agenda, capital)
