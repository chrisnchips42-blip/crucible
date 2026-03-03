"""
CRUCIBLE Behavioral Paradigms Framework

Pluggable behavioral models with genuinely different micro-foundations:
- Rational Choice (expected utility maximization)
- Prospect Theory (reference-dependent, loss-averse)
- Imitative/Cultural Evolution (copy successful neighbors)
- Heuristic-Based (satisficing, elimination-by-aspects)
- Institutional (rule-following, norm compliance)
- Bounded Rational (cognitive constraints)

Each paradigm encapsulates:
- Utility function (how agents evaluate positions)
- Choice model (how they choose movement targets)
- Bidding strategy (how they bid in contests)
- Learning rule (how they update beliefs/strategies)

Author: CRUCIBLE Development Team
Date: 2026-03-02
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import warnings


class BehavioralParadigm(Enum):
    """Available behavioral paradigms."""
    RATIONAL_CHOICE = "rational_choice"
    PROSPECT_THEORY = "prospect_theory"
    IMITATIVE = "imitative"
    HEURISTIC = "heuristic"
    INSTITUTIONAL = "institutional"
    BOUNDED_RATIONAL = "bounded_rational"


@dataclass
class ParadigmParams:
    """Parameters for behavioral paradigms."""
    # Prospect theory parameters
    reference_point: float = 1.0  # Reference capital level
    loss_aversion: float = 2.25  # Losses loom larger than gains
    risk_aversion_gains: float = 0.5  # Concave utility for gains
    risk_seeking_losses: float = 0.5  # Convex utility for losses
    probability_weighting: float = 0.7  # Overweight small probabilities

    # Imitation parameters
    imitation_threshold: float = 0.1  # Performance gap needed to imitate
    conformity_strength: float = 0.5  # Tend to follow majority
    innovation_rate: float = 0.05  # Random exploration

    # Heuristic parameters
    aspiration_level: float = 0.7  # Satisficing threshold
    consideration_set_size: int = 3  # Number of options to consider
    elimination_threshold: float = 0.3  # Criterion for elimination

    # Institutional parameters
    norm_sensitivity: float = 0.8  # Strength of norm compliance
    rule_internalization: float = 0.5  # Degree of rule acceptance
    legitimacy_threshold: float = 0.5  # Minimum legitimacy to comply

    # Bounded rationality parameters
    cognitive_load_limit: int = 7  # Miller's number
    planning_horizon: int = 3  # Steps ahead to plan
    attention_budget: float = 1.0  # Limited attention resource


class BehavioralAgent(ABC):
    """
    Abstract base class for behavioral agents.

    Each paradigm must implement:
    - evaluate_utility: How agents evaluate positions
    - choose_target: How they choose movement targets
    - compute_bid: How they bid in contests
    - update_beliefs: How they learn/adapt
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        self.id = id
        self.agenda = agenda
        self.capital = capital
        self.params = params or ParadigmParams()
        self.position_id: Optional[int] = None

        # State tracking
        self._reference_capital = capital
        self._last_reward: float = 0.0
        self._belief_state: Dict[str, Any] = {}

    @abstractmethod
    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """
        Evaluate utility of a position.

        Args:
            position_value: Intrinsic value of position
            fit: Match between agent agenda and position requirement
            congestion: Number of competitors
            expected_reward: Expected resource yield

        Returns:
            Utility value
        """
        pass

    @abstractmethod
    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """
        Choose target position for movement.

        Args:
            available_positions: List of position dictionaries
            current_position: Current position (if any)
            model: Reference to model for graph, etc.

        Returns:
            Target position ID or None to stay
        """
        pass

    @abstractmethod
    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """
        Compute bid in contest.

        Args:
            base_bid: Default bid from mechanics
            position: Target position
            opponents: List of opponent factions

        Returns:
            Adjusted bid value
        """
        pass

    @abstractmethod
    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """
        Update beliefs based on experience.

        Args:
            outcome: Own outcome dictionary
            observed_outcomes: Observed outcomes of others
        """
        pass


class RationalChoiceAgent(BehavioralAgent):
    """
    Rational choice agent: Expected utility maximizer with perfect information.

    Assumes:
    - Complete information about all positions
    - Consistent preferences
    - Utility maximization
    - No cognitive constraints
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        super().__init__(id, agenda, capital, params)

        # Rational agent parameters
        self.risk_aversion = 0.5  # CRRA coefficient
        self.discount_factor = 0.95

    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """
        Cobb-Douglas utility with risk adjustment.

        U = (position_value^α × fit^β × expected_reward^γ) / congestion^δ
        """
        alpha = 0.3  # Weight on position value
        beta = 0.3   # Weight on fit
        gamma = 0.3  # Weight on expected reward
        delta = 0.3  # Disutility from congestion

        # Avoid division by zero
        congestion_factor = max(congestion, 1)

        utility = (
            (position_value ** alpha) *
            (fit ** beta) *
            (expected_reward ** gamma) /
            (congestion_factor ** delta)
        )

        return utility

    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """Choose position with highest expected utility."""
        if not available_positions:
            return None

        best_position = None
        best_utility = float('-inf')

        for pos in available_positions:
            # Compute expected utility
            fit = 1.0 - abs(self.agenda - pos.get('requirement', 0.5))
            congestion = pos.get('occupant_count', 0)
            expected_reward = pos.get('resource_stock', 0) * pos.get('yield_rate', 0.1)

            utility = self.evaluate_utility(
                position_value=pos.get('value', 1.0),
                fit=fit,
                congestion=congestion,
                expected_reward=expected_reward
            )

            if utility > best_utility:
                best_utility = utility
                best_position = pos.get('id')

        return best_position

    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """
        Optimal bidding strategy.

        Bid = base_bid × (1 + expected_value_adjustment)
        """
        # Compute expected value of winning
        fit = 1.0 - abs(self.agenda - position.get('requirement', 0.5))
        expected_reward = position.get('resource_stock', 0) * position.get('yield_rate', 0.1)

        # Adjust bid based on value
        value_factor = fit * expected_reward
        bid_adjustment = 0.1 * value_factor  # 10% premium for valuable positions

        return base_bid * (1 + bid_adjustment)

    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """Bayesian updating of beliefs (rational learning)."""
        # Update expected rewards based on outcome
        if 'reward' in outcome:
            # Exponential moving average
            alpha = 0.1
            old_expectation = self._belief_state.get('expected_reward', 0.5)
            new_expectation = (1 - alpha) * old_expectation + alpha * outcome['reward']
            self._belief_state['expected_reward'] = new_expectation


class ProspectTheoryAgent(BehavioralAgent):
    """
    Prospect theory agent: Reference-dependent, loss-averse decision maker.

    Key features:
    - Reference point (status quo or aspiration level)
    - Loss aversion (losses hurt more than gains please)
    - Diminishing sensitivity (concave for gains, convex for losses)
    - Probability weighting (overweight small probabilities)
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        super().__init__(id, agenda, capital, params)

        # Set reference point to current capital
        self._reference_capital = self.params.reference_point * capital

    def _value_function(self, x: float) -> float:
        """
        Prospect theory value function.

        v(x) = x^α if x ≥ 0 (gains)
        v(x) = -λ·(-x)^β if x < 0 (losses)

        where λ is loss aversion coefficient
        """
        if x >= 0:
            # Concave for gains (risk aversion)
            return x ** self.params.risk_aversion_gains
        else:
            # Convex for losses (risk seeking) with loss aversion
            return -self.params.loss_aversion * ((-x) ** self.params.risk_seeking_losses)

    def _probability_weight(self, p: float) -> float:
        """
        Probability weighting function.

        w(p) = p^γ / (p^γ + (1-p)^γ)^(1/γ)

        Overweights small probabilities, underweights moderate/large ones.
        """
        gamma = self.params.probability_weighting
        if p == 0 or p == 1:
            return p
        return (p ** gamma) / ((p ** gamma + (1 - p) ** gamma) ** (1 / gamma))

    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """Evaluate utility using prospect theory."""
        # Frame outcomes relative to reference point
        capital_change = expected_reward - self._reference_capital

        # Apply value function
        value = self._value_function(capital_change)

        # Weight by probability of success
        success_prob = fit / (1 + congestion * 0.5)  # Simplified
        weighted_value = value * self._probability_weight(success_prob)

        return weighted_value

    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """Choose target using prospect theory evaluation."""
        if not available_positions:
            return None

        # Reference point: current position's expected reward
        if current_position:
            current_reward = current_position.get('resource_stock', 0) * current_position.get('yield_rate', 0.1)
            self._reference_capital = current_reward

        best_position = None
        best_value = float('-inf')

        for pos in available_positions:
            fit = 1.0 - abs(self.agenda - pos.get('requirement', 0.5))
            congestion = pos.get('occupant_count', 0)
            expected_reward = pos.get('resource_stock', 0) * pos.get('yield_rate', 0.1)

            value = self.evaluate_utility(
                position_value=pos.get('value', 1.0),
                fit=fit,
                congestion=congestion,
                expected_reward=expected_reward
            )

            # Loss aversion makes agents reluctant to leave status quo
            if current_position and pos.get('id') != current_position.get('id'):
                value *= 0.9  # 10% status quo bias

            if value > best_value:
                best_value = value
                best_position = pos.get('id')

        return best_position

    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """Bid with loss aversion."""
        # Frame contest as potential loss
        fit = 1.0 - abs(self.agenda - position.get('requirement', 0.5))
        win_probability = fit / (fit + sum(1 - o.get('fit', 0.5) for o in opponents))

        # Loss aversion makes agents bid more aggressively to avoid losses
        if win_probability < 0.5:
            # Facing potential loss → risk seeking
            bid_multiplier = 1.0 + self.params.loss_aversion * (0.5 - win_probability)
        else:
            # Facing potential gain → risk averse
            bid_multiplier = 1.0 + 0.1 * win_probability

        return base_bid * bid_multiplier

    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """Update reference point based on experience."""
        # Adapt reference point toward experienced outcomes
        if 'reward' in outcome:
            alpha = 0.05  # Slow adaptation
            self._reference_capital = (
                (1 - alpha) * self._reference_capital +
                alpha * outcome['reward']
            )


class ImitativeAgent(BehavioralAgent):
    """
    Imitative agent: Learns by copying successful others.

    Key features:
    - Social learning from observed outcomes
    - Copy successful strategies (proportional to success)
    - Conformity bias (follow majority)
    - Occasional innovation (random exploration)
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        super().__init__(id, agenda, capital, params)

        # Track observed strategies
        self._observed_strategies: Dict[int, Dict[str, Any]] = {}
        self._success_history: List[float] = []

    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """Simple utility for imitative agent."""
        # Imitative agents use simple heuristics
        return fit * expected_reward / max(congestion, 1)

    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """Choose target by imitating successful agents."""
        if not available_positions:
            return None

        # Innovation: random exploration
        if np.random.random() < self.params.innovation_rate:
            return np.random.choice([p.get('id') for p in available_positions])

        # Conformity: follow majority
        if self.params.conformity_strength > 0:
            # Count positions of other agents (simplified)
            position_counts = {}
            for pos in available_positions:
                pos_id = pos.get('id')
                count = pos.get('occupant_count', 0)
                position_counts[pos_id] = count

            if position_counts:
                majority_position = max(position_counts, key=position_counts.get)
                if np.random.random() < self.params.conformity_strength:
                    return majority_position

        # Copy successful agent's position (if observed)
        if self._observed_strategies:
            # Find most successful observed agent
            best_agent = max(
                self._observed_strategies.items(),
                key=lambda x: x[1].get('cumulative_reward', 0)
            )
            best_pos = best_agent[1].get('position_id')

            if best_pos and any(p.get('id') == best_pos for p in available_positions):
                return best_pos

        # Default: choose best fit
        best_position = None
        best_fit = -1

        for pos in available_positions:
            fit = 1.0 - abs(self.agenda - pos.get('requirement', 0.5))
            if fit > best_fit:
                best_fit = fit
                best_position = pos.get('id')

        return best_position

    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """Bid by imitating successful opponents."""
        # If observed successful opponents, imitate their bidding
        for opp in opponents:
            if opp.get('cumulative_reward', 0) > self._last_reward:
                # Copy opponent's bid adjustment (simplified)
                return base_bid * opp.get('bid_multiplier', 1.0)

        return base_bid

    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """Learn from observed outcomes."""
        # Store own outcome
        self._success_history.append(outcome.get('reward', 0))

        # Observe and store others' outcomes
        for obs in observed_outcomes:
            agent_id = obs.get('agent_id')
            if agent_id:
                self._observed_strategies[agent_id] = {
                    'position_id': obs.get('position_id'),
                    'cumulative_reward': obs.get('cumulative_reward', 0),
                    'strategy': obs.get('strategy', 'unknown'),
                    'last_updated': len(self._success_history),
                }


class HeuristicAgent(BehavioralAgent):
    """
    Heuristic agent: Uses simple decision rules and satisficing.

    Key features:
    - Satisficing (choose first acceptable option)
    - Elimination-by-aspects (filter by most important criteria)
    - Limited consideration set
    - Fast and frugal heuristics
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        super().__init__(id, agenda, capital, params)

        # Aspiration level for satisficing
        self._aspiration_level = self.params.aspiration_level

    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """Simple evaluation for heuristic agent."""
        return fit * 0.5 + expected_reward * 0.5

    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """Choose target using elimination-by-aspects heuristic."""
        if not available_positions:
            return None

        # Step 1: Filter by aspiration level (satisficing)
        acceptable = []
        for pos in available_positions:
            fit = 1.0 - abs(self.agenda - pos.get('requirement', 0.5))
            expected_reward = pos.get('resource_stock', 0) * pos.get('yield_rate', 0.1)

            score = fit * 0.5 + expected_reward * 0.5
            if score >= self._aspiration_level:
                acceptable.append((pos, score))

        # If no acceptable options, lower aspiration
        if not acceptable:
            self._aspiration_level *= 0.9
            # Retry with lower aspiration
            for pos in available_positions:
                fit = 1.0 - abs(self.agenda - pos.get('requirement', 0.5))
                acceptable.append((pos, fit))

        # Step 2: Consider only top N options (limited consideration set)
        acceptable.sort(key=lambda x: x[1], reverse=True)
        consideration_set = acceptable[:self.params.consideration_set_size]

        # Step 3: Choose from consideration set (simplified)
        if consideration_set:
            # Pick highest scoring option
            return consideration_set[0][0].get('id')

        return None

    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """Simple heuristic bidding."""
        # Rule of thumb: bid more if fit is high
        fit = 1.0 - abs(self.agenda - position.get('requirement', 0.5))

        if fit > self.params.aspiration_level:
            # High fit → bid aggressively
            return base_bid * 1.2
        elif fit < 0.3:
            # Low fit → bid conservatively
            return base_bid * 0.8

        return base_bid

    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """Adjust aspiration level based on experience."""
        if outcome.get('reward', 0) > self._aspiration_level:
            # Success → raise aspiration
            self._aspiration_level = min(1.0, self._aspiration_level * 1.05)
        else:
            # Failure → lower aspiration
            self._aspiration_level = max(0.1, self._aspiration_level * 0.95)


class InstitutionalAgent(BehavioralAgent):
    """
    Institutional agent: Follows rules and norms.

    Key features:
    - Norm compliance (follow social rules)
    - Rule internalization (accept rules as valid)
    - Legitimacy sensitivity (comply with legitimate authorities)
    - Conditional cooperation (cooperate if others do)
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        super().__init__(id, agenda, capital, params)

        # Track norms and rules
        self._internalized_norms: Dict[str, float] = {}
        self._perceived_legitimacy: float = 0.5

    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """Utility with norm compliance."""
        # Base utility
        base_utility = fit * expected_reward / max(congestion, 1)

        # Norm compliance bonus/penalty
        norm_compliance = self._internalized_norms.get('fair_competition', 0.5)
        norm_adjustment = 1.0 + self.params.norm_sensitivity * (norm_compliance - 0.5)

        return base_utility * norm_adjustment

    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """Choose target following institutional rules."""
        if not available_positions:
            return None

        # Check legitimacy threshold
        if self._perceived_legitimacy < self.params.legitimacy_threshold:
            # Low legitimacy → may violate norms (random choice)
            if np.random.random() < 0.3:
                return np.random.choice([p.get('id') for p in available_positions])

        # Follow institutional rules:
        # 1. Prefer positions with clear requirements (transparency norm)
        # 2. Avoid overcrowded positions (fairness norm)
        # 3. Respect incumbency (stability norm)

        best_position = None
        best_score = -1

        for pos in available_positions:
            score = 0

            # Transparency: clear requirements
            if 'requirement' in pos:
                score += 0.3

            # Fairness: avoid overcrowding
            congestion = pos.get('occupant_count', 0)
            if congestion < 2:
                score += 0.3

            # Stability: respect incumbents
            if current_position and pos.get('id') == current_position.get('id'):
                score += 0.4 * self.params.rule_internalization

            if score > best_score:
                best_score = score
                best_position = pos.get('id')

        return best_position

    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """Bid following institutional norms."""
        # Norm: fair competition (no excessive bidding)
        fair_bid_limit = base_bid * 1.5  # 50% premium max

        if self.params.rule_internalization > 0.7:
            # Strong rule internalization →严格遵守 limits
            return min(base_bid, fair_bid_limit)
        elif self.params.rule_internalization > 0.4:
            # Moderate internalization → occasional violations
            if np.random.random() < self.params.norm_sensitivity:
                return min(base_bid * 1.2, fair_bid_limit)

        # Low internalization → may exceed limits
        return base_bid * 1.3

    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """Update norms and legitimacy perceptions."""
        # Update legitimacy based on outcomes
        if outcome.get('fair', True):
            # Fair outcome → legitimacy increases
            self._perceived_legitimacy = min(1.0, self._perceived_legitimacy + 0.02)
        else:
            # Unfair outcome → legitimacy decreases
            self._perceived_legitimacy = max(0.0, self._perceived_legitimacy - 0.05)

        # Update internalized norms based on observations
        for obs in observed_outcomes:
            if obs.get('norm_compliance', 0.5) > 0.5:
                # Observe norm-compliant behavior → strengthen norms
                norm = obs.get('norm', 'fair_competition')
                self._internalized_norms[norm] = min(1.0, self._internalized_norms.get(norm, 0.5) + 0.05)


class BoundedRationalAgent(BehavioralAgent):
    """
    Bounded rational agent: Cognitive constraints on decision-making.

    Key features:
    - Limited working memory (Miller's number: 7±2)
    - Finite planning horizon
    - Attention budget constraints
    - Simplified mental models
    """

    def __init__(self, id: int, agenda: float, capital: float = 1.0,
                 params: Optional[ParadigmParams] = None):
        super().__init__(id, agenda, capital, params)

        # Working memory for position attributes
        self._working_memory: Dict[str, Any] = {}
        self._attention_remaining = self.params.attention_budget

    def evaluate_utility(self, position_value: float, fit: float,
                         congestion: int, expected_reward: float) -> float:
        """Simplified utility due to cognitive constraints."""
        # Bounded agent uses simplified evaluation
        # Only considers 2-3 attributes due to cognitive load

        # Check cognitive load
        n_attributes = sum([
            position_value > 0,
            fit > 0,
            expected_reward > 0
        ])

        if n_attributes > self.params.cognitive_load_limit:
            # Too complex → use heuristic
            return fit * 0.7  # Focus on most important attribute

        # Normal evaluation (simplified)
        return (
            position_value * 0.3 +
            fit * 0.4 +
            expected_reward * 0.3
        ) / max(congestion, 1)

    def choose_target(self, available_positions: List[Dict],
                      current_position: Optional[Dict],
                      model) -> Optional[int]:
        """Choose target with limited attention and planning."""
        if not available_positions:
            return None

        # Limit consideration set due to attention budget
        n_to_consider = min(
            len(available_positions),
            self.params.cognitive_load_limit
        )

        # Sample positions (random due to limited attention)
        if len(available_positions) > n_to_consider:
            considered = np.random.choice(
                available_positions,
                n_to_consider,
                replace=False
            ).tolist()
        else:
            considered = available_positions

        # Simple planning: evaluate immediate reward only
        # (finite planning horizon = 1)
        best_position = None
        best_value = -1

        for pos in considered:
            fit = 1.0 - abs(self.agenda - pos.get('requirement', 0.5))
            value = self.evaluate_utility(
                position_value=1.0,
                fit=fit,
                congestion=pos.get('occupant_count', 0),
                expected_reward=pos.get('resource_stock', 0) * pos.get('yield_rate', 0.1)
            )

            if value > best_value:
                best_value = value
                best_position = pos.get('id')

        return best_position

    def compute_bid(self, base_bid: float, position: Dict,
                    opponents: List[Dict]) -> float:
        """Simple bidding due to cognitive constraints."""
        # Use simple rule of thumb
        fit = 1.0 - abs(self.agenda - position.get('requirement', 0.5))

        # Anchor on base_bid, adjust by fit
        bid = base_bid * (0.5 + 0.5 * fit)

        return bid

    def update_beliefs(self, outcome: Dict[str, Any],
                       observed_outcomes: List[Dict]) -> None:
        """Limited belief updating due to memory constraints."""
        # Only store most recent outcome (limited memory)
        self._working_memory = {
            'last_reward': outcome.get('reward', 0),
            'last_position': outcome.get('position_id'),
            'last_fit': outcome.get('fit', 0),
        }

        # Forget older observations
        pass


# Behavioral Paradigm Registry

class ParadigmRegistry:
    """
    Registry for behavioral paradigms.

    Allows users to mix and match paradigms in a population.
    """

    _registry: Dict[BehavioralParadigm, type] = {
        BehavioralParadigm.RATIONAL_CHOICE: RationalChoiceAgent,
        BehavioralParadigm.PROSPECT_THEORY: ProspectTheoryAgent,
        BehavioralParadigm.IMITATIVE: ImitativeAgent,
        BehavioralParadigm.HEURISTIC: HeuristicAgent,
        BehavioralParadigm.INSTITUTIONAL: InstitutionalAgent,
        BehavioralParadigm.BOUNDED_RATIONAL: BoundedRationalAgent,
    }

    @classmethod
    def register(cls, paradigm: BehavioralParadigm, agent_class: type) -> None:
        """Register a new behavioral paradigm."""
        cls._registry[paradigm] = agent_class

    @classmethod
    def get_agent_class(cls, paradigm: BehavioralParadigm) -> type:
        """Get agent class for a paradigm."""
        if paradigm not in cls._registry:
            raise ValueError(f"Unknown paradigm: {paradigm}")
        return cls._registry[paradigm]

    @classmethod
    def create_agent(cls, paradigm: BehavioralParadigm,
                     id: int, agenda: float, capital: float = 1.0,
                     params: Optional[ParadigmParams] = None) -> BehavioralAgent:
        """Create agent instance for specified paradigm."""
        agent_class = cls.get_agent_class(paradigm)
        return agent_class(id, agenda, capital, params)


def create_heterogeneous_population(paradigm_distribution: Dict[BehavioralParadigm, float],
                                    n_agents: int,
                                    agenda_generator: Callable = None,
                                    capital_generator: Callable = None,
                                    params_per_paradigm: Optional[Dict[BehavioralParadigm, ParadigmParams]] = None) -> List[BehavioralAgent]:
    """
    Create heterogeneous population with multiple paradigms.

    Args:
        paradigm_distribution: Dict mapping paradigm to fraction of population
        n_agents: Total number of agents
        agenda_generator: Function to generate agenda values
        capital_generator: Function to generate capital values
        params_per_paradigm: Optional params dict per paradigm

    Returns:
        List of agents with mixed paradigms
    """
    agents = []

    # Default generators
    if agenda_generator is None:
        agenda_generator = lambda: np.random.uniform(0, 1)
    if capital_generator is None:
        capital_generator = lambda: np.random.uniform(0.5, 1.5)

    # Create agents according to distribution
    for paradigm, fraction in paradigm_distribution.items():
        n_paradigm = int(n_agents * fraction)

        params = None
        if params_per_paradigm and paradigm in params_per_paradigm:
            params = params_per_paradigm[paradigm]

        for i in range(n_paradigm):
            agent = ParadigmRegistry.create_agent(
                paradigm=paradigm,
                id=len(agents),
                agenda=agenda_generator(),
                capital=capital_generator(),
                params=params
            )
            agents.append(agent)

    return agents
