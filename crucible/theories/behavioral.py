"""
Behavioral Theory - Cognitive Biases in Decision Making

Extends CRUCIBLE with behavioral economics concepts:
- Loss aversion: losses hurt more than equivalent gains
- Anchoring: initial values bias subsequent judgments
- Risk attitudes: risk-seeking in losses, risk-averse in gains
- Herding: tendency to follow crowd behavior
- Overconfidence: overestimating own capabilities

Key Parameters:
- BEHAVIORAL_LOSS_AVERSION: Loss aversion coefficient (λ > 1 means losses hurt more)
- BEHAVIORAL_ANCHOR_STRENGTH: How strongly agents anchor to initial values
- BEHAVIORAL_HERDING_TENDENCY: Probability of following crowd
- BEHAVIORAL_OVERCONFIDENCE: Bid inflation factor
- BEHAVIORAL_RISK_ATTITUDE: Risk preference (-1=risk-averse, 0=neutral, 1=risk-seeking)
"""

from typing import Dict, Any, Optional, TYPE_CHECKING
import numpy as np

from crucible.theories.base import TheoryPlugin

if TYPE_CHECKING:
    from crucible.core.entities import Faction, Position
    from crucible.core.model import Model


class BehavioralTheory(TheoryPlugin):
    """
    Behavioral economics theory.
    
    Factions exhibit cognitive biases that systematically
    deviate from rational decision-making:
    
    - Loss aversion: Losses weighted ~2x more than gains
    - Anchoring: Initial requirements bias perception
    - Herding: Follow successful factions
    - Overconfidence: Overestimate winning chances
    - Status quo bias: Prefer current position
    """

    @property
    def name(self) -> str:
        return "behavioral"

    @property
    def display_name(self) -> str:
        return "Behavioral Economics"

    @property
    def description(self) -> str:
        return "Cognitive biases affecting faction decision-making"

    @property
    def config_schema(self) -> Dict[str, Any]:
        return {
            "BEHAVIORAL_LOSS_AVERSION": {
                "type": "float",
                "default": 2.0,
                "min": 1.0,
                "max": 5.0,
                "description": "Loss aversion coefficient (λ). λ=2 means losses hurt 2x more"
            },
            "BEHAVIORAL_ANCHOR_STRENGTH": {
                "type": "float",
                "default": 0.3,
                "min": 0,
                "max": 1,
                "description": "Strength of anchoring to initial requirement perception"
            },
            "BEHAVIORAL_HERDING_TENDENCY": {
                "type": "float",
                "default": 0.2,
                "min": 0,
                "max": 1,
                "description": "Probability of following crowd movement"
            },
            "BEHAVIORAL_OVERCONFIDENCE": {
                "type": "float",
                "default": 1.2,
                "min": 1.0,
                "max": 3.0,
                "description": "Bid inflation due to overconfidence"
            },
            "BEHAVIORAL_STATUS_QUO_BIAS": {
                "type": "float",
                "default": 0.15,
                "min": 0,
                "max": 0.5,
                "description": "Additional stay probability from status quo bias"
            },
            "BEHAVIORAL_RECENCY_WEIGHT": {
                "type": "float",
                "default": 0.4,
                "min": 0,
                "max": 1,
                "description": "Weight on recent outcomes vs. historical average"
            },
        }

    @property
    def default_config(self) -> Dict[str, Any]:
        return {
            "BEHAVIORAL_LOSS_AVERSION": 2.0,
            "BEHAVIORAL_ANCHOR_STRENGTH": 0.3,
            "BEHAVIORAL_HERDING_TENDENCY": 0.2,
            "BEHAVIORAL_OVERCONFIDENCE": 1.2,
            "BEHAVIORAL_STATUS_QUO_BIAS": 0.15,
            "BEHAVIORAL_RECENCY_WEIGHT": 0.4,
        }

    def __init__(self):
        self._anchors: Dict[int, float] = {}  # Faction ID -> anchored requirement
        self._reference_points: Dict[int, float] = {}  # Reference capital level
        self._recent_outcomes: Dict[int, list] = {}  # Recent contest outcomes
        self._herd_target: Optional[int] = None  # Faction being followed

    def activate(self, model: Optional['Model']) -> None:
        """Reset theory state on activation."""
        self._anchors = {}
        self._reference_points = {}
        self._recent_outcomes = {}
        self._herd_target = None

    def initialize_faction(self, faction: 'Faction', model: 'Model', 
                           rng: np.random.Generator) -> None:
        """Initialize behavioral parameters for faction."""
        # Set anchor at initial perceived requirement
        if faction.position_id is not None:
            pos = model.positions[faction.position_id]
            self._anchors[faction.id] = pos.requirement
        else:
            self._anchors[faction.id] = faction.agenda
        
        # Reference point is initial capital (prospect theory)
        self._reference_points[faction.id] = faction.capital
        
        # Initialize outcome history
        self._recent_outcomes[faction.id] = []

    def on_movement(self, faction: 'Faction', model: 'Model',
                    rng: np.random.Generator) -> Optional[int]:
        """
        Apply behavioral biases to movement decisions.
        
        - Status quo bias: prefer staying put
        - Herding: follow successful factions
        - Anchoring: prefer positions near anchored requirement
        """
        cfg = model.cfg
        
        # Status quo bias: increased stay probability
        status_quo_bias = getattr(cfg, 'BEHAVIORAL_STATUS_QUO_BIAS',
                                   self.default_config['BEHAVIORAL_STATUS_QUO_BIAS'])
        
        if faction.position_id is not None:
            # Check if we should stay due to status quo bias
            if rng.random() < status_quo_bias:
                return None  # Stay put
        
        # Herding: follow the most successful faction
        herding_tendency = getattr(cfg, 'BEHAVIORAL_HERDING_TENDENCY',
                                    self.default_config['BEHAVIORAL_HERDING_TENDENCY'])
        
        if rng.random() < herding_tendency:
            # Find most successful active faction
            active = [f for f in model.factions.values() 
                     if not f.is_extinct and f.id != faction.id]
            if active:
                # Follow faction with highest capital
                herd_leader = max(active, key=lambda f: f.capital)
                self._herd_target = herd_leader.id
                
                if herd_leader.position_id is not None:
                    # Move toward herd leader's position
                    if faction.position_id != herd_leader.position_id:
                        neighbors = list(model.graph.neighbors(faction.position_id)) if faction.position_id else []
                        if herd_leader.position_id in neighbors:
                            return herd_leader.position_id
        
        # Anchoring bias: prefer positions near anchor
        anchor_strength = getattr(cfg, 'BEHAVIORAL_ANCHOR_STRENGTH',
                                   self.default_config['BEHAVIORAL_ANCHOR_STRENGTH'])
        
        if anchor_strength > 0 and faction.position_id is not None:
            anchor = self._anchors.get(faction.id, faction.agenda)
            
            # Get candidate positions
            candidates = [faction.position_id]
            candidates.extend(model.graph.neighbors(faction.position_id))
            
            # Score by distance from anchor
            best_pos = None
            best_score = -1
            
            for pos_id in candidates:
                pos = model.positions[pos_id]
                if pos.is_failed:
                    continue
                
                # Anchored fit (biased perception)
                anchored_fit = 1.0 - abs(anchor - pos.requirement)
                
                # Blend anchored fit with true fit
                true_fit = 1.0 - abs(faction.agenda - pos.requirement)
                score = anchor_strength * anchored_fit + (1 - anchor_strength) * true_fit
                
                if score > best_score:
                    best_score = score
                    best_pos = pos_id
            
            return best_pos
        
        return None  # Use standard movement

    def on_bid_calculation(self, faction: 'Faction', fit: float, base_bid: float,
                           model: 'Model', rng: np.random.Generator) -> float:
        """
        Apply behavioral biases to bidding.
        
        - Overconfidence: inflate bids
        - Loss aversion: bid more aggressively after losses
        - Reference dependence: bid based on gains/losses from reference
        """
        cfg = model.cfg
        
        # Overconfidence: inflate bid
        overconfidence = getattr(cfg, 'BEHAVIORAL_OVERCONFIDENCE',
                                  self.default_config['BEHAVIORAL_OVERCONFIDENCE'])
        bid = base_bid * overconfidence
        
        # Loss aversion: more aggressive after losses
        loss_aversion = getattr(cfg, 'BEHAVIORAL_LOSS_AVERSION',
                                 self.default_config['BEHAVIORAL_LOSS_AVERSION'])
        
        reference = self._reference_points.get(faction.id, faction.capital)
        relative_position = (faction.capital - reference) / max(1, reference)
        
        if relative_position < 0:
            # Below reference point: loss domain, risk-seeking
            # Bid more aggressively to recover losses
            loss_multiplier = 1 + (abs(relative_position) * (loss_aversion - 1))
            bid *= loss_multiplier
        else:
            # Above reference point: gain domain, risk-averse
            # Bid more conservatively to protect gains
            gain_multiplier = 1 - (relative_position * 0.2)  # Mild risk aversion
            bid *= max(0.8, gain_multiplier)
        
        # Recent outcomes affect confidence
        outcomes = self._recent_outcomes.get(faction.id, [])
        if outcomes:
            recency_weight = getattr(cfg, 'BEHAVIORAL_RECENCY_WEIGHT',
                                      self.default_config['BEHAVIORAL_RECENCY_WEIGHT'])
            # Weight recent outcomes more heavily
            recent_win_rate = np.mean(outcomes[-5:]) if len(outcomes) >= 5 else np.mean(outcomes)
            
            if recent_win_rate > 0.6:
                # Winning streak: overconfident
                bid *= (1 + recency_weight * 0.3)
            elif recent_win_rate < 0.4:
                # Losing streak: discouraged
                bid *= (1 - recency_weight * 0.2)
        
        return bid

    def on_contest_result(self, winner: 'Faction', loser: 'Faction',
                          position: 'Position', result: Any,
                          model: 'Model', rng: np.random.Generator) -> None:
        """
        Update behavioral state after contest.
        
        - Record outcomes for recency effects
        - Update reference points (adaptive expectations)
        """
        cfg = model.cfg
        
        # Record outcomes (1 = win, 0 = loss)
        winner_outcome = 1 if winner.id == result.winner_id else 0
        loser_outcome = 0 if loser.id == result.winner_id else 1
        
        if winner.id in self._recent_outcomes:
            self._recent_outcomes[winner.id].append(winner_outcome)
            # Keep only recent history
            self._recent_outcomes[winner.id] = self._recent_outcomes[winner.id][-20:]
        
        if loser.id in self._recent_outcomes:
            self._recent_outcomes[loser.id].append(loser_outcome)
            self._recent_outcomes[loser.id] = self._recent_outcomes[loser.id][-20:]
        
        # Update reference points (partial adaptation)
        recency_weight = getattr(cfg, 'BEHAVIORAL_RECENCY_WEIGHT',
                                  self.default_config['BEHAVIORAL_RECENCY_WEIGHT'])
        
        for faction in [winner, loser]:
            old_ref = self._reference_points.get(faction.id, faction.capital)
            # Reference point adapts toward current capital
            new_ref = (1 - recency_weight) * old_ref + recency_weight * faction.capital
            self._reference_points[faction.id] = new_ref

    def on_contagion(self, influencer: 'Faction', target: 'Faction',
                     model: 'Model', rng: np.random.Generator) -> Optional[bool]:
        """
        Apply behavioral biases to contagion/imitation.
        
        - Success bias: more likely to imitate successful factions
        - Similarity bias: prefer imitating similar factions
        """
        cfg = model.cfg
        
        # Success bias: check if influencer is successful
        influencer_success = influencer.capital / max(1, target.capital)
        
        if influencer_success < 0.5:
            # Influencer much poorer: resist imitation
            return False
        
        # Herding: if target is following herd, more likely to imitate herd target
        if self._herd_target == influencer.id:
            return True
        
        return None  # Use standard contagion

    def get_metrics(self, model: 'Model') -> Dict[str, float]:
        """Return behavioral-specific metrics."""
        active = [f for f in model.factions.values() if not f.is_extinct]
        if not active:
            return {}
        
        # Calculate average deviation from reference points
        ref_deviations = [
            abs(f.capital - self._reference_points.get(f.id, f.capital))
            for f in active
        ]
        
        # Herding measure: variance in positions
        position_counts = {}
        for f in active:
            if f.position_id is not None:
                position_counts[f.position_id] = position_counts.get(f.position_id, 0) + 1
        
        herding_index = max(position_counts.values()) / len(active) if position_counts else 0
        
        return {
            'avg_reference_deviation': float(np.mean(ref_deviations)),
            'herding_index': herding_index,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize theory state."""
        return {
            **super().to_dict(),
            'anchors': self._anchors,
            'reference_points': self._reference_points,
            'recent_outcomes': self._recent_outcomes,
            'herd_target': self._herd_target,
        }

    def from_dict(self, data: Dict[str, Any]) -> None:
        """Restore theory state."""
        if 'anchors' in data:
            self._anchors = data['anchors']
        if 'reference_points' in data:
            self._reference_points = data['reference_points']
        if 'recent_outcomes' in data:
            self._recent_outcomes = data['recent_outcomes']
        if 'herd_target' in data:
            self._herd_target = data['herd_target']
