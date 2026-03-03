"""
CRUCIBLE Contest and Contagion Mechanics - Improved
With protocols for dependency injection and explicit state management.

Performance optimizations:
- Optional JIT acceleration for bid and contagion calculations
- Auto-detects Numba availability, falls back to pure Python
"""

import numpy as np
from typing import Optional, List, Tuple, TYPE_CHECKING, Protocol
from dataclasses import dataclass

# Import JIT helpers with fallback
try:
    from ..utils.jit_helpers import (
        jit_bid_calculation, jit_contagion_check,
        is_jit_available, get_bid_function, get_contagion_function
    )
    JIT_AVAILABLE = is_jit_available()
except ImportError:
    JIT_AVAILABLE = False
    jit_bid_calculation = None
    jit_contagion_check = None

if TYPE_CHECKING:
    from ..config.config import Config
    from .entities import Faction, Position


@dataclass
class ContestResult:
    """Result of a contest between factions."""
    winner_id: Optional[int]
    loser_id: Optional[int]
    position_id: int
    winner_bid: float
    loser_bid: float
    was_challenger: bool


# Protocol for Model dependency (breaks circular import)
class ModelProtocol(Protocol):
    """Protocol defining the Model interface needed by mechanics."""
    tick: int
    
    def record_outcome(self, faction_id: int, outcome: float) -> None:
        """Record contest outcome."""
        ...
    
    @property
    def system_legitimacy(self) -> float:
        """Get system legitimacy."""
        ...
    
    @system_legitimacy.setter
    def system_legitimacy(self, value: float) -> None:
        """Set system legitimacy."""
        ...


class Contest:
    """
    Contest resolution mechanism.

    Uses dependency injection via Protocol to avoid circular dependencies.
    
    Performance optimizations:
    - Optional JIT acceleration for bid calculations
    - Auto-detects Numba availability, falls back to pure Python
    """

    def __init__(self, cfg: 'Config', rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        # Get appropriate bid function (JIT or pure Python)
        self._bid_fn = get_bid_function() if JIT_AVAILABLE else self._py_bid

    def resolve(self, challenger: 'Faction', defender: 'Faction',
                position: 'Position', model: ModelProtocol) -> ContestResult:
        """
        Resolve a contest between challenger and defender.
        
        Returns ContestResult with winner and loser information.
        """
        # Calculate fit for each faction
        challenger_fit = 1.0 - abs(challenger.agenda - position.requirement)
        challenger_fit = max(0, challenger_fit)

        defender_fit = 1.0 - abs(defender.agenda - position.requirement)
        defender_fit = max(0, defender_fit)

        # Calculate bid scores
        challenger_bid = self._calculate_bid(challenger, challenger_fit, model)
        defender_bid = self._calculate_bid(defender, defender_fit, model)

        # Determine winner
        was_challenger = challenger_bid > defender_bid

        if was_challenger:
            winner, loser = challenger, defender
        else:
            winner, loser = defender, challenger

        # Apply costs via event-emitting methods
        winner.modify_capital(-winner.capital * self.cfg.WIN_COST, "contest_win", model.tick)
        loser.modify_capital(-loser.capital * self.cfg.LOSE_COST, "contest_loss", model.tick)

        # Update records
        winner.total_wins += 1
        loser.total_losses += 1

        # Update social capital
        winner.social_capital = np.clip(
            winner.social_capital + self.cfg.SOCIAL_CAPITAL_WIN_BONUS, 0, 1
        )
        loser.social_capital = np.clip(
            loser.social_capital - self.cfg.SOCIAL_CAPITAL_LOSS_PENALTY, 0, 1
        )

        # Record outcomes in memory
        winner.record_outcome(1.0, model.tick)
        loser.record_outcome(0.0, model.tick)

        # Update system legitimacy
        self._update_legitimacy(winner, loser, model)

        # Transfer position if challenger won
        if was_challenger:
            winner.position_id = position.id
            position.remove_occupant(loser.id, model.tick)
            position.add_occupant(winner.id, model.tick)
            loser.position_id = None

        return ContestResult(
            winner_id=winner.id,
            loser_id=loser.id,
            position_id=position.id,
            winner_bid=challenger_bid if was_challenger else defender_bid,
            loser_bid=defender_bid if was_challenger else challenger_bid,
            was_challenger=was_challenger
        )

    def _calculate_bid(self, faction: 'Faction', fit: float,
                       model: ModelProtocol) -> float:
        """Calculate bid score with social capital and visibility adjustments."""
        # Use JIT-accelerated bid calculation if available
        if JIT_AVAILABLE:
            # Map bid formula to integer code
            formula_map = {"multiplicative": 0, "additive": 1, "ratio": 2}
            bid_formula = formula_map.get(self.cfg.BID_FORMULA, 0)
            
            return jit_bid_calculation(
                capital=faction.capital,
                fit=fit,
                alpha=self.cfg.ALPHA,
                capital_visibility=self.cfg.CAPITAL_VISIBILITY,
                social_capital=faction.social_capital,
                social_capital_weight=self.cfg.SOCIAL_CAPITAL_WEIGHT,
                bid_formula=bid_formula,
                rng_value=self.rng.normal(0, 1) if self.cfg.CAPITAL_VISIBILITY < 1.0 else 0.0
            )
        else:
            return self._py_bid(faction, fit, model)
    
    def _py_bid(self, faction: 'Faction', fit: float, model: ModelProtocol) -> float:
        """Pure Python bid calculation fallback."""
        # Normalize capital to prevent runaway inflation
        normalized_capital = faction.capital / (faction.capital + 1)

        # Apply capital visibility (imperfect information)
        if self.cfg.CAPITAL_VISIBILITY < 1.0:
            visibility_noise = (1 - self.cfg.CAPITAL_VISIBILITY) * 0.2
            perceived_capital = normalized_capital * (
                1 + self.rng.normal(0, visibility_noise)
            )
            perceived_capital = np.clip(perceived_capital, 0, 1)
        else:
            perceived_capital = normalized_capital

        # Base bid from capital and fit
        if self.cfg.BID_FORMULA == "multiplicative":
            base_bid = (perceived_capital ** (1 - self.cfg.ALPHA)) * (fit ** self.cfg.ALPHA)
        elif self.cfg.BID_FORMULA == "additive":
            base_bid = (1 - self.cfg.ALPHA) * perceived_capital + self.cfg.ALPHA * fit
        elif self.cfg.BID_FORMULA == "ratio":
            # FIX: Add epsilon floor to prevent division by near-zero (MATHEMATICAL_AUDIT 2026-03-02)
            fit_safe = max(fit, 1e-10)
            if fit <= 0:
                base_bid = perceived_capital * 0.001
            else:
                base_bid = (perceived_capital ** (1 - self.cfg.ALPHA)) / (fit_safe ** (-self.cfg.ALPHA))
        else:
            base_bid = perceived_capital

        # Add social capital component
        if self.cfg.SOCIAL_CAPITAL_WEIGHT > 0:
            social_bonus = faction.social_capital * self.cfg.SOCIAL_CAPITAL_WEIGHT
            base_bid *= (1 + social_bonus)

        return base_bid

    def _update_legitimacy(self, winner: 'Faction', loser: 'Faction',
                           model: ModelProtocol) -> None:
        """
        Update system legitimacy based on contest outcome.
        
        Now uses explicit Model attribute instead of dynamic attribute.
        """
        # Calculate fit differential
        fit_factor = 2 * (winner.fit_history[-1] if winner.fit_history else 0.5) - 1
        legitimacy_change = self.cfg.LEGITIMACY_SENSITIVITY * fit_factor

        # Update with mean reversion toward baseline
        old_legitimacy = model.system_legitimacy
        new_legitimacy = (
            (1 - self.cfg.LEGITIMACY_SENSITIVITY) * old_legitimacy +
            self.cfg.LEGITIMACY_SENSITIVITY * self.cfg.SYSTEM_LEGITIMACY +
            legitimacy_change
        )
        model.system_legitimacy = np.clip(new_legitimacy, 0, 1)

    def select_defender(self, position: 'Position', model: ModelProtocol) -> Optional['Faction']:
        """Select which occupant to challenge based on configuration."""
        if not position.occupants:
            return None

        occupants = [model.factions[fid] for fid in position.occupants
                     if not model.factions[fid].is_extinct]

        if not occupants:
            return None

        if self.cfg.CONTEST_SELECTION == "weakest":
            return min(occupants, key=lambda f: f.capital)
        elif self.cfg.CONTEST_SELECTION == "random":
            return self.rng.choice(occupants)
        elif self.cfg.CONTEST_SELECTION == "fittest":
            fit_values = [1.0 - abs(f.agenda - position.requirement) for f in occupants]
            return occupants[np.argmin(fit_values)]
        else:
            return min(occupants, key=lambda f: f.capital)


class Contagion:
    """
    Bounded-confidence contagion mechanism.

    Uses dependency injection to avoid circular dependencies.
    
    Performance optimizations:
    - Optional JIT acceleration for contagion checks
    - Auto-detects Numba availability, falls back to pure Python
    """

    def __init__(self, cfg: 'Config', rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        # Get appropriate contagion function (JIT or pure Python)
        self._contagion_fn = get_contagion_function() if JIT_AVAILABLE else self._py_contagion_check

    def apply(self, winner: 'Faction', loser: 'Faction',
              trigger: str = "loss_only", tick: int = 0) -> bool:
        """
        Apply contagion from winner to loser.

        Returns True if imitation occurred.
        """
        if self.cfg.MU <= 0:
            return False

        # Use JIT-accelerated contagion check if available
        if JIT_AVAILABLE:
            should_apply, agenda_change = jit_contagion_check(
                mu=self.cfg.MU,
                lambda_imitate=self.cfg.LAMBDA_IMITATE,
                winner_agenda=winner.agenda,
                loser_agenda=loser.agenda,
                winner_capital=winner.capital,
                loser_capital=loser.capital,
                contagion_status_bias=self.cfg.CONTAGION_STATUS_BIAS,
                rng_value=self.rng.random()
            )
            
            if not should_apply:
                return False
            
            # Apply the agenda change with identity strength resistance
            proposed_change = agenda_change
            actual_change = loser.resist_agenda_change(proposed_change, self.cfg)
            
            old_agenda = loser.agenda
            new_agenda = np.clip(old_agenda + actual_change, 0.0, 1.0)
            loser.agenda = new_agenda
            return True
        else:
            return self._py_apply(winner, loser, trigger, tick)
    
    def _py_contagion_check(self, winner: 'Faction', loser: 'Faction') -> Tuple[bool, float]:
        """Pure Python contagion check fallback."""
        if self.cfg.MU <= 0:
            return False, 0.0
        
        # Check if contagion occurs
        if self.rng.random() > self.cfg.MU:
            return False, 0.0
        
        # Bounded confidence: only imitate if within reasonable distance
        agenda_distance = abs(winner.agenda - loser.agenda)
        
        # Imitation strength decays with distance
        imitation_prob = self.cfg.MU * np.exp(-self.cfg.LAMBDA_IMITATE * agenda_distance)
        
        # Apply status bias
        if self.cfg.CONTAGION_STATUS_BIAS > 0:
            capital_ratio = winner.capital / max(1, loser.capital)
            status_bonus = self.cfg.CONTAGION_STATUS_BIAS * np.tanh(capital_ratio - 1)
            imitation_prob *= (1 + status_bonus)
        
        if self.rng.random() > imitation_prob:
            return False, 0.0
        
        # Apply imitation
        direction = 1 if winner.agenda > loser.agenda else -1
        step_size = self.rng.uniform(0.01, self.cfg.LAMBDA_IMITATE)
        
        return True, direction * step_size
    
    def _py_apply(self, winner: 'Faction', loser: 'Faction',
                  trigger: str = "loss_only", tick: int = 0) -> bool:
        """Pure Python contagion application fallback."""
        should_apply, agenda_change = self._py_contagion_check(winner, loser)
        
        if not should_apply:
            return False
        
        # Apply the agenda change with identity strength resistance
        proposed_change = agenda_change
        actual_change = loser.resist_agenda_change(proposed_change, self.cfg)
        
        # Use property setter which emits events
        old_agenda = loser.agenda
        new_agenda = np.clip(old_agenda + actual_change, 0.0, 1.0)
        loser.agenda = new_agenda
        
        return True

    def apply_any_contest(self, faction1: 'Faction', faction2: 'Faction',
                          winner: 'Faction', tick: int = 0) -> bool:
        """Apply contagion in any contest scenario."""
        if self.cfg.CONTAGION_TRIGGER == "any_contest":
            loser = faction2 if winner.id == faction1.id else faction1
            return self.apply(winner, loser, trigger="any_contest", tick=tick)
        return False
