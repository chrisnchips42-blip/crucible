"""
CRUCIBLE Policy Shocks and Entry/Exit Dynamics

Optional extensions for simulating real-world policy interventions
and population dynamics.

All features are OFF by default to maintain core model simplicity.
"""

import numpy as np
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from enum import Enum


class ShockType(Enum):
    """Types of policy shocks."""
    TAX_CHANGE = "tax_change"
    SUBSIDY = "subsidy"
    RESOURCE_SHOCK = "resource_shock"
    REGULATORY_CHANGE = "regulatory_change"
    REVOLT_TRIGGER = "revolt_trigger"
    PANDEMIC = "pandemic"
    ENTRY_BARRIER = "entry_barrier"
    EXIT_SUBSIDY = "exit_subsidy"


@dataclass
class PolicyShock:
    """
    A policy shock event.
    
    Attributes:
        shock_type: Type of shock
        tick: When to apply (None = immediate)
        duration: How long effects last (None = permanent)
        magnitude: Strength of effect
        target: Which factions affected (None = all)
        description: Human-readable description
    """
    shock_type: ShockType
    tick: Optional[int] = None
    duration: Optional[int] = None
    magnitude: float = 0.1
    target: Optional[str] = None  # 'low_capital', 'high_capital', 'specific_id'
    description: str = ""
    
    # Applied state
    applied: bool = False
    start_tick: Optional[int] = None
    end_tick: Optional[int] = None


@dataclass
class EntryExitConfig:
    """Configuration for entry/exit dynamics."""
    # Entry dynamics
    ENTRY_ENABLED: bool = False
    ENTRY_RATE_BASE: float = 0.01  # Base probability of new faction per tick
    ENTRY_MIN_CAPITAL: float = 0.5  # Starting capital for new factions
    ENTRY_LEGITIMACY_THRESHOLD: float = 0.5  # System legitimacy needed for entry
    ENTRY_AGGRESSIVE: bool = False  # New factions challenge immediately
    
    # Exit dynamics  
    EXIT_ENABLED: bool = False
    EXIT_PEACEFUL_THRESHOLD: float = 0.3  # Capital level for peaceful exit
    EXIT_EXTINCTION_THRESHOLD: float = 0.0  # Capital level for forced exit
    EXIT_COOLDOWN: int = 50  # Ticks between exit events
    
    # Revolt/solidarity mechanics
    REVOLT_ENABLED: bool = False
    REVOLT_GINI_THRESHOLD: float = 0.6  # Gini level triggering revolt potential
    REVOLT_LEGITIMACY_THRESHOLD: float = 0.4  # Legitimacy level for revolt
    REVOLT_SOLIDARITY_BONUS: float = 0.5  # Temporary bonus for low-capital factions
    REVOLT_DURATION: int = 100  # How long revolt bonus lasts


class PolicyShockSystem:
    """
    Manages policy shocks and their effects.
    
    Usage:
        shock_system = PolicyShockSystem()
        shock_system.schedule_shock(PolicyShock(
            shock_type=ShockType.TAX_CHANGE,
            tick=500,
            magnitude=0.2,
            target='high_capital'
        ))
    """
    
    def __init__(self):
        self.scheduled_shocks: List[PolicyShock] = []
        self.active_shocks: List[PolicyShock] = []
        self.shock_history: List[dict] = []
        self._current_tax_rate: float = 0.0
        self._current_subsidy_rate: float = 0.0
        self._revolt_active: bool = False
        self._revolt_end_tick: Optional[int] = None
    
    def schedule_shock(self, shock: PolicyShock) -> None:
        """Schedule a shock for future application."""
        self.scheduled_shocks.append(shock)
    
    def step(self, tick: int, factions: Dict, model: Any) -> List[dict]:
        """
        Process shocks for this tick.
        
        Returns list of applied shock descriptions.
        """
        applied = []
        
        # Check for scheduled shocks
        for shock in self.scheduled_shocks[:]:
            if shock.tick is not None and tick >= shock.tick and not shock.applied:
                self._apply_shock(shock, tick, factions, model)
                shock.applied = True
                shock.start_tick = tick
                if shock.duration is not None:
                    shock.end_tick = tick + shock.duration
                self.active_shocks.append(shock)
                self.scheduled_shocks.remove(shock)
                applied.append(shock.description or str(shock.shock_type.value))
        
        # Check for expiring shocks
        for shock in self.active_shocks[:]:
            if shock.end_tick is not None and tick >= shock.end_tick:
                self._expire_shock(shock, factions, model)
                self.active_shocks.remove(shock)
        
        # Record history
        if applied:
            self.shock_history.append({
                'tick': tick,
                'shocks': applied,
                'active_count': len(self.active_shocks),
            })
        
        return applied
    
    def _apply_shock(self, shock: PolicyShock, tick: int, 
                     factions: Dict, model: Any) -> None:
        """Apply a shock's effects."""
        targets = self._get_target_factions(shock, factions)
        
        if shock.shock_type == ShockType.TAX_CHANGE:
            self._apply_tax_change(targets, shock.magnitude)
        elif shock.shock_type == ShockType.SUBSIDY:
            self._apply_subsidy(targets, shock.magnitude)
        elif shock.shock_type == ShockType.RESOURCE_SHOCK:
            self._apply_resource_shock(targets, shock.magnitude, model)
        elif shock.shock_type == ShockType.REVOLT_TRIGGER:
            self._trigger_revolt(tick, factions)
        elif shock.shock_type == ShockType.PANDEMIC:
            self._apply_pandemic(targets, shock.magnitude)
        elif shock.shock_type == ShockType.REGULATORY_CHANGE:
            self._apply_regulatory_change(shock, model)
    
    def _expire_shock(self, shock: PolicyShock, 
                      factions: Dict, model: Any) -> None:
        """Remove a shock's effects."""
        if shock.shock_type == ShockType.TAX_CHANGE:
            self._current_tax_rate = 0.0
        elif shock.shock_type == ShockType.SUBSIDY:
            self._current_subsidy_rate = 0.0
        elif shock.shock_type == ShockType.REVOLT_TRIGGER:
            self._revolt_active = False
    
    def _get_target_factions(self, shock: PolicyShock, 
                             factions: Dict) -> List:
        """Get factions affected by shock."""
        if shock.target is None:
            return list(factions.values())
        elif shock.target == 'low_capital':
            avg_cap = np.mean([f.capital for f in factions.values() if not f.is_extinct])
            return [f for f in factions.values() if not f.is_extinct and f.capital < avg_cap]
        elif shock.target == 'high_capital':
            avg_cap = np.mean([f.capital for f in factions.values() if not f.is_extinct])
            return [f for f in factions.values() if not f.is_extinct and f.capital > avg_cap]
        else:
            # Specific faction ID
            try:
                fid = int(shock.target)
                return [factions.get(fid)] if fid in factions else []
            except ValueError:
                return []
    
    def _apply_tax_change(self, targets: List, rate: float) -> None:
        """Apply tax rate change."""
        self._current_tax_rate = rate
    
    def _apply_subsidy(self, targets: List, rate: float) -> None:
        """Apply subsidy rate."""
        self._current_subsidy_rate = rate
    
    def _apply_resource_shock(self, targets: List, magnitude: float, 
                              model: Any) -> None:
        """Apply resource shock to positions."""
        if hasattr(model, 'positions'):
            for pos in model.positions.values():
                if magnitude < 0:
                    # Negative shock (depletion)
                    pos.resource_stock *= (1 + magnitude)
                else:
                    # Positive shock (boom)
                    pos.resource_stock *= (1 + magnitude)
    
    def _trigger_revolt(self, tick: int, factions: Dict) -> None:
        """Trigger revolt state."""
        self._revolt_active = True
        self._revolt_end_tick = tick + 100  # Default duration
    
    def _apply_pandemic(self, targets: List, magnitude: float) -> None:
        """Apply pandemic effects (increased overhead)."""
        # Handled in model step via tax rate
        self._current_tax_rate = magnitude
    
    def _apply_regulatory_change(self, shock: PolicyShock, model: Any) -> None:
        """Apply regulatory changes (e.g., ALPHA change)."""
        if hasattr(model, 'cfg'):
            # Example: change ALPHA parameter
            if 'alpha' in shock.description.lower():
                model.cfg.ALPHA = np.clip(model.cfg.ALPHA + shock.magnitude, 0, 1)
    
    def get_tax_rate(self) -> float:
        """Get current effective tax rate."""
        return self._current_tax_rate
    
    def get_subsidy_rate(self) -> float:
        """Get current effective subsidy rate."""
        return self._current_subsidy_rate
    
    def is_revolt_active(self) -> bool:
        """Check if revolt is currently active."""
        return self._revolt_active
    
    def get_revolt_bonus(self) -> float:
        """Get revolt solidarity bonus if active."""
        if self._revolt_active:
            return 0.5  # 50% bonus for low-capital factions
        return 0.0


class EntryExitManager:
    """
    Manages faction entry and exit dynamics.
    
    Usage:
        manager = EntryExitManager(config, model)
        manager.step(tick, factions, rng)
    """
    
    def __init__(self, config: EntryExitConfig, model: Any):
        self.config = config
        self.model = model
        self.last_exit_tick: int = -config.EXIT_COOLDOWN
        self.next_faction_id: int = 0
        self.entry_history: List[dict] = []
        self.exit_history: List[dict] = []
    
    def step(self, tick: int, factions: Dict, rng: np.random.Generator,
             shock_system: Optional[PolicyShockSystem] = None) -> dict:
        """
        Process entry and exit for this tick.
        
        Returns dict with counts of entries and exits.
        """
        changes = {'entered': 0, 'exited_peaceful': 0, 'exited_extinct': 0}
        
        # Entry dynamics
        if self.config.ENTRY_ENABLED:
            changes['entered'] = self._process_entry(tick, factions, rng, shock_system)
        
        # Exit dynamics
        if self.config.EXIT_ENABLED:
            exits = self._process_exit(tick, factions, rng)
            changes['exited_peaceful'] = exits['peaceful']
            changes['exited_extinct'] = exits['extinct']
        
        return changes
    
    def _process_entry(self, tick: int, factions: Dict, rng: np.random.Generator,
                       shock_system: Optional[PolicyShockSystem]) -> int:
        """Process new faction entry."""
        # Check legitimacy threshold
        legitimacy = getattr(self.model, '_system_legitimacy', 0.5)
        if legitimacy < self.config.ENTRY_LEGITIMACY_THRESHOLD:
            return 0
        
        # Probability of entry
        if rng.random() > self.config.ENTRY_RATE_BASE:
            return 0
        
        # Create new faction
        new_id = self._get_next_faction_id(factions)
        new_agenda = rng.uniform(0, 1)
        new_capital = self.config.ENTRY_MIN_CAPITAL
        
        # Apply revolt solidarity bonus if entering during revolt
        if shock_system and shock_system.is_revolt_active():
            new_capital *= (1 + shock_system.get_revolt_bonus())
        
        # Create faction (delegate to model)
        if hasattr(self.model, '_create_faction'):
            faction = self.model._create_faction(new_id, new_agenda, new_capital)
        else:
            # Fallback: create directly
            from ..core.entities import Faction
            faction = Faction(new_id, new_agenda, new_capital)
            factions[new_id] = faction
        
        self.entry_history.append({
            'tick': tick,
            'faction_id': new_id,
            'agenda': new_agenda,
            'capital': new_capital,
        })
        
        return 1
    
    def _process_exit(self, tick: int, factions: Dict, 
                      rng: np.random.Generator) -> dict:
        """Process faction exits."""
        exits = {'peaceful': 0, 'extinct': 0}
        
        for faction in list(factions.values()):
            if faction.is_extinct:
                continue
            
            # Forced exit (extinction)
            if faction.capital <= self.config.EXIT_EXTINCTION_THRESHOLD:
                faction.is_extinct = True
                exits['extinct'] += 1
                self.exit_history.append({
                    'tick': tick,
                    'faction_id': faction.id,
                    'type': 'extinct',
                    'final_capital': faction.capital,
                })
                continue
            
            # Peaceful exit (low capital, voluntary)
            if (faction.capital <= self.config.EXIT_PEACEFUL_THRESHOLD and
                tick - self.last_exit_tick >= self.config.EXIT_COOLDOWN):
                
                if rng.random() < 0.1:  # 10% chance per tick when below threshold
                    faction.is_extinct = True
                    exits['peaceful'] += 1
                    self.last_exit_tick = tick
                    self.exit_history.append({
                        'tick': tick,
                        'faction_id': faction.id,
                        'type': 'peaceful',
                        'final_capital': faction.capital,
                    })
        
        return exits
    
    def _get_next_faction_id(self, factions: Dict) -> int:
        """Get next available faction ID."""
        existing_ids = set(factions.keys())
        while self.next_faction_id in existing_ids:
            self.next_faction_id += 1
        return self.next_faction_id


class RevoltMechanic:
    """
    Revolt and solidarity mechanics.
    
    When inequality (Gini) is high AND system legitimacy is low,
    low-capital factions receive a temporary solidarity bonus.
    """
    
    def __init__(self, config: EntryExitConfig):
        self.config = config
        self.revolt_active: bool = False
        self.revolt_start_tick: Optional[int] = None
        self.revolt_end_tick: Optional[int] = None
        self.revolt_participants: set = set()
    
    def check_revolt_conditions(self, tick: int, gini: float, 
                                legitimacy: float, factions: Dict) -> bool:
        """
        Check if revolt conditions are met.
        
        Returns True if revolt is triggered.
        """
        if self.revolt_active:
            return False
        
        if (gini >= self.config.REVOLT_GINI_THRESHOLD and
            legitimacy <= self.config.REVOLT_LEGITIMACY_THRESHOLD):
            
            self._start_revolt(tick, factions)
            return True
        
        return False
    
    def _start_revolt(self, tick: int, factions: Dict) -> None:
        """Start revolt state."""
        self.revolt_active = True
        self.revolt_start_tick = tick
        self.revolt_end_tick = tick + self.config.REVOLT_DURATION
        
        # Identify participants (low-capital factions)
        avg_capital = np.mean([f.capital for f in factions.values() if not f.is_extinct])
        self.revolt_participants = {
            f.id for f in factions.values() 
            if not f.is_extinct and f.capital < avg_capital
        }
    
    def end_revolt(self, tick: int) -> None:
        """End revolt state."""
        self.revolt_active = False
        self.revolt_participants.clear()
    
    def get_solidarity_bonus(self, faction_id: int) -> float:
        """
        Get solidarity bonus for a faction.
        
        Returns bonus multiplier (1.0 = no bonus, 1.5 = 50% bonus).
        """
        if not self.revolt_active:
            return 1.0
        
        if faction_id in self.revolt_participants:
            return 1.0 + self.config.REVOLT_SOLIDARITY_BONUS
        
        return 1.0
    
    def step(self, tick: int) -> None:
        """Check if revolt should end."""
        if self.revolt_active and tick >= self.revolt_end_tick:
            self.end_revolt(tick)


# Preset shock scenarios for common policy questions

def create_tax_increase_shock(tick: int = 500, rate: float = 0.15, 
                              target: str = 'high_capital') -> PolicyShock:
    """Create a tax increase shock targeting wealthy factions."""
    return PolicyShock(
        shock_type=ShockType.TAX_CHANGE,
        tick=tick,
        duration=1000,
        magnitude=rate,
        target=target,
        description=f"Tax increase: {rate*100:.0f}% on {target}",
    )


def create_subsidy_shock(tick: int = 500, rate: float = 0.1,
                         target: str = 'low_capital') -> PolicyShock:
    """Create a subsidy shock targeting poor factions."""
    return PolicyShock(
        shock_type=ShockType.SUBSIDY,
        tick=tick,
        duration=500,
        magnitude=rate,
        target=target,
        description=f"Subsidy: {rate*100:.0f}% for {target}",
    )


def create_revolt_shock(tick: int = 1000) -> PolicyShock:
    """Trigger a revolt event."""
    return PolicyShock(
        shock_type=ShockType.REVOLT_TRIGGER,
        tick=tick,
        description="Revolt triggered",
    )


def create_pandemic_shock(tick: int = 500, severity: float = 0.2) -> PolicyShock:
    """Create a pandemic shock (increased overhead)."""
    return PolicyShock(
        shock_type=ShockType.PANDEMIC,
        tick=tick,
        duration=200,
        magnitude=severity,
        description=f"Pandemic: {severity*100:.0f}% overhead increase",
    )


def create_resource_boom_shock(tick: int = 800, magnitude: float = 0.5) -> PolicyShock:
    """Create a resource boom shock."""
    return PolicyShock(
        shock_type=ShockType.RESOURCE_SHOCK,
        tick=tick,
        duration=None,
        magnitude=magnitude,
        description=f"Resource boom: {magnitude*100:.0f}% increase",
    )


def create_regulatory_reform_shock(tick: int = 600, alpha_change: float = 0.2) -> PolicyShock:
    """Create a regulatory reform shock (changes ALPHA)."""
    return PolicyShock(
        shock_type=ShockType.REGULATORY_CHANGE,
        tick=tick,
        magnitude=alpha_change,
        description=f"Regulatory reform: ALPHA {'+' if alpha_change > 0 else ''}{alpha_change:.2f}",
    )
