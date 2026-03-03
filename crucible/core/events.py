"""
CRUCIBLE Event System
Immutable events for tracking state changes and decoupling components.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Callable, TypeVar, Generic
from enum import Enum, auto
from datetime import datetime
import threading
from weakref import WeakSet


class EventType(Enum):
    """Types of events in the simulation."""
    # Faction events
    CAPITAL_CHANGED = auto()
    AGENDA_CHANGED = auto()
    FACTION_MOVED = auto()
    FACTION_EXTINCT = auto()
    FACTION_EXITED = auto()
    SOCIAL_CAPITAL_CHANGED = auto()
    
    # Position events
    POSITION_OCCUPIED = auto()
    POSITION_VACATED = auto()
    POSITION_FAILED = auto()
    POSITION_RECOVERED = auto()
    RESOURCE_EXTRACTED = auto()
    
    # Contest events
    CONTEST_STARTED = auto()
    CONTEST_RESOLVED = auto()
    CONTEST_RESULT = auto()
    
    # System events
    LEGITIMACY_CHANGED = auto()
    CULTURAL_CURRENT_CHANGED = auto()
    TICK_COMPLETED = auto()
    SIMULATION_STARTED = auto()
    SIMULATION_ENDED = auto()


@dataclass(frozen=True)
class Event:
    """
    Base class for all events.
    Immutable (frozen dataclass) to ensure event integrity.
    """
    event_type: EventType
    tick: int
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "system"
    data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary."""
        return {
            'event_type': self.event_type.name,
            'tick': self.tick,
            'timestamp': self.timestamp.isoformat(),
            'source': self.source,
            'data': self.data,
        }


@dataclass(frozen=True)
class CapitalChangedEvent(Event):
    """Event when a faction's capital changes."""
    faction_id: int = 0
    old_value: float = 0.0
    new_value: float = 0.0
    change_type: str = "overhead"

    def __post_init__(self):
        if self.old_value < 0 or self.new_value < 0:
            raise ValueError("Capital cannot be negative")

    @property
    def delta(self) -> float:
        return self.new_value - self.old_value


@dataclass(frozen=True)
class AgendaChangedEvent(Event):
    """Event when a faction's agenda changes."""
    faction_id: int = 0
    old_value: float = 0.0
    new_value: float = 0.0
    change_type: str = "contagion"

    @property
    def delta(self) -> float:
        return self.new_value - self.old_value


@dataclass(frozen=True)
class FactionMovedEvent(Event):
    """Event when a faction moves between positions."""
    faction_id: int = 0
    from_position: Optional[int] = None
    to_position: Optional[int] = None


@dataclass(frozen=True)
class FactionExtinctEvent(Event):
    """Event when a faction goes extinct."""
    faction_id: int = 0
    final_capital: float = 0.0
    final_position: Optional[int] = None


@dataclass(frozen=True)
class PositionOccupiedEvent(Event):
    """Event when a faction occupies a position."""
    position_id: int = 0
    faction_id: int = 0
    occupant_count: int = 0


@dataclass(frozen=True)
class PositionVacatedEvent(Event):
    """Event when a faction vacates a position."""
    position_id: int = 0
    faction_id: int = 0
    occupant_count: int = 0


@dataclass(frozen=True)
class ContestResultEvent(Event):
    """Event when a contest is resolved."""
    winner_id: int = 0
    loser_id: int = 0
    position_id: int = 0
    winner_bid: float = 0.0
    loser_bid: float = 0.0
    was_challenger: bool = False


@dataclass(frozen=True)
class LegitimacyChangedEvent(Event):
    """Event when system legitimacy changes."""
    old_value: float = 0.0
    new_value: float = 0.0
    cause: str = "contest"

    @property
    def delta(self) -> float:
        return self.new_value - self.old_value


# Type variable for handler functions
T = TypeVar('T', bound=Event)
EventHandler = Callable[[T], None]


class EventBus:
    """
    Thread-safe event bus for pub/sub messaging.
    
    Decouples event producers from consumers.
    Components publish events without knowing who listens.
    """
    
    def __init__(self):
        self._handlers: Dict[EventType, List[EventHandler]] = {
            event_type: [] for event_type in EventType
        }
        self._history: List[Event] = []
        self._lock = threading.RLock()
        self._max_history = 10000
        self._paused = False
    
    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Subscribe to an event type."""
        with self._lock:
            if handler not in self._handlers[event_type]:
                self._handlers[event_type].append(handler)
    
    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Unsubscribe from an event type."""
        with self._lock:
            if handler in self._handlers[event_type]:
                self._handlers[event_type].remove(handler)
    
    def publish(self, event: Event) -> None:
        """
        Publish an event to all subscribers.
        
        Events are immutable and recorded in history.
        """
        if self._paused:
            return
            
        with self._lock:
            # Record in history
            self._history.append(event)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history:]
            
            # Notify handlers
            handlers = self._handlers[event.event_type].copy()
        
        # Call handlers outside lock to prevent deadlocks
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                # Log but don't propagate handler errors
                print(f"Event handler error for {event.event_type.name}: {e}")
    
    def pause(self) -> None:
        """Pause event publishing (events still recorded)."""
        self._paused = True
    
    def resume(self) -> None:
        """Resume event publishing."""
        self._paused = False
    
    def get_history(self, event_type: Optional[EventType] = None, 
                    from_tick: int = 0) -> List[Event]:
        """Get event history, optionally filtered."""
        with self._lock:
            events = self._history.copy()
        
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        if from_tick > 0:
            events = [e for e in events if e.tick >= from_tick]
        
        return events
    
    def clear_history(self) -> None:
        """Clear event history."""
        with self._lock:
            self._history.clear()
    
    def get_statistics(self) -> Dict[str, int]:
        """Get event statistics."""
        with self._lock:
            stats = {et.name: 0 for et in EventType}
            for event in self._history:
                stats[event.event_type.name] += 1
            return stats


# Global event bus instance (created lazily)
_event_bus: Optional[EventBus] = None
_bus_lock = threading.Lock()


def get_event_bus() -> EventBus:
    """Get or create the global event bus."""
    global _event_bus
    if _event_bus is None:
        with _bus_lock:
            if _event_bus is None:
                _event_bus = EventBus()
    return _event_bus


def reset_event_bus() -> None:
    """Reset the global event bus (for testing)."""
    global _event_bus
    with _bus_lock:
        _event_bus = None


class EventRecorder:
    """
    Records events for replay and debugging.
    
    Can serialize/deserialize events for checkpointing.
    """
    
    def __init__(self, event_bus: Optional[EventBus] = None):
        self.event_bus = event_bus or get_event_bus()
        self._recording = False
        self._recorded_events: List[Event] = []
    
    def start_recording(self) -> None:
        """Start recording events."""
        self._recording = True
        self._recorded_events.clear()
        self.event_bus.subscribe(EventType.TICK_COMPLETED, self._on_tick)
    
    def stop_recording(self) -> None:
        """Stop recording events."""
        self._recording = False
        self.event_bus.unsubscribe(EventType.TICK_COMPLETED, self._on_tick)
    
    def _on_tick(self, event: Event) -> None:
        """Handle tick completion."""
        if self._recording:
            self._recorded_events.append(event)
    
    def get_recorded(self) -> List[Event]:
        """Get all recorded events."""
        return self._recorded_events.copy()
    
    def replay(self, handler: Callable[[Event], None]) -> None:
        """Replay recorded events through a handler."""
        for event in self._recorded_events:
            handler(event)
    
    def to_json(self) -> List[Dict[str, Any]]:
        """Serialize recorded events to JSON-serializable format."""
        return [e.to_dict() for e in self._recorded_events]
    
    def from_json(self, data: List[Dict[str, Any]]) -> None:
        """Deserialize events from JSON format."""
        self._recorded_events.clear()
        for item in data:
            event_type = EventType[item['event_type']]
            event = Event(
                event_type=event_type,
                tick=item['tick'],
                timestamp=datetime.fromisoformat(item['timestamp']),
                source=item.get('source', 'system'),
                data=item.get('data', {}),
            )
            self._recorded_events.append(event)
