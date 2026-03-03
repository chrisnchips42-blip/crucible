"""
CRUCIBLE Configuration System - Improved
Immutable configuration with builder pattern for safer state management.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Optional, Dict, List
from copy import deepcopy
import json
import threading


@dataclass(frozen=True)
class ImmutableConfig:
    """
    Immutable configuration wrapper.
    
    Once created, values cannot be changed.
    Use ConfigBuilder to create modified copies.
    """
    # Network Configuration
    N_POSITIONS: int = 25
    GRAPH_TYPE: str = "barabasi_albert"
    GRAPH_M: int = 2
    GRAPH_K: int = 4
    GRAPH_P: float = 0.1
    GRAPH_P_ERDOS: float = 0.1

    # Position Configuration
    CAPACITY: float = 1.0
    RESISTANCE: float = 0.1
    P_MAX: float = 1.0
    T_RECOVERY: int = 10
    FAILURE_THRESHOLD: float = 2.0
    REQ_INITIAL_DIST: str = "uniform"
    REQ_DRIFT_VAR: float = 0.0
    REQ_DRIFT_MEAN_REVERSION: float = 0.0
    REQ_CUSTOM_VALUES: Optional[tuple] = None

    # Movement Configuration
    MOVEMENT_TYPE: str = "random_walk"
    STAY_PROB: float = 0.25

    # Population & Initialization
    N_FACTIONS: int = 60
    INIT_MODE: str = "fair"
    INCUMBENT_SHARE: float = 0.0
    INCUMBENT_AGENDA: float = 0.85
    INCUMBENT_SIZE: int = 10
    AGENDA_DIST_MEAN: float = 0.5
    AGENDA_DIST_STD: float = 0.2

    # Economic Configuration
    OVERHEAD: float = 0.008
    DRAW: float = 0.05
    YIELD: float = 0.15
    WIN_COST: float = 0.03
    LOSE_COST: float = 0.008

    # Contest Configuration
    BID_FORMULA: str = "multiplicative"
    ALPHA: float = 0.5
    CONTEST_SELECTION: str = "weakest"

    # Contagion & Perception
    MU: float = 0.0
    LAMBDA_IMITATE: float = 0.3
    CONTAGION_TRIGGER: str = "loss_only"
    NOISE: float = 0.0

    # Simulation Controls
    N_TICKS: int = 10000
    RECORD_INTERVAL: int = 10
    N_TRIALS: int = 30
    RANDOM_SEED: int = 42
    EARLY_STOP: bool = True
    MONOCULTURE_THRESHOLD: float = 0.95

    # Output Configuration
    OUTPUT_DIR: str = "data/runs"
    SAVE_PARQUET: bool = True
    SAVE_JSON_SUMMARY: bool = True
    HASH_CHAIN_LOG: bool = True
    VERBOSE: bool = False

    # Theory Configuration
    THEORY: str = "classical"
    HETEROGENEOUS_THEORIES: bool = False
    THEORY_DISTRIBUTION: str = "uniform"

    # Marxist theory parameters
    MARXIST_EXPLOITATION_RATE: float = 0.3
    MARXIST_CLASS_MOBILITY: bool = True
    MARXIST_MOBILITY_RATE: float = 0.01
    MARXIST_REVOLUTION_THRESHOLD: float = 0.8
    MARXIST_SOLIDARITY_BONUS: float = 0.2
    MARXIST_INITIAL_CAPITALIST_FRACTION: float = 0.2

    # Behavioral theory parameters
    BEHAVIORAL_LOSS_AVERSION: float = 2.0
    BEHAVIORAL_ANCHOR_STRENGTH: float = 0.3
    BEHAVIORAL_HERDING_TENDENCY: float = 0.2
    BEHAVIORAL_OVERCONFIDENCE: float = 1.2
    BEHAVIORAL_STATUS_QUO_BIAS: float = 0.15
    BEHAVIORAL_RECENCY_WEIGHT: float = 0.4

    # Heterogeneous Agent Configuration
    AGENT_THEORY_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'classical': 0.4,
        'marxist': 0.2,
        'behavioral': 0.3,
        'institutionalist': 0.1
    })

    # Position Sector Configuration
    POSITION_SECTORS_ENABLED: bool = False
    SECTOR_INFLUENCE_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'finance': 4.0,
        'tech': 3.0,
        'media': 2.5,
        'manufacturing': 1.5,
        'academia': 1.0,
        'government': 3.5,
        'energy': 2.0,
        'healthcare': 2.0,
    })
    SECTOR_VOLATILITY: Dict[str, float] = field(default_factory=lambda: {
        'finance': 0.3,
        'tech': 0.4,
        'media': 0.5,
        'manufacturing': 0.1,
        'academia': 0.15,
        'government': 0.2,
        'energy': 0.15,
        'healthcare': 0.1,
    })
    SECTOR_CAPITAL_IMPORTANCE: Dict[str, float] = field(default_factory=lambda: {
        'finance': 0.8,
        'tech': 0.3,
        'media': 0.2,
        'manufacturing': 0.6,
        'academia': 0.1,
        'government': 0.5,
        'energy': 0.7,
        'healthcare': 0.4,
    })
    SECTOR_DISTRIBUTION: str = "realistic"

    # Cultural Currents Configuration
    CULTURAL_CURRENTS_ENABLED: bool = False
    CULTURAL_CURRENTS: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'populism': {'strength': 0.3, 'direction': 'anti_establishment'},
        'technocracy': {'strength': 0.5, 'direction': 'expertise'},
        'nationalism': {'strength': 0.4, 'direction': 'protectionist'},
        'globalism': {'strength': 0.6, 'direction': 'integration'},
    })
    CURRENT_DRIFT_RATE: float = 0.01
    AGENT_CURRENT_SENSITIVITY_RANGE: tuple = field(default_factory=lambda: (0.0, 1.0))

    # Social Mechanics Parameters
    IDENTITY_STRENGTH: float = 0.5
    HOMOPHILY_STRENGTH: float = 0.3
    CONTEST_FREQUENCY: float = 0.1
    CAPITAL_VISIBILITY: float = 0.7
    ENTRY_COST: float = 0.5
    EXIT_BARRIER: float = 0.2
    SOCIAL_CAPITAL_WEIGHT: float = 0.0
    SOCIAL_CAPITAL_DECAY: float = 0.98
    SOCIAL_CAPITAL_WIN_BONUS: float = 0.1
    SOCIAL_CAPITAL_LOSS_PENALTY: float = 0.15
    CONTAGION_STATUS_BIAS: float = 0.2
    MEMORY_DECAY: float = 0.9
    SYSTEM_LEGITIMACY: float = 0.5
    LEGITIMACY_SENSITIVITY: float = 0.1

    # Resource Node Mechanics
    RESOURCE_MODEL_ENABLED: bool = True
    CONGESTION_TYPE: str = "binary"
    CONGESTION_DIMINISHING_RETURN: float = 0.3
    CONGESTION_SOFT_CAPACITY: float = 2.0
    CONGESTION_COMPETITION_INTENSITY: float = 1.0
    RESOURCE_AVAILABILITY_MODE: str = "infinite"
    RESOURCE_INITIAL_STOCK: float = 100.0
    RESOURCE_REGENERATION_RATE: float = 0.1
    RESOURCE_DEPLETION_THRESHOLD: float = 0.1
    RESOURCE_SPECIALIZATION_STRENGTH: float = 0.5

    # ========== Strategic Learning Extension (Experimental) ==========
    # WARNING: These features turn the toy model into a more complex simulator.
    # Reproducibility and simplicity are reduced. Default: OFF
    STRATEGIC_ENABLED: bool = False  # Enable strategic learning agents
    LEARNING_RATE: float = 0.1  # Q-learning alpha parameter
    DISCOUNT_FACTOR: float = 0.95  # Q-learning gamma (future reward discount)
    EPSILON: float = 0.1  # Exploration rate (epsilon-greedy)
    EXPLORATION_DECAY: float = 0.995  # Per-tick exploration decay
    MIN_EXPLORATION: float = 0.01  # Minimum exploration rate
    STRATEGIC_MEMORY_SIZE: int = 10  # Short-term memory size per position

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {}
        for k, v in self.__dict__.items():
            if isinstance(v, tuple):
                result[k] = list(v)
            else:
                result[k] = v
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ImmutableConfig':
        """Create from dictionary."""
        # Convert lists back to tuples for frozen fields
        cleaned = {}
        for k, v in data.items():
            if k in ('REQ_CUSTOM_VALUES', 'AGENT_CURRENT_SENSITIVITY_RANGE'):
                cleaned[k] = tuple(v) if v else None
            else:
                cleaned[k] = v
        return cls(**cleaned)

    def to_json(self, path: str) -> None:
        """Save to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> 'ImmutableConfig':
        """Load from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)

    def copy(self) -> 'ImmutableConfig':
        """Create a copy (same as self since immutable)."""
        return self

    def validate(self) -> List[str]:
        """
        Validate configuration.
        Returns list of error messages (empty if valid).
        """
        errors = []
        
        if not (0 <= self.ALPHA <= 1):
            errors.append(f"ALPHA must be in [0, 1], got {self.ALPHA}")
        if not (0 <= self.MU <= 1):
            errors.append(f"MU must be in [0, 1], got {self.MU}")
        if not (0 <= self.STAY_PROB <= 1):
            errors.append(f"STAY_PROB must be in [0, 1], got {self.STAY_PROB}")
        if self.N_POSITIONS <= 0:
            errors.append(f"N_POSITIONS must be positive, got {self.N_POSITIONS}")
        if self.N_FACTIONS <= 0:
            errors.append(f"N_FACTIONS must be positive, got {self.N_FACTIONS}")
        
        valid_graphs = {"barabasi_albert", "watts_strogatz", "erdos_renyi", "custom"}
        if self.GRAPH_TYPE not in valid_graphs:
            errors.append(f"GRAPH_TYPE must be one of {valid_graphs}")
        
        valid_bids = {"multiplicative", "additive", "ratio"}
        if self.BID_FORMULA not in valid_bids:
            errors.append(f"BID_FORMULA must be one of {valid_bids}")

        # Strategic learning validation (experimental)
        if not (0 <= self.LEARNING_RATE <= 1):
            errors.append(f"LEARNING_RATE must be in [0, 1], got {self.LEARNING_RATE}")
        if not (0 <= self.DISCOUNT_FACTOR <= 1):
            errors.append(f"DISCOUNT_FACTOR must be in [0, 1], got {self.DISCOUNT_FACTOR}")
        if not (0 <= self.EPSILON <= 1):
            errors.append(f"EPSILON must be in [0, 1], got {self.EPSILON}")
        if not (0 <= self.EXPLORATION_DECAY <= 1):
            errors.append(f"EXPLORATION_DECAY must be in [0, 1], got {self.EXPLORATION_DECAY}")
        if self.STRATEGIC_MEMORY_SIZE <= 0:
            errors.append(f"STRATEGIC_MEMORY_SIZE must be positive, got {self.STRATEGIC_MEMORY_SIZE}")

        return errors


class ConfigBuilder:
    """
    Builder pattern for creating ImmutableConfig instances.
    
    Provides a mutable interface for configuration,
    then builds an immutable copy.
    """
    
    def __init__(self, base: Optional[ImmutableConfig] = None):
        if base is None:
            base = ImmutableConfig()
        self._values = base.to_dict()
    
    def set(self, key: str, value: Any) -> 'ConfigBuilder':
        """Set a configuration value."""
        if key not in self._values:
            raise KeyError(f"Unknown config key: {key}")
        self._values[key] = value
        return self
    
    def update(self, **kwargs) -> 'ConfigBuilder':
        """Update multiple values at once."""
        for key, value in kwargs.items():
            self.set(key, value)
        return self
    
    def build(self) -> ImmutableConfig:
        """Build the immutable configuration."""
        return ImmutableConfig.from_dict(self._values)
    
    def build_and_validate(self) -> ImmutableConfig:
        """Build and validate, raising if invalid."""
        config = self.build()
        errors = config.validate()
        if errors:
            raise ValueError(f"Invalid configuration: {'; '.join(errors)}")
        return config
    
    def reset(self) -> 'ConfigBuilder':
        """Reset to default values."""
        self._values = ImmutableConfig().to_dict()
        return self
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value."""
        return self._values.get(key, default)
    
    def to_dict(self) -> Dict[str, Any]:
        """Get current builder state as dict."""
        return self._values.copy()


# Factory function for creating configurations
def create_config(**kwargs) -> ImmutableConfig:
    """
    Create a new configuration.
    
    Usage:
        cfg = create_config(ALPHA=0.7, MU=0.2)
    """
    builder = ConfigBuilder()
    return builder.update(**kwargs).build_and_validate()


# Thread-local storage for configuration
_local = threading.local()


def get_thread_config() -> Optional[ImmutableConfig]:
    """Get configuration for current thread."""
    return getattr(_local, 'config', None)


def set_thread_config(config: ImmutableConfig) -> None:
    """Set configuration for current thread."""
    _local.config = config


# Backward compatibility: mutable Config class
@dataclass
class Config:
    """
    Mutable Config class for backward compatibility.
    
    DEPRECATED: Use ImmutableConfig with ConfigBuilder instead.
    """
    
    # Network Configuration
    N_POSITIONS: int = 25
    GRAPH_TYPE: str = "barabasi_albert"
    GRAPH_M: int = 2
    GRAPH_K: int = 4
    GRAPH_P: float = 0.1
    GRAPH_P_ERDOS: float = 0.1

    # Position Configuration
    CAPACITY: float = 1.0
    RESISTANCE: float = 0.1
    P_MAX: float = 1.0
    T_RECOVERY: int = 10
    FAILURE_THRESHOLD: float = 2.0
    REQ_INITIAL_DIST: str = "uniform"
    REQ_DRIFT_VAR: float = 0.0
    REQ_DRIFT_MEAN_REVERSION: float = 0.0
    REQ_CUSTOM_VALUES: Optional[list] = None

    # Movement Configuration
    MOVEMENT_TYPE: str = "random_walk"
    STAY_PROB: float = 0.25

    # Population & Initialization
    N_FACTIONS: int = 60
    INIT_MODE: str = "fair"
    INCUMBENT_SHARE: float = 0.0
    INCUMBENT_AGENDA: float = 0.85
    INCUMBENT_SIZE: int = 10
    AGENDA_DIST_MEAN: float = 0.5
    AGENDA_DIST_STD: float = 0.2

    # Economic Configuration
    OVERHEAD: float = 0.008
    DRAW: float = 0.05
    YIELD: float = 0.15
    WIN_COST: float = 0.03
    LOSE_COST: float = 0.008

    # Contest Configuration
    BID_FORMULA: str = "multiplicative"
    ALPHA: float = 0.5
    CONTEST_SELECTION: str = "weakest"

    # Contagion & Perception
    MU: float = 0.0
    LAMBDA_IMITATE: float = 0.3
    CONTAGION_TRIGGER: str = "loss_only"
    NOISE: float = 0.0

    # Simulation Controls
    N_TICKS: int = 10000
    RECORD_INTERVAL: int = 10
    N_TRIALS: int = 30
    RANDOM_SEED: int = 42
    EARLY_STOP: bool = True
    MONOCULTURE_THRESHOLD: float = 0.95

    # Output Configuration
    OUTPUT_DIR: str = "data/runs"
    SAVE_PARQUET: bool = True
    SAVE_JSON_SUMMARY: bool = True
    HASH_CHAIN_LOG: bool = True
    VERBOSE: bool = False

    # Theory Configuration
    THEORY: str = "classical"
    HETEROGENEOUS_THEORIES: bool = False
    THEORY_DISTRIBUTION: str = "uniform"

    # Marxist theory parameters
    MARXIST_EXPLOITATION_RATE: float = 0.3
    MARXIST_CLASS_MOBILITY: bool = True
    MARXIST_MOBILITY_RATE: float = 0.01
    MARXIST_REVOLUTION_THRESHOLD: float = 0.8
    MARXIST_SOLIDARITY_BONUS: float = 0.2
    MARXIST_INITIAL_CAPITALIST_FRACTION: float = 0.2

    # Behavioral theory parameters
    BEHAVIORAL_LOSS_AVERSION: float = 2.0
    BEHAVIORAL_ANCHOR_STRENGTH: float = 0.3
    BEHAVIORAL_HERDING_TENDENCY: float = 0.2
    BEHAVIORAL_OVERCONFIDENCE: float = 1.2
    BEHAVIORAL_STATUS_QUO_BIAS: float = 0.15
    BEHAVIORAL_RECENCY_WEIGHT: float = 0.4

    # Heterogeneous Agent Configuration
    AGENT_THEORY_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'classical': 0.4,
        'marxist': 0.2,
        'behavioral': 0.3,
        'institutionalist': 0.1
    })

    # Position Sector Configuration
    POSITION_SECTORS_ENABLED: bool = False
    SECTOR_INFLUENCE_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'finance': 4.0,
        'tech': 3.0,
        'media': 2.5,
        'manufacturing': 1.5,
        'academia': 1.0,
        'government': 3.5,
        'energy': 2.0,
        'healthcare': 2.0,
    })
    SECTOR_VOLATILITY: Dict[str, float] = field(default_factory=lambda: {
        'finance': 0.3,
        'tech': 0.4,
        'media': 0.5,
        'manufacturing': 0.1,
        'academia': 0.15,
        'government': 0.2,
        'energy': 0.15,
        'healthcare': 0.1,
    })
    SECTOR_CAPITAL_IMPORTANCE: Dict[str, float] = field(default_factory=lambda: {
        'finance': 0.8,
        'tech': 0.3,
        'media': 0.2,
        'manufacturing': 0.6,
        'academia': 0.1,
        'government': 0.5,
        'energy': 0.7,
        'healthcare': 0.4,
    })
    SECTOR_DISTRIBUTION: str = "realistic"

    # Cultural Currents Configuration
    CULTURAL_CURRENTS_ENABLED: bool = False
    CULTURAL_CURRENTS: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'populism': {'strength': 0.3, 'direction': 'anti_establishment'},
        'technocracy': {'strength': 0.5, 'direction': 'expertise'},
        'nationalism': {'strength': 0.4, 'direction': 'protectionist'},
        'globalism': {'strength': 0.6, 'direction': 'integration'},
    })
    CURRENT_DRIFT_RATE: float = 0.01
    AGENT_CURRENT_SENSITIVITY_RANGE: tuple = field(default_factory=lambda: (0.0, 1.0))

    # Social Mechanics Parameters
    IDENTITY_STRENGTH: float = 0.5
    HOMOPHILY_STRENGTH: float = 0.3
    CONTEST_FREQUENCY: float = 0.1
    CAPITAL_VISIBILITY: float = 0.7
    ENTRY_COST: float = 0.5
    EXIT_BARRIER: float = 0.2
    SOCIAL_CAPITAL_WEIGHT: float = 0.0
    SOCIAL_CAPITAL_DECAY: float = 0.98
    SOCIAL_CAPITAL_WIN_BONUS: float = 0.1
    SOCIAL_CAPITAL_LOSS_PENALTY: float = 0.15
    CONTAGION_STATUS_BIAS: float = 0.2
    MEMORY_DECAY: float = 0.9
    SYSTEM_LEGITIMACY: float = 0.5
    LEGITIMACY_SENSITIVITY: float = 0.1

    # Resource Node Mechanics
    RESOURCE_MODEL_ENABLED: bool = True
    CONGESTION_TYPE: str = "binary"
    CONGESTION_DIMINISHING_RETURN: float = 0.3
    CONGESTION_SOFT_CAPACITY: float = 2.0
    CONGESTION_COMPETITION_INTENSITY: float = 1.0
    RESOURCE_AVAILABILITY_MODE: str = "infinite"
    RESOURCE_INITIAL_STOCK: float = 100.0
    RESOURCE_REGENERATION_RATE: float = 0.1
    RESOURCE_DEPLETION_THRESHOLD: float = 0.1
    RESOURCE_SPECIALIZATION_STRENGTH: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Config':
        """Create from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str) -> 'Config':
        """Load from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_json(self, path: str) -> None:
        """Save to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_immutable(self) -> ImmutableConfig:
        """Convert to immutable configuration."""
        return ImmutableConfig.from_dict(self.to_dict())

    @classmethod
    def from_immutable(cls, immutable: ImmutableConfig) -> 'Config':
        """Create from immutable configuration."""
        return cls.from_dict(immutable.to_dict())

    def __post_init__(self):
        """Validate after initialization."""
        self._validate()

    def _validate(self):
        """Validate configuration."""
        assert 0 <= self.ALPHA <= 1, "ALPHA must be in [0, 1]"
        assert 0 <= self.MU <= 1, "MU must be in [0, 1]"
        assert 0 <= self.STAY_PROB <= 1, "STAY_PROB must be in [0, 1]"
        assert self.N_POSITIONS > 0, "N_POSITIONS must be positive"
        assert self.N_FACTIONS > 0, "N_FACTIONS must be positive"


# Factory function - creates new instances instead of global singleton
def new_config(**kwargs) -> Config:
    """
    Create a new Config instance.
    
    Usage:
        cfg = new_config(ALPHA=0.7, MU=0.2)
    """
    return Config(**kwargs)


# Default configuration factory (not a singleton)
def default_config() -> Config:
    """Get a new default configuration instance."""
    return Config()
