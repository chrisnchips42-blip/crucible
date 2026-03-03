"""
CRUCIBLE Configuration System - Legacy Mutable Config
Complete parameterization for all simulation elements.

DEPRECATED: Use ImmutableConfig from config_new instead.
This module is kept for backward compatibility only.
"""

from dataclasses import dataclass, field
from typing import Any, Optional
import json
import warnings


# Deprecation warning for the module
warnings.warn(
    "crucible.config.Config is deprecated. "
    "Use ImmutableConfig from crucible.config.config_new instead. "
    "Mutable configuration can lead to hard-to-debug state issues.",
    DeprecationWarning,
    stacklevel=2
)


@dataclass
class Config:
    """
    Complete configuration for CRUCIBLE simulation.
    All parameters are exposed for maximum flexibility.
    
    DEPRECATED: Use ImmutableConfig instead.
    """
    
    # ========== Network Configuration ==========
    N_POSITIONS: int = 25
    GRAPH_TYPE: str = "barabasi_albert"  # barabasi_albert, watts_strogatz, erdos_renyi, custom
    GRAPH_M: int = 2  # For Barabási-Albert: edges to attach
    GRAPH_K: int = 4  # For Watts-Strogatz: nearest neighbors
    GRAPH_P: float = 0.1  # For Watts-Strogatz: rewiring probability
    GRAPH_P_ERDOS: float = 0.1  # For Erdős-Rényi: edge probability
    
    # ========== Position Configuration ==========
    CAPACITY: float = 1.0
    RESISTANCE: float = 0.1
    P_MAX: float = 1.0
    T_RECOVERY: int = 10
    FAILURE_THRESHOLD: float = 2.0  # Congestion level causing failure
    REQ_INITIAL_DIST: str = "uniform"  # uniform, normal, beta, clustered, custom
    REQ_DRIFT_VAR: float = 0.0  # Per-tick variance; 0 = static
    REQ_DRIFT_MEAN_REVERSION: float = 0.0  # Ornstein-Uhlenbeck mean reversion rate
    REQ_CUSTOM_VALUES: Optional[list] = None  # Custom requirement values
    
    # ========== Movement Configuration ==========
    MOVEMENT_TYPE: str = "random_walk"  # random_walk, greedy_perceived, custom
    STAY_PROB: float = 0.25
    
    # ========== Population & Initialization ==========
    N_FACTIONS: int = 60
    INIT_MODE: str = "fair"  # fair, adversarial, clustered, from_file
    INCUMBENT_SHARE: float = 0.0  # Fraction of total capital held by incumbents
    INCUMBENT_AGENDA: float = 0.85  # Shared agenda value for incumbents
    INCUMBENT_SIZE: int = 10  # Number of incumbent factions
    AGENDA_DIST_MEAN: float = 0.5
    AGENDA_DIST_STD: float = 0.2
    
    # ========== Economic Configuration ==========
    OVERHEAD: float = 0.008
    DRAW: float = 0.05  # Base resource draw per tick
    YIELD: float = 0.15  # Yield coefficient for fit
    WIN_COST: float = 0.03  # Fraction of own capital
    LOSE_COST: float = 0.008  # Fraction of own capital
    
    # ========== Contest Configuration ==========
    BID_FORMULA: str = "multiplicative"  # multiplicative, additive, ratio
    ALPHA: float = 0.5  # 0 = pure capital, 1 = pure fit
    CONTEST_SELECTION: str = "weakest"  # weakest, random, fittest
    
    # ========== Contagion & Perception ==========
    MU: float = 0.0  # Contagion probability
    LAMBDA_IMITATE: float = 0.3  # Imitation strength
    CONTAGION_TRIGGER: str = "loss_only"  # loss_only, any_contest
    NOISE: float = 0.0  # Perceptual noise (Gaussian std)
    
    # ========== Simulation Controls ==========
    N_TICKS: int = 10000
    RECORD_INTERVAL: int = 10
    N_TRIALS: int = 30  # Default for sweeps
    RANDOM_SEED: int = 42
    EARLY_STOP: bool = True  # Stop on monoculture/extinction
    MONOCULTURE_THRESHOLD: float = 0.95  # Fraction for monoculture
    
    # ========== Output Configuration ==========
    OUTPUT_DIR: str = "data/runs"
    SAVE_PARQUET: bool = True
    SAVE_JSON_SUMMARY: bool = True
    HASH_CHAIN_LOG: bool = True
    VERBOSE: bool = False

    # ========== Theory Configuration ==========
    THEORY: str = "classical"  # classical, marxist, behavioral, institutionalist, evolutionary
    HETEROGENEOUS_THEORIES: bool = False  # Enable per-agent theory assignment
    THEORY_DISTRIBUTION: str = "uniform"  # uniform, weighted, clustered (for heterogeneous mode)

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

    # ========== Heterogeneous Agent Configuration (New) ==========
    # Per-agent theory assignment (when HETEROGENEOUS_THEORIES=True)
    AGENT_THEORY_WEIGHTS: dict = field(default_factory=lambda: {
        'classical': 0.4,      # Market rationalists
        'marxist': 0.2,        # Class-conscious agents
        'behavioral': 0.3,     # Bounded rationality agents
        'institutionalist': 0.1  # Rules-focused agents
    })

    # ========== Position Sector Configuration (New) ==========
    # Sector types for heterogeneous positions
    POSITION_SECTORS_ENABLED: bool = False  # Enable sector-based position types
    SECTOR_INFLUENCE_WEIGHTS: dict = field(default_factory=lambda: {
        'finance': 4.0,       # High systemic influence
        'tech': 3.0,          # High innovation, moderate influence
        'media': 2.5,         # Cultural influence
        'manufacturing': 1.5, # Moderate influence, stable
        'academia': 1.0,      # Low direct influence, high knowledge
        'government': 3.5,    # High regulatory influence
        'energy': 2.0,        # Infrastructure influence
        'healthcare': 2.0,    # Social stability influence
    })
    SECTOR_VOLATILITY: dict = field(default_factory=lambda: {
        'finance': 0.3,
        'tech': 0.4,
        'media': 0.5,
        'manufacturing': 0.1,
        'academia': 0.15,
        'government': 0.2,
        'energy': 0.15,
        'healthcare': 0.1,
    })
    SECTOR_CAPITAL_IMPORTANCE: dict = field(default_factory=lambda: {
        'finance': 0.8,
        'tech': 0.3,
        'media': 0.2,
        'manufacturing': 0.6,
        'academia': 0.1,
        'government': 0.5,
        'energy': 0.7,
        'healthcare': 0.4,
    })
    SECTOR_DISTRIBUTION: str = "realistic"  # realistic, uniform, custom

    # ========== Cultural Currents Configuration (New) ==========
    # Multiple independent cultural/economic currents
    CULTURAL_CURRENTS_ENABLED: bool = False  # Enable multiple cultural currents
    CULTURAL_CURRENTS: dict = field(default_factory=lambda: {
        'populism': {'strength': 0.3, 'direction': 'anti_establishment'},
        'technocracy': {'strength': 0.5, 'direction': 'expertise'},
        'nationalism': {'strength': 0.4, 'direction': 'protectionist'},
        'globalism': {'strength': 0.6, 'direction': 'integration'},
    })
    CURRENT_DRIFT_RATE: float = 0.01  # How fast currents change per tick
    AGENT_CURRENT_SENSITIVITY_RANGE: tuple = field(default_factory=lambda: (0.0, 1.0))  # Min/max sensitivity

    # ========== Social Mechanics Parameters ==========
    # Identity and agenda dynamics
    IDENTITY_STRENGTH: float = 0.5  # Resistance to agenda change [0-1]

    # Network formation
    HOMOPHILY_STRENGTH: float = 0.3  # Preference for similar neighbors [0-1]

    # Contest dynamics
    CONTEST_FREQUENCY: float = 0.1  # Probability of contest per tick per position [0-1]

    # Information asymmetry
    CAPITAL_VISIBILITY: float = 0.7  # Transparency of capital [0-1]

    # Entry/exit dynamics
    ENTRY_COST: float = 0.5  # Capital required to enter system
    EXIT_BARRIER: float = 0.2  # Fraction of capital lost on exit [0-1]

    # Social capital and reputation
    SOCIAL_CAPITAL_WEIGHT: float = 0.0  # Reputation weight in contests [0-1]
    SOCIAL_CAPITAL_DECAY: float = 0.98  # Per-tick reputation decay [0-1]
    SOCIAL_CAPITAL_WIN_BONUS: float = 0.1  # Reputation gain from winning
    SOCIAL_CAPITAL_LOSS_PENALTY: float = 0.15  # Reputation loss from losing

    # Contagion dynamics
    CONTAGION_STATUS_BIAS: float = 0.2  # Status-weighted imitation bias [0-1]

    # Memory and learning
    MEMORY_DECAY: float = 0.9  # Outcome memory persistence [0-1]

    # System legitimacy
    SYSTEM_LEGITIMACY: float = 0.5  # Baseline institutional trust [0-1]
    LEGITIMACY_SENSITIVITY: float = 0.1  # How outcomes affect legitimacy [0-1]

    # ========== Resource Node Mechanics ==========
    # Resource model toggle
    RESOURCE_MODEL_ENABLED: bool = True  # Enable resource-based yield model (default True for immediate specialization effects)

    # Congestion model type
    CONGESTION_TYPE: str = "binary"  # binary, graded, competitive

    # Graded congestion parameters
    CONGESTION_DIMINISHING_RETURN: float = 0.3  # Yield reduction per additional occupant
    CONGESTION_SOFT_CAPACITY: float = 2.0  # Occupancy where diminishing returns begin

    # Competitive congestion parameters
    CONGESTION_COMPETITION_INTENSITY: float = 1.0  # How fiercely occupants compete

    # Resource availability
    RESOURCE_AVAILABILITY_MODE: str = "infinite"  # infinite, finite, regenerating
    RESOURCE_INITIAL_STOCK: float = 100.0  # For finite/regenerating modes
    RESOURCE_REGENERATION_RATE: float = 0.1  # Per-tick recovery (regenerating mode)
    RESOURCE_DEPLETION_THRESHOLD: float = 0.1  # Stock level where extraction becomes difficult

    # Resource specialization
    RESOURCE_SPECIALIZATION_STRENGTH: float = 0.5  # How much specialization affects yield [0-1]
    # At 0.0: any faction can extract from any node equally
    # At 1.0: only perfectly matched factions can extract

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

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Config':
        """Create config from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
    
    @classmethod
    def from_json(cls, path: str) -> 'Config':
        """Load config from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def to_json(self, path: str) -> None:
        """Save config to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate()
    
    def _validate(self):
        """Validate configuration ranges and constraints."""
        assert 0 <= self.ALPHA <= 1, "ALPHA must be in [0, 1]"
        assert 0 <= self.MU <= 1, "MU must be in [0, 1]"
        assert 0 <= self.LAMBDA_IMITATE <= 1, "LAMBDA_IMITATE must be in [0, 1]"
        assert 0 <= self.STAY_PROB <= 1, "STAY_PROB must be in [0, 1]"
        assert 0 <= self.NOISE, "NOISE must be non-negative"
        assert 0 <= self.REQ_DRIFT_VAR, "REQ_DRIFT_VAR must be non-negative"
        assert 0 <= self.REQ_DRIFT_MEAN_REVERSION <= 1, "Mean reversion must be in [0, 1]"
        assert self.N_POSITIONS > 0, "N_POSITIONS must be positive"
        assert self.N_FACTIONS > 0, "N_FACTIONS must be positive"
        assert self.N_TICKS > 0, "N_TICKS must be positive"
        assert self.RECORD_INTERVAL > 0, "RECORD_INTERVAL must be positive"
        
        valid_graphs = {"barabasi_albert", "watts_strogatz", "erdos_renyi", "custom"}
        assert self.GRAPH_TYPE in valid_graphs, f"GRAPH_TYPE must be one of {valid_graphs}"
        
        valid_bids = {"multiplicative", "additive", "ratio"}
        assert self.BID_FORMULA in valid_bids, f"BID_FORMULA must be one of {valid_bids}"
        
        valid_inits = {"fair", "adversarial", "clustered", "from_file"}
        assert self.INIT_MODE in valid_inits, f"INIT_MODE must be one of {valid_inits}"
        
        valid_movements = {"random_walk", "greedy_perceived", "custom"}
        assert self.MOVEMENT_TYPE in valid_movements, f"MOVEMENT_TYPE must be one of {valid_movements}"

        valid_theories = {"classical", "marxist", "behavioral", "institutionalist", "evolutionary"}
        assert self.THEORY in valid_theories, f"THEORY must be one of {valid_theories}"

        # Validate theory-specific parameters
        assert 0 <= self.MARXIST_EXPLOITATION_RATE <= 1, "MARXIST_EXPLOITATION_RATE must be in [0, 1]"
        assert 0 <= self.MARXIST_MOBILITY_RATE <= 0.5, "MARXIST_MOBILITY_RATE must be in [0, 0.5]"
        assert 0.5 <= self.MARXIST_REVOLUTION_THRESHOLD <= 1, "MARXIST_REVOLUTION_THRESHOLD must be in [0.5, 1]"
        assert 0 <= self.MARXIST_SOLIDARITY_BONUS <= 1, "MARXIST_SOLIDARITY_BONUS must be in [0, 1]"
        assert 0.05 <= self.MARXIST_INITIAL_CAPITALIST_FRACTION <= 0.5, "MARXIST_INITIAL_CAPITALIST_FRACTION must be in [0.05, 0.5]"

        assert 1 <= self.BEHAVIORAL_LOSS_AVERSION <= 5, "BEHAVIORAL_LOSS_AVERSION must be in [1, 5]"
        assert 0 <= self.BEHAVIORAL_ANCHOR_STRENGTH <= 1, "BEHAVIORAL_ANCHOR_STRENGTH must be in [0, 1]"
        assert 0 <= self.BEHAVIORAL_HERDING_TENDENCY <= 1, "BEHAVIORAL_HERDING_TENDENCY must be in [0, 1]"
        assert 1 <= self.BEHAVIORAL_OVERCONFIDENCE <= 3, "BEHAVIORAL_OVERCONFIDENCE must be in [1, 3]"
        assert 0 <= self.BEHAVIORAL_STATUS_QUO_BIAS <= 0.5, "BEHAVIORAL_STATUS_QUO_BIAS must be in [0, 0.5]"
        assert 0 <= self.BEHAVIORAL_RECENCY_WEIGHT <= 1, "BEHAVIORAL_RECENCY_WEIGHT must be in [0, 1]"

        # Validate social mechanics parameters
        assert 0 <= self.IDENTITY_STRENGTH <= 1, "IDENTITY_STRENGTH must be in [0, 1]"
        assert 0 <= self.HOMOPHILY_STRENGTH <= 1, "HOMOPHILY_STRENGTH must be in [0, 1]"
        assert 0 <= self.CONTEST_FREQUENCY <= 1, "CONTEST_FREQUENCY must be in [0, 1]"
        assert 0 <= self.CAPITAL_VISIBILITY <= 1, "CAPITAL_VISIBILITY must be in [0, 1]"
        assert self.ENTRY_COST >= 0, "ENTRY_COST must be non-negative"
        assert 0 <= self.EXIT_BARRIER <= 1, "EXIT_BARRIER must be in [0, 1]"
        assert 0 <= self.SOCIAL_CAPITAL_WEIGHT <= 1, "SOCIAL_CAPITAL_WEIGHT must be in [0, 1]"
        assert 0 <= self.SOCIAL_CAPITAL_DECAY <= 1, "SOCIAL_CAPITAL_DECAY must be in [0, 1]"
        assert 0 <= self.SOCIAL_CAPITAL_WIN_BONUS <= 1, "SOCIAL_CAPITAL_WIN_BONUS must be in [0, 1]"
        assert 0 <= self.SOCIAL_CAPITAL_LOSS_PENALTY <= 1, "SOCIAL_CAPITAL_LOSS_PENALTY must be in [0, 1]"
        assert 0 <= self.CONTAGION_STATUS_BIAS <= 1, "CONTAGION_STATUS_BIAS must be in [0, 1]"
        assert 0 <= self.MEMORY_DECAY <= 1, "MEMORY_DECAY must be in [0, 1]"
        assert 0 <= self.SYSTEM_LEGITIMACY <= 1, "SYSTEM_LEGITIMACY must be in [0, 1]"
        assert 0 <= self.LEGITIMACY_SENSITIVITY <= 1, "LEGITIMACY_SENSITIVITY must be in [0, 1]"

        # Validate resource mechanics parameters
        valid_congestion_types = {"binary", "graded", "competitive"}
        assert self.CONGESTION_TYPE in valid_congestion_types, \
            f"CONGESTION_TYPE must be one of {valid_congestion_types}"
        assert 0 <= self.CONGESTION_DIMINISHING_RETURN <= 1, \
            "CONGESTION_DIMINISHING_RETURN must be in [0, 1]"
        assert self.CONGESTION_SOFT_CAPACITY > 0, \
            "CONGESTION_SOFT_CAPACITY must be positive"
        assert self.CONGESTION_COMPETITION_INTENSITY >= 0, \
            "CONGESTION_COMPETITION_INTENSITY must be non-negative"

        valid_resource_modes = {"infinite", "finite", "regenerating"}
        assert self.RESOURCE_AVAILABILITY_MODE in valid_resource_modes, \
            f"RESOURCE_AVAILABILITY_MODE must be one of {valid_resource_modes}"
        assert self.RESOURCE_INITIAL_STOCK > 0, \
            "RESOURCE_INITIAL_STOCK must be positive"
        assert 0 <= self.RESOURCE_REGENERATION_RATE <= 1, \
            "RESOURCE_REGENERATION_RATE must be in [0, 1]"
        assert 0 < self.RESOURCE_DEPLETION_THRESHOLD < 1, \
            "RESOURCE_DEPLETION_THRESHOLD must be in (0, 1)"
        assert 0 <= self.RESOURCE_SPECIALIZATION_STRENGTH <= 1, \
            "RESOURCE_SPECIALIZATION_STRENGTH must be in [0, 1]"

        # Validate strategic learning parameters (experimental)
        assert 0 <= self.LEARNING_RATE <= 1, "LEARNING_RATE must be in [0, 1]"
        assert 0 <= self.DISCOUNT_FACTOR <= 1, "DISCOUNT_FACTOR must be in [0, 1]"
        assert 0 <= self.EPSILON <= 1, "EPSILON must be in [0, 1]"
        assert 0 <= self.EXPLORATION_DECAY <= 1, "EXPLORATION_DECAY must be in [0, 1]"
        assert self.STRATEGIC_MEMORY_SIZE > 0, "STRATEGIC_MEMORY_SIZE must be positive"

    @staticmethod
    def from_immutable(immutable: 'ImmutableConfig') -> 'Config':
        """
        Create a mutable Config from an ImmutableConfig.
        
        This is used for backward compatibility when code expects mutable Config.
        
        Args:
            immutable: ImmutableConfig instance to convert
            
        Returns:
            New mutable Config instance with same values
        """
        # Get all fields from the immutable config
        from dataclasses import fields
        kwargs = {}
        for f in fields(immutable):
            value = getattr(immutable, f.name)
            # Convert tuple back to list for REQ_CUSTOM_VALUES compatibility
            if f.name == 'REQ_CUSTOM_VALUES' and value is not None:
                value = list(value)
            kwargs[f.name] = value
        return Config(**kwargs)


# Factory functions - create new instances instead of using global singleton

def new_config(**kwargs) -> Config:
    """
    Create a new Config instance.
    
    Usage:
        cfg = new_config(ALPHA=0.7, MU=0.2)
    
    Returns:
        New Config instance with specified values
    """
    return Config(**kwargs)


def default_config() -> Config:
    """
    Get a new default configuration instance.
    
    Returns:
        New Config instance with default values
    """
    return Config()


# Deprecated: Default configuration instance (use new_config() instead)
DEFAULT_CONFIG = Config()
