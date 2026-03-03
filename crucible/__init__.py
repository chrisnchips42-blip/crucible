"""
CRUCIBLE: Competitive Resource Utilization Convergence
In Bounded Load Environments

A modular, parameterized, open-source multi-agent simulation framework
for studying network competition dynamics in discrete-time environments.

CRUCIBLE is a toy model useful for exploring boundary conditions.
It is not predictive of any real-world system.

Features:
- Core simulation with full parameterization
- Optional learning agent extensions (Q-learning, adaptive)
- Multi-dimensional agenda support
- Bayesian statistics and power analysis
- Empirical calibration tools
- Experiment checkpointing and resumption
- Visualization and auto-reporting
- Behavioral modifier plugins (Marxist, Behavioral, etc.)

Configuration:
    Use ImmutableConfig for new code (preferred):
        from crucible import ImmutableConfig, ConfigBuilder
        cfg = ImmutableConfig(ALPHA=0.7, MU=0.2)

    Or use the builder pattern:
        cfg = ConfigBuilder().update(ALPHA=0.7).build()

    Legacy Config is deprecated but still available for backward compatibility.

Note:
    Agents in the core model do not possess memory or strategic behavior.
    "Theory" plugins are behavioral modifiers, not distinct paradigms.
"""

__author__ = "Chris Hildebrand"

# Core - ImmutableConfig is preferred
from .config import (
    ImmutableConfig,      # Preferred: immutable configuration
    ConfigBuilder,        # Builder pattern for ImmutableConfig
    create_config,        # Factory for ImmutableConfig
    
    # Legacy (deprecated, but available for backward compatibility)
    Config,               
    DEFAULT_CONFIG,       
    load_yaml_config,
    new_config,
)

from .core import Model, Position, Faction, Contest, Contagion

# Experiments
from .experiments import ExperimentRunner, run_experiment, ParameterSweep

# Analysis
from .analysis import (
    Analyzer, analyze_experiment,
    AdvancedAnalyzer, BayesianResult, PowerAnalysisResult,
    Visualization, create_visualization,
)

# Theories
from .theories import TheoryPlugin, TheoryManager, get_theory

# Extensions (optional imports)
try:
    from .extensions import (
        StrategicFaction, QLearningFaction, AdaptiveFaction,
        CoalitionFaction, MultiDimensionalModel,
    )
    EXTENSIONS_AVAILABLE = True
except ImportError:
    EXTENSIONS_AVAILABLE = False

__all__ = [
    # Configuration (ImmutableConfig preferred)
    'ImmutableConfig', 'ConfigBuilder', 'create_config',
    'Config', 'DEFAULT_CONFIG', 'load_yaml_config', 'new_config',

    # Core
    'Model', 'Position', 'Faction', 'Contest', 'Contagion',

    # Theories
    'TheoryPlugin', 'TheoryManager', 'get_theory',

    # Experiments
    'ExperimentRunner', 'run_experiment', 'ParameterSweep',

    # Analysis
    'Analyzer', 'analyze_experiment',
    'AdvancedAnalyzer', 'BayesianResult', 'PowerAnalysisResult',
    'Visualization', 'create_visualization',

    # Extensions
    'StrategicFaction', 'QLearningFaction', 'AdaptiveFaction',
    'CoalitionFaction', 'MultiDimensionalModel',
    'EXTENSIONS_AVAILABLE',
]
