"""CRUCIBLE Extensions Package

Optional extensions for advanced features:
- Strategic agents (Q-learning, adaptive, coalition)
- Strategic learning (short-term memory, Q-learning for movement/bidding)
- Empirical calibration (scipy.optimize for parameter fitting)
- Multi-dimensional agendas
- Dynamic network evolution
- Policy shocks and entry/exit dynamics

All extensions are OFF by default to maintain core model simplicity.

WARNING: Strategic learning and calibration are EXPERIMENTAL features.
They turn the toy model into a more complex simulator. Reproducibility
and simplicity are reduced.
"""

from .strategic_agents import (
    StrategicFaction, QLearningFaction, AdaptiveFaction,
    CoalitionFaction, MetaStrategyFaction, create_strategic_faction,
    QLearningConfig,
)
from .strategic_learning import (
    StrategicFaction as StrategicLearningFaction,
    StrategicTheoryPlugin, StrategicConfig,
    create_strategic_faction as create_strategic_learning_faction,
    get_strategic_plugin,
)
from .calibration import (
    CalibrationEngine, CalibrationConfig, CalibrationTarget,
    CalibrationExperimentRunner, calibrate_to_csv,
)
from .multidimensional import (
    MultiDimensionalConfig, MultiDimensionalPosition,
    MultiDimensionalFaction, MultiDimensionalModel,
    create_correlated_agendas, analyze_dimension_importance,
)
from .dynamic_network import (
    DynamicNetwork, DynamicNetworkConfig, DemocracyLayer,
    create_dynamic_network,
)
from .policy_shocks import (
    PolicyShock, PolicyShockSystem, ShockType,
    EntryExitConfig, EntryExitManager, RevoltMechanic,
    create_tax_increase_shock, create_subsidy_shock,
    create_revolt_shock, create_pandemic_shock,
    create_resource_boom_shock, create_regulatory_reform_shock,
)

__all__ = [
    # Learning agents (optional extensions)
    'StrategicFaction', 'QLearningFaction', 'AdaptiveFaction',
    'CoalitionFaction', 'MetaStrategyFaction', 'create_strategic_faction',
    'QLearningConfig',
    # Strategic learning (experimental)
    'StrategicLearningFaction', 'StrategicTheoryPlugin', 'StrategicConfig',
    'create_strategic_learning_faction', 'get_strategic_plugin',
    # Empirical calibration (experimental)
    'CalibrationEngine', 'CalibrationConfig', 'CalibrationTarget',
    'CalibrationExperimentRunner', 'calibrate_to_csv',
    # Multi-dimensional
    'MultiDimensionalConfig', 'MultiDimensionalPosition',
    'MultiDimensionalFaction', 'MultiDimensionalModel',
    'create_correlated_agendas', 'analyze_dimension_importance',
    # Dynamic network
    'DynamicNetwork', 'DynamicNetworkConfig', 'DemocracyLayer',
    'create_dynamic_network',
    # Policy shocks and entry/exit
    'PolicyShock', 'PolicyShockSystem', 'ShockType',
    'EntryExitConfig', 'EntryExitManager', 'RevoltMechanic',
    'create_tax_increase_shock', 'create_subsidy_shock',
    'create_revolt_shock', 'create_pandemic_shock',
    'create_resource_boom_shock', 'create_regulatory_reform_shock',
]
