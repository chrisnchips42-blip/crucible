# CRUCIBLE Architecture Reference

## Overview

CRUCIBLE (Competitive Resource Utilization Convergence In Bounded Load Environments) is a modular multi-agent simulation framework for studying network competition dynamics.

## Package Structure

```
crucible/
├── __init__.py          # Main package exports
├── config/              # Configuration system
│   ├── __init__.py
│   ├── config.py        # Legacy mutable Config (deprecated)
│   ├── config_new.py    # ImmutableConfig (preferred)
│   ├── presets.py       # Pre-built configurations
│   └── yaml_loader.py   # YAML config loading
├── core/                # Core simulation engine
│   ├── __init__.py
│   ├── model.py         # Main orchestrator
│   ├── entities.py      # Position, Faction classes
│   ├── mechanics.py     # Contest, Contagion mechanics
│   └── events.py        # Event bus system
├── experiments/         # Experiment running
│   ├── __init__.py
│   ├── runner.py        # ExperimentRunner
│   └── sweep.py         # ParameterSweep
├── analysis/            # Analysis and visualization
│   ├── __init__.py
│   ├── analyzer.py      # Basic analysis
│   ├── advanced.py      # Statistical analysis (Gini, power analysis)
│   ├── bayesian.py      # Bayesian analysis
│   ├── calibration.py   # Empirical calibration
│   ├── visualization.py # Visualization tools
│   └── report.py        # Auto-reporting
├── theories/            # Behavioral modifier plugins
│   ├── __init__.py
│   ├── base.py          # TheoryPlugin base class
│   ├── classical.py     # Classical modifier (baseline)
│   ├── marxist.py       # Marxist modifier plugin
│   └── behavioral.py    # Behavioral modifier plugin
├── extensions/          # Optional modifier layers
│   ├── __init__.py
│   ├── dynamic_network.py
│   └── multidimensional.py
├── plugins/             # Plugin system
│   ├── __init__.py
│   ├── plugin_system.py
│   └── example_hegemon.py
├── utils/               # Utilities
│   ├── __init__.py
│   ├── logging.py
│   └── checkpoint.py
└── tests/               # Test suite
    ├── __init__.py
    └── test_all.py
```

## Core Components

### Configuration (`crucible.config`)

**Preferred: `ImmutableConfig`**
```python
from crucible import ImmutableConfig, ConfigBuilder

# Direct creation
cfg = ImmutableConfig(ALPHA=0.7, MU=0.2)

# Builder pattern
cfg = ConfigBuilder().update(ALPHA=0.7).build()

# Builder with base config
cfg2 = ConfigBuilder(base=cfg).update(MU=0.2).build()
```

**Deprecated: `Config` (mutable)**
```python
from crucible import Config
cfg = Config(ALPHA=0.7, MU=0.2)  # Works, but deprecated
```

### Model (`crucible.core.model`)

The `Model` class orchestrates the simulation:
- Manages positions, factions, and network topology
- Coordinates contest and contagion mechanics
- Integrates with event bus for state changes
- Supports behavioral modifier plugins
- Thread-safe operations

```python
from crucible import Model, ImmutableConfig

cfg = ImmutableConfig(N_TICKS=1000, ALPHA=0.7)
model = Model(cfg)
model.run()
```

### Entities (`crucible.core.entities`)

**Position**: Network node that factions compete for
- Thread-safe with RLock
- Event callbacks for state changes
- Dataclass snapshots via `PositionState`

**Faction**: Agent competing for positions
- Thread-safe capital and agenda management
- Event emission for capital/agenda changes
- Q-learning support (with extensions)

### Mechanics (`crucible.core.mechanics`)

**Contest**: Resolves competition between factions
- Uses `ModelProtocol` for dependency injection
- Returns `ContestResult` dataclass

**Contagion**: Handles imitation and spread
- Configurable trigger modes
- Perception noise support

### Events (`crucible.core.events`)

Event bus system for decoupled state management:
```python
from crucible.core.events import EventBus, EventType, get_event_bus

# Get global event bus
bus = get_event_bus()

# Subscribe to events
@bus.subscribe(EventType.CAPITAL_CHANGED)
def on_capital_change(event):
    print(f"Faction {event.faction_id} capital changed")

# Events are emitted automatically by entities
```

### Experiments (`crucible.experiments`)

**ExperimentRunner**: Run single experiments with full logging
```python
from crucible import ExperimentRunner, ImmutableConfig

cfg = ImmutableConfig(N_TICKS=500)
runner = ExperimentRunner(cfg)
results = runner.run()
```

**ParameterSweep**: Run parameter sweeps
```python
from crucible import ParameterSweep

sweep = ParameterSweep(cfg, param_grid={'ALPHA': [0.3, 0.5, 0.7]})
results = sweep.run()
```

### Analysis (`crucible.analysis`)

- **Analyzer**: Basic statistical analysis
- **StatisticalAnalyzer**: Power analysis, effect sizes, Gini coefficient
- **BayesianResult**: Bayesian inference results
- **Visualization**: Plotting and phase diagrams
- **EmpiricalCalibrator**: Calibration to real data

### Behavioral Modifier Plugins (`crucible.theories`)

Plugin system for behavioral modifications:
- **Classical**: Baseline behavior (no modifications)
- **Marxist**: Class-based parameter adjustments
- **Behavioral**: Loss aversion, anchoring, herding parameters

```python
from crucible import TheoryManager, get_theory

manager = TheoryManager()
theory = get_theory('marxist')
```

## Design Patterns

### Dependency Injection

Mechanics use protocols to avoid circular dependencies:
```python
class ModelProtocol(Protocol):
    tick: int
    def record_outcome(self, faction_id: int, outcome: float) -> None: ...
    @property
    def system_legitimacy(self) -> float: ...

class Contest:
    def resolve(self, challenger, defender, position, model: ModelProtocol):
        ...
```

### Event Bus

All state changes emit events for decoupled observation:
```python
@dataclass
class CapitalChangedEvent(Event):
    faction_id: int
    old_capital: float
    new_capital: float
    reason: str
```

### Immutable Configuration

`ImmutableConfig` uses `frozen=True` dataclass:
- Thread-safe by design
- Can't be accidentally modified
- Use `ConfigBuilder` for modifications:
```python
new_cfg = ConfigBuilder(base=cfg).with_params(ALPHA=0.8).build()
```

## Extension Points

1. **Behavioral Modifiers**: Extend `TheoryPlugin` base class
2. **Plugins**: Use `register_plugin()` for custom agents
3. **Extensions**: Optional modules for additional features
4. **Events**: Subscribe to event bus for custom logging/analysis

## Thread Safety

- All entities use `threading.RLock`
- Configuration is immutable (preferred) or validated
- Event bus is thread-safe
- Model supports concurrent access

## Testing

Run tests with:
```bash
python -m pytest crucible/tests/
# or
python crucible/tests/test_all.py
```

## Migration

See `docs/MIGRATION.md` for upgrading from legacy code.
