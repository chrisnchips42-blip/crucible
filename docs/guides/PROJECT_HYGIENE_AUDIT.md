# CRUCIBLE Code Audit

**Date:** March 1, 2026

## Structure

```
crucible/
├── config/
│   ├── config.py          # Configuration (mutable and immutable)
│   ├── config_new.py      # ImmutableConfig + ConfigBuilder
│   └── presets.py         # Preset configurations
├── core/
│   ├── entities.py        # Position, Faction (thread-safe)
│   ├── mechanics.py       # Contest, Contagion
│   ├── model.py           # Model orchestrator
│   └── events.py          # Event system
├── theories/
│   ├── base.py            # TheoryPlugin, TheoryManager
│   ├── classical.py       # Classical theory
│   ├── marxist.py         # Marxist theory
│   └── behavioral.py      # Behavioral theory
├── plugins/
│   └── plugin_system.py   # Plugin discovery
├── experiments/
│   └── runner.py          # ExperimentRunner, ParameterSweep
├── analysis/
│   ├── analyzer.py        # Statistical analysis
│   └── export.py          # Export managers
└── tests/
    └── test_all.py        # Test suite
```

## Architecture

### Dependency Injection

Singletons replaced with factory functions:

```python
# Preferred
from crucible.theories import create_theory_manager
tm = create_theory_manager()
model = Model(cfg, theory_manager=tm)

# Backward compatible
from crucible.theories import get_theory
theory = get_theory("classical")
```

### Event System

State changes emit immutable events:

```python
from crucible.core.events import EventBus, EventType

bus = EventBus()
bus.subscribe(EventType.CAPITAL_CHANGED, handler)
```

### Thread Safety

All shared mutable state uses reentrant locks:
- `Faction._lock`: Protects capital, agenda
- `Position._lock`: Protects occupants, resources
- `Model._lock`: Protects step execution

## Files

| File | Purpose |
|------|---------|
| `crucible/core/entities.py` | Position, Faction classes |
| `crucible/core/model.py` | Model orchestrator |
| `crucible/core/mechanics.py` | Contest, Contagion |
| `crucible/core/events.py` | Event system |
| `crucible/config/config.py` | Mutable Config |
| `crucible/config/config_new.py` | ImmutableConfig |

## Archive

The `archive/` directory contains superseded code and experiments.
