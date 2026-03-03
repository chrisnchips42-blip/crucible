# CRUCIBLE Migration Guide

## Overview

This guide helps you migrate from legacy CRUCIBLE code to the consolidated, modern API.

## Key Changes

### 1. Configuration: Use `ImmutableConfig`

**Before (Legacy):**
```python
from crucible import Config

cfg = Config(ALPHA=0.7, MU=0.2)
cfg.ALPHA = 0.8  # Mutable - can cause bugs!
```

**After (Modern):**
```python
from crucible import ImmutableConfig, ConfigBuilder

cfg = ImmutableConfig(ALPHA=0.7, MU=0.2)
# cfg.ALPHA = 0.8  # Error! ImmutableConfig is frozen

# To modify, use ConfigBuilder:
new_cfg = ConfigBuilder(base=cfg).update(ALPHA=0.8).build()
```

**Why:** Immutable configuration prevents hard-to-debug state issues and is thread-safe.

### 2. Deprecated Global `DEFAULT_CONFIG`

**Before:**
```python
from crucible import DEFAULT_CONFIG
cfg = DEFAULT_CONFIG  # Shared mutable state!
```

**After:**
```python
from crucible import ImmutableConfig
cfg = ImmutableConfig()  # Create fresh instance
# or
from crucible.config import new_config
cfg = new_config()  # Legacy but isolated
```

### 3. Legacy Files Removed

The following files have been removed (they weren't being used):
- `crucible/core/model_legacy.py`
- `crucible/core/entities_legacy.py`
- `crucible/core/mechanics_legacy.py`

If you were importing from these, update to:
```python
from crucible.core.model import Model
from crucible.core.entities import Position, Faction
from crucible.core.mechanics import Contest, Contagion
```

### 4. Event Bus Integration

**Before:**
```python
model = Model(cfg)
model.event_log.append({...})  # Manual logging
```

**After:**
```python
from crucible.core.events import get_event_bus, EventType

bus = get_event_bus()

@bus.subscribe(EventType.CAPITAL_CHANGED)
def log_change(event):
    print(f"Capital changed: {event}")

model = Model(cfg)  # Events emitted automatically
```

### 5. Behavioral Modifier Plugins

**Before:**
```python
# Modifier logic was scattered
```

**After:**
```python
from crucible import TheoryManager, get_theory

manager = TheoryManager()
theory = get_theory('marxist')  # or 'classical', 'behavioral'

# Use in model
model = Model(cfg, theory_manager=manager)
```

**Note:** These are behavioral modifier plugins, not distinct paradigms. They adjust parameters, not fundamental behavior.

## Step-by-Step Migration

### Step 1: Update Imports

```python
# Old
from crucible.config.config import Config
from crucible.core.model import Model

# New (preferred)
from crucible import ImmutableConfig, Model

# Or with builder
from crucible import ConfigBuilder, Model
```

### Step 2: Replace Config Creation

```python
# Old
cfg = Config(ALPHA=0.7, N_TICKS=1000)

# New
cfg = ImmutableConfig(ALPHA=0.7, N_TICKS=1000)

# Or with builder for complex configs
cfg = (ConfigBuilder()
    .update(ALPHA=0.7, N_TICKS=1000)
    .set('GRAPH_TYPE', 'barabasi_albert')
    .set('N_POSITIONS', 50)
    .build())
```

### Step 3: Update Model Usage

```python
# Old
cfg = Config()
model = Model(cfg)
model.system_legitimacy = 0.8  # Dynamic attribute

# New
cfg = ImmutableConfig()
model = Model(cfg)
# system_legitimacy is now explicit attribute
```

### Step 4: Use Event Bus (Optional but Recommended)

```python
from crucible.core.events import get_event_bus, EventType

bus = get_event_bus()

# Subscribe to events
@bus.subscribe(EventType.FACTION_EXTINCT)
def handle_extinction(event):
    print(f"Faction {event.faction_id} went extinct at tick {event.tick}")

# Events are automatically emitted by Model
```

### Step 5: Update Experiment Running

```python
# Old
from crucible.experiments.runner import ExperimentRunner
runner = ExperimentRunner(cfg)

# New (same API, but with ImmutableConfig)
from crucible import ExperimentRunner, ImmutableConfig
cfg = ImmutableConfig()
runner = ExperimentRunner(cfg)
```

## Backward Compatibility

The legacy `Config` class is still available but deprecated:
```python
from crucible import Config  # Works, but shows deprecation warning
```

You'll see a `DeprecationWarning` when importing. Update at your convenience.

## Common Patterns

### Creating Modified Configurations

```python
# Old
cfg = Config()
cfg.ALPHA = 0.8
cfg.MU = 0.2

# New
base_cfg = ImmutableConfig()
cfg = ConfigBuilder(base=base_cfg).with_params(
    ALPHA=0.8,
    MU=0.2
).build()

# Or directly
cfg = ImmutableConfig(ALPHA=0.8, MU=0.2)
```

### Parameter Sweeps

```python
# Old
from crucible.experiments.sweep import ParameterSweep
sweep = ParameterSweep(cfg, {'ALPHA': [0.3, 0.5, 0.7]})

# New (same API)
from crucible import ParameterSweep, ImmutableConfig
cfg = ImmutableConfig()
sweep = ParameterSweep(cfg, {'ALPHA': [0.3, 0.5, 0.7]})
```

### YAML Configuration

```python
# Old
from crucible.config.yaml_loader import load_yaml_config
cfg = load_yaml_config('config.yaml')

# New (same API, returns dict for ImmutableConfig)
from crucible.config import load_yaml_config
cfg_dict = load_yaml_config('config.yaml')
cfg = ImmutableConfig(**cfg_dict)
```

## Testing After Migration

1. **Run imports test:**
   ```bash
   python3 -c "from crucible import ImmutableConfig, Model; print('OK')"
   ```

2. **Run existing tests:**
   ```bash
   python3 crucible/tests/test_all.py
   ```

3. **Run your experiments:**
   ```bash
   python3 your_experiment.py
   ```

## Troubleshooting

### Error: `ImmutableConfig` is frozen

**Problem:** Trying to modify `ImmutableConfig` after creation.

**Solution:** Use `ConfigBuilder`:
```python
# Wrong
cfg.ALPHA = 0.8  # Error!

# Right
cfg = ConfigBuilder(base=cfg).with_params(ALPHA=0.8).build()
```

### Warning: Deprecation warning for `Config`

**Problem:** Using legacy mutable `Config`.

**Solution:** Migrate to `ImmutableConfig` (see above). The warning can be suppressed temporarily:
```python
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning, module='crucible')
```

### Error: Missing legacy module

**Problem:** Importing from removed legacy files.

**Solution:** Update imports:
```python
# Wrong
from crucible.core.model_legacy import Model

# Right
from crucible.core.model import Model
# or
from crucible import Model
```

## Need Help?

- See `docs/ARCHITECTURE.md` for the new structure
- Check `crucible/tests/test_all.py` for usage examples
- Review `crucible_demo.py` for a complete working example
