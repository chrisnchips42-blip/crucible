# CRUCIBLE Behavioral Modifier Plugins

## Overview

Behavioral modifier plugins adjust agent behavior parameters. They do not change fundamental mechanics. Each modifier applies multiplicative adjustments to existing formulas.

## Quick Start

```python
from crucible.config.config import ImmutableConfig
from crucible.core.model import Model

# Classical modifier (baseline - no modifications)
cfg = ImmutableConfig(THEORY='classical')
model = Model(cfg)
model.run()

# Marxist modifier - class-based parameter adjustments
cfg = ImmutableConfig(
    THEORY='marxist',
    MARXIST_EXPLOITATION_RATE=0.3
)
model = Model(cfg)
model.run()

# Behavioral modifier - cognitive bias parameters
cfg = ImmutableConfig(
    THEORY='behavioral',
    BEHAVIORAL_LOSS_AVERSION=2.0
)
model = Model(cfg)
model.run()
```

## Available Modifiers

### Classical Modifier

Baseline behavior. No parameter modifications applied.

**Parameters:** None (uses standard CRUCIBLE parameters)

**Effect:** Agents compete using base bid formula and contagion mechanics.

### Marxist Modifier

Applies class-based parameter adjustments.

**Parameters:**
- `MARXIST_EXPLOITATION_RATE`: Fraction of resource yield extracted (default 0.3)
- `MARXIST_CLASS_MOBILITY`: Allow class changes (default True)
- `MARXIST_REVOLUTION_THRESHOLD`: Inequality threshold for revolution dynamics (default 0.8)

**Effect:**
- Classifies agents as capitalist/proletarian by capital threshold
- Applies exploitation rate to resource extraction
- Adds solidarity bonus for same-class interactions
- Does NOT change fundamental behavior

### Behavioral Modifier

Applies cognitive bias parameters.

**Parameters:**
- `BEHAVIORAL_LOSS_AVERSION`: Loss aversion coefficient (default 2.0)
- `BEHAVIORAL_ANCHOR_STRENGTH`: Resistance to agenda change (default 0.3)
- `BEHAVIORAL_HERDING_TENDENCY`: Imitation bias toward high-capital agents (default 0.2)

**Effect:**
- Losses weighted more heavily than gains
- Increased resistance to agenda change
- Bias toward imitating high-capital agents
- Does NOT change fundamental behavior

## Creating Custom Modifiers

```python
from crucible.theories.base import TheoryPlugin
from crucible.theories import theory_plugin

@theory_plugin
class MyModifier(TheoryPlugin):
    @property
    def name(self):
        return "my_modifier"

    def on_faction_step(self, faction, model, rng):
        # Custom parameter adjustments
        pass
```

## Heterogeneous Mode

Enable per-agent modifier assignment:

```python
cfg = ImmutableConfig(
    HETEROGENEOUS_THEORIES=True,
    AGENT_THEORY_WEIGHTS={
        'classical': 0.4,
        'marxist': 0.2,
        'behavioral': 0.3,
        'institutionalist': 0.1,
    }
)
```

## Limitations

1. Modifiers are parameter adjustments, not behavioral paradigms
2. All agents use the same underlying mechanics
3. No modifier creates fundamentally new dynamics
4. Names are labels, not theoretical commitments

## When to Use Modifiers

- **Classical**: Baseline exploration, parameter sweeps
- **Marxist**: Exploring inequality effects on competition
- **Behavioral**: Testing sensitivity to cognitive bias parameters

## Implementation Details

Modifiers implement the `TheoryPlugin` interface:

```python
class TheoryPlugin:
    def on_faction_step(self, faction, model, rng):
        """Called each tick for each faction."""
        pass
    
    def modify_bid(self, base_bid, faction, model):
        """Optional: modify bid score."""
        return base_bid
    
    def modify_contagion_prob(self, prob, winner, loser, model):
        """Optional: modify contagion probability."""
        return prob
```

See `crucible/theories/` for implementation code.
