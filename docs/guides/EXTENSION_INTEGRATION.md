# CRUCIBLE Extension Integration Guide

## Overview

This document describes how to integrate CRUCIBLE's optional extensions with each other and with the core model.

## Extension Dependencies

```
                    ┌─────────────────┐
                    │   Core Model    │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   Geopolitical  │ │     Market      │ │   Innovation    │
│    Extension    │ │   Mechanisms    │ │    Extension    │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
         └───────────────────┼───────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Policy Shocks  │
                    │   Extension     │
                    └─────────────────┘
```

## Integration Points

### 1. Innovation → Core Model (Yield)

**File:** `crucible/core/entities.py`

**Location:** `Faction.step()` method, around line 455

**Change:**
```python
# BEFORE (line 455-457):
if was_winner:
    yield_amount = cfg.YIELD * true_fit
    self.capital += yield_amount

# AFTER:
if was_winner:
    base_yield = cfg.YIELD * true_fit
    
    # Apply innovation productivity multiplier
    if hasattr(model, 'innovation_system') and model.innovation_system:
        base_yield = model.innovation_system.apply_productivity_to_yield(
            self.id, base_yield
        )
    
    # Apply market price effects
    if hasattr(model, 'market_system') and model.market_system:
        price = model.market_system.state.prices.get(self.position_id, 1.0)
        base_yield *= price
    
    self.capital += base_yield
```

### 2. Innovation → Policy Shocks (R&D Subsidies)

**File:** `crucible/extensions/policy_shocks.py`

**Location:** Add new shock type handler

**Add:**
```python
def apply_rnd_subsidy_shock(
    self,
    tick: int,
    factions: Dict[int, Faction],
    model: Any,
    magnitude: float = 0.1
) -> Dict[str, Any]:
    """
    Apply R&D subsidy shock.
    
    Integration with innovation extension.
    """
    changes = {'subsidized': [], 'amounts': []}
    
    if not hasattr(model, 'innovation_system') or not model.innovation_system:
        return changes
    
    for faction_id, faction in factions.items():
        if faction.is_extinct:
            continue
        
        # Calculate base subsidy
        base_subsidy = model.innovation_system.calculate_rnd_subsidy(faction_id)
        
        # Apply shock magnitude
        total_subsidy = base_subsidy * (1 + magnitude)
        
        faction.capital += total_subsidy
        changes['subsidized'].append(faction_id)
        changes['amounts'].append(total_subsidy)
    
    return changes
```

### 3. Market → Innovation (HHI Adjustment)

**File:** `crucible/extensions/market_mechanisms.py`

**Location:** `MarketSystem.step()` method

**Change:**
```python
# In step() method, after calculating HHI:
# Calculate market concentration
self.state.hhi = self._calculate_hhi(factions)

# Adjust for technology concentration if innovation enabled
if hasattr(model, 'innovation_system') and model.innovation_system:
    self.state.hhi = model.innovation_system.get_market_hhi_adjustment(
        self.state.hhi
    )
```

### 4. Geopolitical → Innovation (Tech Competition)

**File:** `crucible/extensions/geopolitical.py`

**Location:** Add to `GeopoliticalModel.step()`

**Add:**
```python
def _apply_tech_competition(self, factions: Dict[int, GeopoliticalFaction]) -> None:
    """
    Apply bloc-based technology competition.
    
    Factions in leading bloc get innovation bonus.
    """
    if not hasattr(self, 'innovation_system') or not self.innovation_system:
        return
    
    # Calculate bloc averages
    democratic_tech = []
    authoritarian_tech = []
    
    for faction in factions.values():
        if faction.is_extinct:
            continue
        
        tech_level = self.innovation_system.faction_states.get(
            faction.id, FactionInnovationState()
        ).technology_stock
        
        if faction.governance_position > 0.5:
            democratic_tech.append(tech_level)
        else:
            authoritarian_tech.append(tech_level)
    
    # Leading bloc gets bonus
    if democratic_tech and authoritarian_tech:
        avg_dem = np.mean(democratic_tech)
        avg_auth = np.mean(authoritarian_tech)
        
        if avg_dem > avg_auth:
            # Democratic bloc leading
            for faction in factions.values():
                if faction.governance_position > 0.5 and not faction.is_extinct:
                    if faction.id in self.innovation_system.faction_states:
                        self.innovation_system.faction_states[faction.id].innovation_streak += 1
        else:
            # Authoritarian bloc leading
            for faction in factions.values():
                if faction.governance_position <= 0.5 and not faction.is_extinct:
                    if faction.id in self.innovation_system.faction_states:
                        self.innovation_system.faction_states[faction.id].innovation_streak += 1
```

### 5. Policy Shocks → Market (Tax Effects)

**File:** `crucible/extensions/policy_shocks.py`

**Location:** `PolicyShockSystem.apply_shock()`

**Add:**
```python
elif shock['type'] == 'corporate_tax':
    # Affects market participation
    if hasattr(model, 'market_system') and model.market_system:
        for faction_id in shock.get('targets', factions.keys()):
            if faction_id in factions and not factions[faction_id].is_extinct:
                # Reduce R&D investment due to tax
                if hasattr(model, 'innovation_system'):
                    rnd = model.innovation_system.faction_states.get(
                        faction_id, FactionInnovationState()
                    ).rnd_investment
                    tax_amount = rnd * shock['magnitude']
                    factions[faction_id].capital -= tax_amount
                    model.market_system.state.tax_revenue += tax_amount
```

## Complete Integration Example

```python
from crucible import ImmutableConfig, Model
from crucible.extensions.innovation import InnovationConfig, InnovationSystem
from crucible.extensions.market_mechanisms import MarketConfig, MarketSystem
from crucible.extensions.geopolitical import GeopoliticalConfig
from crucible.extensions.policy_shocks import PolicyShockConfig, PolicyShockManager

# Create base configuration
config = ImmutableConfig(
    N_TICKS=2000,
    N_FACTIONS=60,
    N_POSITIONS=25,
    ALPHA=0.5,
    MU=0.1,
    RANDOM_SEED=42,
)

# Create model
model = Model(config, seed=42)

# Initialize extensions
innovation_config = InnovationConfig(
    enabled=True,
    innovation_regime='ai_accelerated',
    spillover_strength=0.3,
    ai_productivity_boost=0.15,
    apply_to_yield=True,  # Key: affects faction capital gains
    rnd_subsidy_rate=0.1,  # 10% R&D subsidy
)

market_config = MarketConfig(
    market_type='oligopoly',
    enabled=True,
    tax_rate=0.05,
    custom_params={'competition_type': 'cournot', 'n_firms': 5}
)

innovation_system = InnovationSystem(innovation_config)
market_system = MarketSystem(market_config)

# Attach to model
model.innovation_system = innovation_system
model.market_system = market_system

# Initialize factions in innovation system
for faction_id in model.factions:
    innovation_system.initialize_faction(faction_id)

# Run simulation with integrated extensions
for tick in range(config.N_TICKS):
    # Innovation step (affects productivity)
    innovation_summary = innovation_system.step(
        tick, list(model.factions.values()), model.positions, model.rng
    )
    
    # Market step (affects prices, HHI)
    market_summary = market_system.step(
        tick, list(model.factions.values()), model.positions, model.rng
    )
    
    # Core model step (yield affected by innovation & market)
    model.step()
    
    # Apply R&D subsidies from policy
    if tick % 100 == 0:
        for faction_id in model.factions:
            subsidy = innovation_system.calculate_rnd_subsidy(faction_id)
            if subsidy > 0:
                model.factions[faction_id].capital += subsidy

# Get integrated results
results = {
    'model_summary': model.get_summary(),
    'innovation_summary': innovation_system.get_summary(),
    'market_summary': market_system.get_summary(),
}
```

## Knowledge Production Function (Advanced)

For more sophisticated innovation modeling, implement the knowledge production function:

```python
def calculate_knowledge_production(
    rnd_spending: float,
    spillover_pool: float,
    alpha: float = 0.5,
    beta: float = 0.3
) -> float:
    """
    Knowledge production function from endogenous growth theory.
    
    New Knowledge = A × R&D^α × Spillovers^β
    
    Parameters:
        rnd_spending: R&D investment
        spillover_pool: Available external knowledge
        alpha: R&D elasticity (typically 0.4-0.6)
        beta: Spillover elasticity (typically 0.2-0.4)
    
    Returns:
        New knowledge produced
    """
    A = 1.0  # Total factor productivity in knowledge production
    
    # Cobb-Douglas style knowledge production
    new_knowledge = A * (rnd_spending ** alpha) * (spillover_pool ** beta)
    
    return new_knowledge
```

## Testing Integration

```python
def test_full_integration():
    """Test all extensions working together."""
    config = ImmutableConfig(N_TICKS=100, N_FACTIONS=20)
    model = Model(config, seed=42)
    
    # Initialize all extensions
    innovation = InnovationSystem(InnovationConfig(enabled=True))
    market = MarketSystem(MarketConfig(enabled=True, market_type='oligopoly'))
    
    model.innovation_system = innovation
    model.market_system = market
    
    for fid in model.factions:
        innovation.initialize_faction(fid)
    
    # Run integrated simulation
    for tick in range(100):
        innovation.step(tick, list(model.factions.values()), model.positions, model.rng)
        market.step(tick, list(model.factions.values()), model.positions, model.rng)
        model.step()
    
    # Verify integration worked
    assert any(s.technology_stock > 0 for s in innovation.faction_states.values())
    assert model.market_system.state.hhi > 0
    assert any(f.capital > 1.0 for f in model.factions.values())
    
    print("✓ Full integration test passed!")
```

## Performance Considerations

1. **Innovation every N ticks**: For long simulations, update innovation less frequently:
   ```python
   if tick % innovation_update_interval == 0:
       innovation_system.step(...)
   ```

2. **Cache productivity multipliers**: Don't recalculate every tick:
   ```python
   if tick % multiplier_cache_interval == 0:
       self._productivity_cache = {
           fid: self.get_productivity_multiplier(fid)
           for fid in factions
       }
   ```

3. **Batch market clearing**: Clear markets less frequently than every tick.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Innovation not affecting yield | Check `apply_to_yield=True` in config |
| Market prices not applied | Verify `market_system` attached to model |
| HHI not reflecting tech | Call `get_market_hhi_adjustment()` in market step |
| R&D subsidies not working | Set `rnd_subsidy_rate > 0` |
| Extensions interfering | Run each extension separately first |
