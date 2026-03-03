# CRUCIBLE Mathematical Formulations

## Core Mechanics

### Fit Calculation

L1 distance on [0,1] interval, bounded to [0,1].

**Formula:**
```
fit = 1.0 - |agenda - requirement|
fit = max(0, fit)
```

**Implementation:** `crucible/core/mechanics.py`, line 64-68

---

### Bid Formula

Capital normalized to prevent runaway inflation. ALPHA weights merit vs. capital.

**Formula (multiplicative, default):**
```
normalized_capital = capital / (capital + 1)
bid = (normalized_capital)^(1-α) × (fit)^α
```

**Formula (additive, alternative):**
```
bid = (1 - α) × normalized_capital + α × fit
```

**Implementation:** `crucible/core/mechanics.py`, line 140-150

**Parameters:**
- α (ALPHA): Merit weight [0, 1]
  - α = 0: Pure capital competition
  - α = 1: Pure merit competition

---

### Contest Outcome

Higher bid wins. Both parties pay costs.

**Capital Changes:**
```
winner.capital *= (1 - WIN_COST)
loser.capital *= (1 - LOSE_COST)
```

**Social Capital Updates:**
```
winner.social_capital = clip(winner.social_capital + WIN_BONUS, 0, 1)
loser.social_capital = clip(loser.social_capital - LOSS_PENALTY, 0, 1)
```

**Implementation:** `crucible/core/mechanics.py`, line 82-96

---

### Contagion Probability

Loser imitates winner with probability μ, modulated by agenda distance.

**Formula:**
```
P(imitation) = μ × exp(-λ_imitate × |agenda_winner - agenda_loser|)
```

**Agenda Update:**
```
if random() < P(imitation):
    step_size = uniform(0.01, λ_imitate)
    direction = sign(winner.agenda - loser.agenda)
    agenda_loser += direction × step_size × (1 - IDENTITY_STRENGTH)
    agenda_loser = clip(agenda_loser, 0, 1)
```

**Implementation:** `crucible/core/mechanics.py`, line 218-250

**Parameters:**
- μ (MU): Base contagion probability [0, 1]
- λ_imitate (LAMBDA_IMITATE): Imitation step size [0, 1]

---

### Environmental Drift

Position requirements undergo Gaussian random walk with mean reversion.

**Formula:**
```
requirement += normal(0, REQ_DRIFT_VAR)
requirement += MEAN_REVERSION × (target - requirement)
requirement = clip(requirement, 0, P_MAX)
```

**Implementation:** `crucible/core/mechanics.py` (drift module)

---

### Resource Yield

**Formula:**
```
spec_match = 1.0 - |agenda - resource_type|
yield = BASE_YIELD × spec_match × congestion_mult × availability
```

**Implementation:** `crucible/core/entities.py`

---

### Gini Coefficient

**Formula:**
```
sorted_capitals = sort(capitals)
n = len(capitals)
gini = (2 × Σ(i × x_i) - (n + 1) × Σx_i) / (n × Σx_i)
```

**Implementation:** `crucible/analysis/advanced.py`

---

### Monoculture Fraction

**Formula:**
```
threshold = 0.1
max_cluster = max(Σ|agendas - a| < threshold for a in agendas)
monoculture_frac = max_cluster / n_agents
```

**Implementation:** `crucible/analysis/advanced.py`

---

## Parameters

| Symbol | Parameter | Range | Default |
|--------|-----------|-------|---------|
| α | ALPHA | [0, 1] | 0.5 |
| μ | MU | [0, 1] | 0.0 |
| σ | NOISE | [0, ∞) | 0.0 |
| λ | LAMBDA_IMITATE | [0, 1] | 0.5 |
| κ | REQ_DRIFT_MEAN_REVERSION | [0, 1] | 0.1 |

---

## Behavioral Modifier Plugins

### Marxist Modifier

**Exploitation:**
```
effective_yield = base_yield × (1 - EXPLOITATION_RATE)  # for proletarian
```

**Implementation:** `crucible/theories/marxist.py`

### Behavioral Modifier

**Loss Aversion:**
```
perceived_loss = actual_loss × LOSS_AVERSION  # default: 2.0
```

**Anchoring:**
```
agenda_change *= (1 - ANCHOR_STRENGTH)
```

**Implementation:** `crucible/theories/behavioral.py`

---

## Source File Reference

| Mechanism | File | Lines |
|-----------|------|-------|
| Fit calculation | `crucible/core/mechanics.py` | 64-68 |
| Bid formula | `crucible/core/mechanics.py` | 140-150 |
| Contest costs | `crucible/core/mechanics.py` | 82-86 |
| Contagion probability | `crucible/core/mechanics.py` | 218-235 |
| Agenda update | `crucible/core/mechanics.py` | 240-250 |
| Gini coefficient | `crucible/analysis/advanced.py` | TBD |
| Resource yield | `crucible/core/entities.py` | TBD |
