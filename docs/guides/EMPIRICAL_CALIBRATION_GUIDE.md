# Empirical Calibration Guide

## Overview

CRUCIBLE can be calibrated to real-world data by fitting parameters to match observed outcomes.

## Calibration Process

1. Define target data (e.g., reelection rates, polarization indices)
2. Define model factory function
3. Run optimization to find best-fit parameters
4. Validate against held-out data

## Example: Congressional Polarization

```python
from crucible.config import new_config
from crucible.core import Model
import numpy as np

# Target: incumbent reelection rate ~93%, polarization ~0.82
target_reelection = 0.93
target_polarization = 0.82

def run_congress_model(ALPHA, MU, INCUMBENT_SHARE):
    cfg = new_config(
        ALPHA=ALPHA,
        MU=MU,
        INCUMBENT_SHARE=INCUMBENT_SHARE,
        N_FACTIONS=435,
        N_TICKS=3000,
    )
    model = Model(cfg, seed=42)
    results = model.run()
    
    # Calculate metrics
    reelection_rate = 1 - results['n_extinct'] / results['n_factions']
    polarization = results['metrics'].get('agenda_std', 0)
    
    return reelection_rate, polarization

# Grid search
best_error = float('inf')
best_params = None

for ALPHA in [0.5, 0.7, 0.9]:
    for MU in [0.05, 0.1, 0.2]:
        for INCUMBENT_SHARE in [0.3, 0.5, 0.7]:
            reelection, polarization = run_congress_model(ALPHA, MU, INCUMBENT_SHARE)
            error = (reelection - target_reelection)**2 + (polarization - target_polarization)**2
            if error < best_error:
                best_error = error
                best_params = (ALPHA, MU, INCUMBENT_SHARE)

print(f"Best fit: ALPHA={best_params[0]}, MU={best_params[1]}, INCUMBENT_SHARE={best_params[2]}")
```

## Example: Corporate Turnover

```python
# Target: executive tenure ~5 years, turnover rate ~20%/year
target_tenure = 5
target_turnover = 0.2

def run_corporate_model(OVERHEAD, WIN_COST, LOSE_COST):
    cfg = new_config(
        OVERHEAD=OVERHEAD,
        WIN_COST=WIN_COST,
        LOSE_COST=LOSE_COST,
        N_FACTIONS=100,
        N_TICKS=1000,
    )
    model = Model(cfg)
    results = model.run()
    
    # Calculate metrics from event log
    # (implementation depends on data collection)
    return tenure, turnover
```

## Considerations

1. **Identifiability**: Multiple parameter combinations may produce similar outcomes
2. **Scale**: Model ticks do not map directly to real time
3. **Validation**: Always validate on held-out data
4. **Sensitivity**: Run multiple seeds to assess parameter stability
