# Multi-Dimensional Agendas

## Overview

Multi-dimensional agendas model factions with positions on multiple independent axes.

## Usage

```python
from crucible.extensions import MultiDimensionalConfig, MultiDimensionalModel

config = MultiDimensionalConfig(
    n_dimensions=3,
    agenda_dim_weights=[0.5, 0.3, 0.2],  # Salience per dimension
    distance_metric='euclidean',
)

model = MultiDimensionalModel(config, seed=42)
results = model.run()
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_dimensions` | 2 | Number of agenda dimensions |
| `agenda_dim_weights` | None | Weight per dimension (auto-normalized) |
| `distance_metric` | 'euclidean' | Distance calculation |

## Distance Metrics

- `euclidean`: sqrt(sum((a - b)^2))
- `weighted`: sqrt(sum(w * (a - b)^2))
- `manhattan`: sum(|a - b|)

## Use Cases

- Political polarization (economic, social, foreign policy)
- Corporate strategy (growth, sustainability, innovation)
- Academic debates (methodological, theoretical, empirical)
