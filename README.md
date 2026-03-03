# CRUCIBLE

**Competitive Resource Utilization Convergence in Bounded Load Environments**

A parameterized agent-based model simulating multi-agent institutional competition on networks. Factions compete for positions using weighted bidding based on merit (fit) versus capital, with optional ideological contagion and geopolitical dynamics.

---

## Quick Start

### Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### GUI (Recommended)

```bash
streamlit run crucible_gui/app.py
```

### CLI

```bash
# Run single simulation
python crucible_cli.py run --preset singapore --ticks 1000

# Run with multiple trials
python crucible_cli.py run --preset baseline --trials 30 --parallel

# Generate phase diagram
python crucible_cli.py phase-diagram --quick

# Run geopolitical experiment suite
python experiments/run_geopolitical_suite.py

# List presets
python crucible_cli.py presets
```

---

## Core Features

### Bid Formula

```
bid = (capital / (capital + 1))^(1-α) × fit^α
```

where `fit = 1 - |agenda - requirement|` and `α = ALPHA`

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ALPHA` | 0.5 | Merit weight (0=pure capital, 1=pure merit) |
| `MU` | 0.0 | Contagion/imitation probability |
| `NOISE` | 0.0 | Perceptual uncertainty |
| `N_POSITIONS` | 25 | Network size |
| `N_FACTIONS` | 60 | Population size |

### Outcome Regimes

Simulations converge to one of four outcomes:
- **Healthy pluralism** — Diverse competition persists
- **Monoculture** — Single agenda dominates (>95%)
- **Convergence** — Agendas cluster, multiple survive
- **Extinction** — All factions depleted

---

## Geopolitical Extension

The geopolitical extension implements multi-dimensional agenda spaces with three canonical dimensions:

| Dimension | Range | Description |
|-----------|-------|-------------|
| **Economic** | 0→1 | Planned/closed → Market/open |
| **Governance** | 0→1 | Authoritarian → Democratic |
| **Foreign Policy** | 0→1 | Isolationist → Interventionist |

### Running Geopolitical Experiments

```bash
# Full suite (5 scenarios × 30 trials)
python experiments/run_geopolitical_suite.py

# Quick test (5 trials, 500 ticks)
python experiments/run_geopolitical_suite.py --quick
```

### Available Scenarios

| Scenario | Network | ALPHA | MU | Description |
|----------|---------|-------|-----|-------------|
| `baseline_geopolitical` | Barabási-Albert | 0.5 | 0.1 | Balanced parameters |
| `multi_bloc_competition` | Watts-Strogatz | 0.4 | 0.3 | Ideological blocs |
| `asymmetric_resource_distribution` | Barabási-Albert | 0.3 | 0.05 | High inequality |
| `high_legitimacy_order` | Watts-Strogatz | 0.7 | 0.02 | Stable institutions |
| `low_legitimacy_fragmentation` | Barabási-Albert | 0.3 | 0.4 | System instability |

### Output

Results are exported to:
- `data/geopolitical_results/<scenario>/` — Per-scenario data (JSON, CSV, Parquet)
- `figures/geopolitical/` — Visualization figures (PNG)
- `data/geopolitical_results/aggregate/` — Combined metrics and LaTeX tables

---

## Extensions (Optional)

The following features are **disabled by default**:

| Extension | Description |
|-----------|-------------|
| **Geopolitical** | Multi-dimensional agendas (economic, governance, foreign policy) |
| **Market Mechanisms** | Price formation, supply/demand, 6 market structures |
| **Innovation** | R&D, technology spillovers, AI-accelerated innovation |
| **Strategic Learning** | Q-learning agents with short-term memory |
| **Empirical Calibration** | Fit parameters to empirical targets |
| **Policy Shocks** | Tax/subsidy policies, revolt mechanics, R&D subsidies |
| **Dynamic Networks** | Endogenous network formation |
| **Behavioral Paradigms** | 6 canonical decision models |

### Integrated Extension Experiments

Test interactions between extensions:

```bash
# Run integrated experiments (innovation + market + policy)
python experiments/run_integrated_experiments.py

# Quick test
python experiments/run_integrated_experiments.py --quick
```

**Key Findings:**
- R&D subsidies (15%) increased total capital by 35%
- Combined innovation + market achieved 100% GPT discovery rate
- AI-accelerated regime shows concentrated technology adoption
- Technology concentration adjusts market HHI by 30%

---

## Documentation

| Document | Description |
|----------|-------------|
| [Thesis](crucible_thesis.pdf) | Model description, results, limitations (52 pages) |
| [Technical Reference](crucible_technical.pdf) | API documentation, extensions (42 pages) |
| [User Guide](USER_GUIDE.md) | Usage instructions and examples |
| [Extension Integration](docs/guides/EXTENSION_INTEGRATION.md) | How to connect extensions |

---

## Project Structure

```
crucible/
├── config/           # Configuration system
├── core/             # Model, Faction, Position
├── theories/         # Behavioral modifier plugins
├── extensions/       # Optional features
├── experiments/      # Experiment runners
├── analysis/         # Analysis and visualization
├── scenarios/        # Scenario configurations
└── tests/            # Test suite (65 tests)

crucible_gui/         # Streamlit GUI
examples/             # Example scripts
```

---

## Testing

```bash
# Run all tests
python crucible/tests/test_all.py

# Run specific extension tests
python crucible/tests/test_innovation.py
python crucible/tests/test_market_mechanisms.py
python crucible/tests/test_geo_features.py

# Expected: 114/114 tests passing (65 core + 25 innovation + 24 market)
```

---

## Limitations

This is a **toy model**, not a predictive tool:

- No agent memory or learning (unless enabled via extensions)
- No strategic reasoning — agents are reactive
- Simplified economics — capital is abstract
- Not empirically validated
- Default parameters produce monoculture in tested regimes

See the [thesis](crucible_thesis.pdf), Section 7, for detailed discussion.

---

## How to Cite

```bibtex
@manual{crucible2026,
  title = {CRUCIBLE: Competitive Resource Utilization Convergence in Bounded Load Environments},
  author = {CRUCIBLE Project},
  year = {2026},
  note = {Available at: https://github.com/[your-username]/crucible},
  type = {Software and Technical Documentation}
}
```

---

## License

MIT License.

---

## Acknowledgments

Developed with assistance from large language models. Built on NumPy, SciPy, pandas, NetworkX, Streamlit, Plotly, and matplotlib.
