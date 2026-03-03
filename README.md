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

The following extensions are **disabled by default** and must be explicitly enabled:

| Extension | Description | File |
|-----------|-------------|------|
| **Geopolitical** | Multi-dimensional agendas (economic, governance, foreign policy) | `extensions/geopolitical.py` |
| **Market Mechanisms** | 6 market structures with price formation, HHI tracking | `extensions/market_mechanisms.py` |
| **Innovation** | R&D, technology spillovers, AI-acceleration, GPT emergence | `extensions/innovation.py` |
| **Strategic Learning** | Q-learning agents with short-term memory | `extensions/strategic_learning.py` |
| **Policy Shocks** | Tax/subsidy policies, revolt mechanics, R&D subsidies | `extensions/policy_shocks.py` |
| **Dynamic Networks** | Endogenous network formation | `extensions/dynamic_network.py` |
| **Behavioral Paradigms** | 6 canonical decision models | `extensions/behavioral_paradigms.py` |

### Running Extension Experiments

```bash
# Geopolitical suite (5 scenarios × 30 trials)
python experiments/run_geopolitical_suite.py

# Integrated extension experiments (15 configurations × 30 trials)
python experiments/run_integrated_experiments.py --full

# Quick test mode
python experiments/run_integrated_experiments.py
```

### Experiment Categories

**Innovation Experiments:**
- `innov_baseline` — No innovation
- `innov_incremental` — Incremental innovation regime
- `innov_radical` — Radical innovation with breakthroughs
- `innov_ai_accelerated` — AI-accelerated innovation

**Market Experiments:**
- `market_baseline` — No market mechanisms
- `market_perfect_competition` — Perfect competition
- `market_oligopoly_cournot` — Cournot quantity competition
- `market_oligopoly_bertrand` — Bertrand price competition
- `market_monopoly` — Monopoly market

**Policy Experiments:**
- `policy_rnd_subsidy_0` — No R&D subsidy
- `policy_rnd_subsidy_10` — 10% R&D subsidy
- `policy_rnd_subsidy_20` — 20% R&D subsidy

**Combined Experiments:**
- `combined_innov_market` — Innovation + Oligopoly
- `combined_ai_oligopoly` — AI innovation + Oligopoly
- `combined_full` — Full integration (innovation + market + policy)

### Integration Status

| Integration | Status | Notes |
|-------------|--------|-------|
| Innovation → Yield | 🟡 Framework ready | Requires core model modification |
| Innovation → Market HHI | 🟡 Framework ready | `get_market_hhi_adjustment()` available |
| Innovation → Policy | ✅ Implemented | R&D subsidies functional |
| Market → Core | 🟡 Framework ready | Price effects need integration |

See `docs/guides/EXTENSION_INTEGRATION.md` for integration instructions.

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
