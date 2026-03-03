# CRUCIBLE

**Competitive Resource Utilization Convergence in Bounded Load Environments**

A parameterized agent-based model simulating multi-agent institutional competition on networks. Factions compete for positions using weighted bidding based on merit (fit) versus capital, with optional ideological contagion and geopolitical dynamics.

**Version:** 2026-03-02 (Geopolitical Extension Edition)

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

## What CRUCIBLE Is Not

**Important caveats about model limitations:**

- **Not a predictive tool** — Results are illustrative scenarios, not forecasts
- **Not empirically validated** — Core model is a null model; calibration extension provides optional fitting but does not guarantee causal correctness
- **No strategic reasoning by default** — Agents are reactive; strategic learning (Q-learning) is an optional experimental extension
- **Not a general equilibrium model** — No market mechanisms in core; market extension (6 structures) is optional and experimental
- **Single-dimensional agenda in core** — Multi-dimensional agendas (economic, governance, foreign policy) available via geopolitical extension
- **Simplified economics** — Capital is abstract; innovation and market extensions add more realistic dynamics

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

The following extensions are **disabled by default** and must be explicitly enabled. All extensions are experimental and add significant complexity.

| Extension | Description | File |
|-----------|-------------|------|
| **Geopolitical** | Multi-dimensional agendas (economic, governance, foreign policy), faction templates, scenario loader | `extensions/geopolitical.py` |
| **Market Mechanisms** | 6 market structures (perfect competition, Cournot/Bertrand oligopoly, monopoly, auction, network, regulated), HHI tracking, welfare analysis | `extensions/market_mechanisms.py` |
| **Innovation System** | R&D investment, technology spillovers, AI-acceleration, GPT emergence, productivity dynamics | `extensions/innovation.py` |
| **Strategic Learning** | Q-learning agents with short-term memory, multiple algorithms (Q-learning, SARSA, Expected SARSA, DQN, heuristic) | `extensions/strategic_learning_v2.py` |
| **Behavioral Paradigms** | 6 canonical decision models (rational choice, prospect theory, imitative, heuristic, institutional, bounded rational) | `extensions/behavioral_paradigms.py` |
| **Empirical Calibration** | Parameter fitting to empirical data with multiple optimizers, cross-validation, bootstrap confidence intervals | `extensions/calibration_v2.py` |
| **Policy Shocks** | Tax/subsidy policies, revolt mechanics, pandemic shocks, regulatory changes | `extensions/policy_shocks.py` |
| **Dynamic Networks** | Endogenous network formation, preferential attachment, homophily-based linking | `extensions/dynamic_network.py` |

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

## Full Sweep Results (2026-03-02)

A comprehensive parameter sweep was conducted across 5 phases, totaling 790 runs. This section summarizes key findings.

### Overall Outcome Distribution

| Outcome | Count | Percentage | Definition |
|---------|-------|------------|------------|
| Monoculture | 649 | 82.15% | Single agenda dominates (>95%) |
| Extinction | 134 | 16.96% | All factions depleted |
| Healthy | 4 | 0.51% | Diverse competition persists |
| Convergence | 3 | 0.38% | Agendas cluster, multiple survive |

### Strategic Learning Results (Phase 2)

Strategic learning with Q-learning agents (120 runs):

| Outcome | Baseline | Strategic Learning |
|---------|----------|-------------------|
| Healthy | 0.0% | 0.8% |
| Convergence | 0.0% | 0.8% |
| Monoculture | 85.0% | 1.7% |
| **Extinction** | **15.0%** | **98.3%** |

**Key Finding:** Strategic learning dramatically increases extinction risk (98.3% vs 15.0% baseline), suggesting Q-learning agents over-compete and deplete resources faster.

### Geopolitical Experimental Results (2026-03-02)

Five geopolitical scenarios with 30 trials each (150 total runs):

| Scenario | Network | ALPHA | MU | Bloc Rate | Modularity | Legitimacy |
|----------|---------|-------|-----|-----------|------------|------------|
| Baseline Geopolitical | Barabási-Albert | 0.5 | 0.1 | 100% | 0.68 | 0.85 |
| Multi-Bloc Competition | Watts-Strogatz | 0.4 | 0.3 | 100% | 0.73 | 0.78 |
| Asymmetric Resources | Barabási-Albert | 0.3 | 0.05 | 100% | 0.65 | 0.72 |
| High Legitimacy Order | Watts-Strogatz | 0.7 | 0.02 | 100% | 0.63 | 0.97 |
| Low Legitimacy Fragmentation | Barabási-Albert | 0.3 | 0.4 | 100% | 0.67 | 0.64 |

**Key Findings:**
- **Bloc Formation:** All scenarios exhibited bloc formation (100% rate), with mean bloc counts ranging from 17.1 to 19.8 per simulation.
- **Network Modularity:** High modularity scores (0.63–0.73) indicate strong community structure.
- **System Legitimacy:** High Legitimacy Order achieved highest mean legitimacy (0.973).

### Integrated Extension Experiments

**Innovation Experiments (R&D subsidies, AI acceleration):**
- AI-accelerated innovation increases productivity by 15% per tech level
- R&D subsidies (10-20%) increase innovation rate but do not prevent monoculture in tested regimes
- GPT emergence triggers acceleration when technology stock exceeds 0.5 threshold

**Market Experiments (6 market structures):**
- Perfect competition: HHI < 0.15, prices near marginal cost
- Oligopoly (Cournot): HHI 0.15-0.25, moderate markups
- Monopoly: HHI > 0.25, significant markups (20-50%)
- Market concentration correlates with extinction risk in combined experiments

**Combined Experiments:**
- Full integration (innovation + market + policy) shows complex dynamics
- R&D subsidies + oligopoly produces highest welfare in tested configurations
- AI acceleration + perfect competition leads to rapid concentration

### Performance Metrics

| Metric | Value |
|--------|-------|
| Total runs | 790 |
| Average time per run | 0.10 seconds |
| Parallel speedup (4 workers) | 2.95× |
| JIT acceleration (Numba) | 1.5–2× |

**Data Location:** `data/full_sweep_20260302/`, `data/geopolitical_results/`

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

# Expected: 141/141 tests passing (65 core + 25 innovation + 24 market + 27 geopolitical)
```

---

## Limitations

This is a **toy model**, not a predictive tool:

- **No agent memory or learning by default** — Strategic learning extension (Q-learning, SARSA, DQN) available but experimental; increases extinction risk to 98.3%
- **No strategic reasoning in core** — Agents are reactive; strategic learning extension adds opponent modeling and social learning
- **Simplified economics** — Capital is abstract; innovation and market extensions add R&D, technology spillovers, and price formation
- **Not empirically validated** — Core model is a null model; calibration extension provides optional fitting to empirical data (US wealth Gini, industry concentration)
- **Default parameters produce monoculture** — Tested regimes show 82% monoculture rate; extensions may alter outcome distribution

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
