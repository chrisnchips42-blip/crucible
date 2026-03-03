# CRUCIBLE User Guide

**For journalists, policy analysts, students, and curious citizens**

No coding experience required.

---

## What Is CRUCIBLE?

CRUCIBLE simulates competition between organizations (called "factions") on a network. Think of it as a digital laboratory where you can test how different rules affect outcomes like:

- **Inequality** (who wins and who loses)
- **Diversity** (do all factions become the same?)
- **Survival** (how many factions make it?)
- **Stability** (does the system collapse?)

**Important:** CRUCIBLE is a simplified model. It helps you think through dynamics—it does NOT predict real-world outcomes.

---

## Quick Start (5 Minutes)

### Step 1: Open the GUI

```bash
# Navigate to the CRUCIBLE folder
cd /path/to/Crucible

# Activate the virtual environment
source venv/bin/activate

# Launch the web interface
streamlit run crucible_gui/app.py
```

Your browser will open to `http://localhost:8501`.

### Step 2: Choose a Preset (Optional)

In the left sidebar, find **"Load Political System Preset"** and select:

| Preset | What It Simulates |
|--------|-------------------|
| `singapore` | High meritocracy, low contagion |
| `meritocratic_democracy` | Balanced merit and capital |
| `plutocracy` | Capital dominates |
| `anarchy` | No structure, random competition |

Click **"Apply Preset"** to load.

### Step 3: Adjust the Sliders

The three most important sliders:

| Slider | What It Means | Try This |
|--------|---------------|----------|
| **ALPHA** | Merit vs. Money | 0 = pure wealth wins, 1 = pure skill wins |
| **MU** | Copying behavior | 0 = no copying, 1 = everyone copies winners |
| **NOISE** | Uncertainty | 0 = perfect information, higher = more confusion |

### Step 4: Run the Simulation

Click **"▶️ Run Simulation"** and watch:

- **Mean Fit**: How well factions match their positions (higher = better match)
- **Active Factions**: How many are still competing
- **Gini**: Inequality (0 = equal, 1 = one has everything)

### Step 5: Read the Outcome

At the end, you'll see one of four outcomes:

| Outcome | What It Means |
|---------|---------------|
| 🟢 **Healthy** | Diverse competition continues |
| 🟡 **Convergence** | Factions becoming similar |
| 🟠 **Monoculture** | One viewpoint dominates |
| 🔴 **Extinction** | Most factions eliminated |

### Step 6: Export Results

Click **"💾 Export Results"** to download:
- Configuration (what settings you used)
- Summary (what happened)
- Snapshots (data for every time step)

---

## Policy Lab: Testing "What If" Scenarios

The **Policy Lab** tab lets you add shocks mid-simulation.

### Example 1: Tax the Rich

1. Go to **Policy Lab** tab
2. Add shock: **Tax Change**
3. Set tick: `500` (when it happens)
4. Set magnitude: `0.2` (20% tax)
5. Target: `high_capital`
6. Run simulation

**Question:** Does taxing wealthy factions reduce inequality?

### Example 2: Subsidize New Entrants

1. Add shock: **Subsidy**
2. Set tick: `300`
3. Set magnitude: `0.15` (15% subsidy)
4. Target: `low_capital`

**Question:** Do subsidies help smaller factions survive?

### Example 3: Trigger a Revolt

1. Add shock: **Revolt Trigger**
2. Set tick: `800`

**Question:** What happens when disadvantaged factions get a solidarity bonus?

### Example 4: Pandemic Shock

1. Add shock: **Pandemic**
2. Set tick: `400`
3. Set severity: `0.25` (25% increased costs)

**Question:** Who survives an external shock?

---

## Scenario Library

Pre-built scenarios for common questions.

### Singapore Meritocracy

```
ALPHA = 0.8  (high merit weight)
MU = 0.1     (low copying)
NOISE = 0.0  (clear information)
```

**Question:** Does meritocracy produce better outcomes?

### French Revolution

```
ALPHA = 0.3      (capital dominates initially)
MU = 0.5         (high copying)
INCUMBENT_SHARE = 0.7  (wealth concentrated)
```

Then add **Revolt Trigger** at tick 500.

**Question:** When does inequality trigger backlash?

### 2008 Financial Crisis

```
ALPHA = 0.4   (capital-heavy)
MU = 0.3      (moderate copying)
NOISE = 0.2   (uncertainty)
```

Then add **Resource Shock** (negative) at tick 300.

**Question:** How do cascading failures spread?

### Academic Peer Review

```
ALPHA = 0.9   (almost pure merit)
MU = 0.2      (some copying)
N_POSITIONS = 50  (many positions)
```

**Question:** Does pure meritocracy work?

---

## Market Lab: Simulating Market Structures

**WARNING: Experimental Feature** — The market mechanisms extension adds significant complexity. Default: OFF.

The Market Lab lets you explore how different market structures affect competition outcomes. Six canonical market structures are available:

| Market Type | Characteristics | HHI Range | Example |
|-------------|-----------------|-----------|---------|
| **Perfect Competition** | Many buyers/sellers, P = MC | < 0.15 | Commodity markets |
| **Oligopoly (Cournot)** | Few firms, quantity competition | 0.15–0.25 | Airlines, telecom |
| **Oligopoly (Bertrand)** | Few firms, price competition | 0.15–0.25 | Retail, software |
| **Monopoly** | Single seller | > 0.25 | Utilities, patents |
| **Auction** | Bidding mechanisms | Varies | Ad markets, spectrum |
| **Network** | Network externalities | Varies | Social media, platforms |

### Example 1: Compare Market Structures

```bash
# Perfect competition
python crucible_cli.py run --experiment market_perfect_competition --ticks 2000

# Oligopoly (Cournot)
python crucible_cli.py run --experiment market_oligopoly_cournot --ticks 2000

# Monopoly
python crucible_cli.py run --experiment market_monopoly --ticks 2000
```

**Question:** How does market concentration affect faction survival and inequality?

### Example 2: R&D Subsidy with Market Structure

```bash
# 10% R&D subsidy + oligopoly
python crucible_cli.py run --experiment combined_innov_market --ticks 3000
```

**Question:** Do R&D subsidies work better in competitive or concentrated markets?

### Key Metrics

- **HHI (Herfindahl-Hirschman Index):** Market concentration measure
- **Welfare:** Total surplus (consumer + producer)
- **Price Level:** Average transaction price
- **Extinction Rate:** Faction survival under different market structures

---

## Innovation Lab: Simulating Technological Change

**WARNING: Experimental Feature** — The innovation system adds significant complexity. Default: OFF.

The Innovation Lab lets you explore how R&D investment, technology spillovers, and AI acceleration affect competition dynamics.

### Innovation Regimes

| Regime | Characteristics | Innovation Rate | Example |
|--------|-----------------|-----------------|---------|
| **Incremental** | Many small improvements | Steady, cumulative | Manufacturing |
| **Radical** | Occasional breakthroughs | Bursty, unpredictable | Biotech |
| **AI-Accelerated** | AI-driven rapid innovation | Exponential acceleration | Software, AI |

### Example 1: Compare Innovation Regimes

```bash
# Incremental innovation
python crucible_cli.py run --experiment innov_incremental --ticks 3000

# Radical innovation
python crucible_cli.py run --experiment innov_radical --ticks 3000

# AI-accelerated innovation
python crucible_cli.py run --experiment innov_ai_accelerated --ticks 3000
```

**Question:** How does the pace and type of innovation affect market concentration?

### Example 2: GPT Emergence

When technology stock exceeds 0.5, a General Purpose Technology (GPT) may emerge, triggering system-wide acceleration:

```bash
# Run with GPT emergence possible
python crucible_cli.py run --experiment innov_radical --ticks 5000
```

**Question:** What happens when a transformative technology emerges?

### Key Metrics

- **Technology Stock:** Accumulated innovation level [0, 1]
- **Productivity Multiplier:** Yield boost from adopted technologies
- **GPT Discovered:** Whether a general purpose technology emerged
- **Innovation Rate:** Innovations per tick
- **Spillover Absorption:** Knowledge diffusion between factions

---

## Geopolitical Simulator: Real-World Scenarios

**NEW (2026-03-02)** — The geopolitical extension transforms CRUCIBLE into a tool for exploring international relations scenarios.

### Three-Dimensional Agenda Space

Factions are positioned along three canonical dimensions:

| Dimension | Range | Description |
|-----------|-------|-------------|
| **Economic** | 0 → 1 | Planned/closed → Market/open |
| **Governance** | 0 → 1 | Authoritarian → Democratic |
| **Foreign Policy** | 0 → 1 | Isolationist → Interventionist |

### Faction Templates (14 Actors)

Real-world actor templates with GDP-normalized capital and 3D agenda vectors:

| Actor | Capital | Economic | Governance | Foreign Policy |
|-------|---------|----------|------------|----------------|
| United States | 85 | 0.85 | 0.85 | 0.90 |
| China | 75 | 0.55 | 0.10 | 0.60 |
| Russia | 35 | 0.30 | 0.10 | 0.65 |
| European Union | 70 | 0.80 | 0.90 | 0.70 |
| India | 45 | 0.55 | 0.60 | 0.40 |
| Japan | 55 | 0.80 | 0.85 | 0.55 |

### Preset Scenarios

| Scenario | Description | Ticks | Factions |
|----------|-------------|-------|----------|
| **Cold War 2.0** | US-led bloc vs China-Russia axis | 5000 | 8–10 |
| **Taiwan Strait Crisis** | Regional escalation scenario | 2000 | 6–8 |
| **Middle East Realignment** | Post-Abraham Accords dynamics | 3000 | 8–10 |
| **Multipolar World 2030** | No dominant superpower | 8000 | 10–12 |

### Running Geopolitical Simulations

**GUI Method (Recommended):**

```bash
# Launch the geopolitical interface
streamlit run crucible_geo_app.py
```

The web interface provides:
- Scenario selector dropdown
- One-click RUN button
- Journalist-ready narrative summaries
- Timeline visualization colored by governance dimension

**CLI Method:**

```bash
# Full geopolitical suite (5 scenarios × 30 trials)
python experiments/run_geopolitical_suite.py

# Quick test (5 trials, 500 ticks)
python experiments/run_geopolitical_suite.py --quick

# Run specific scenario
python crucible_cli.py run --scenario cold_war_2 --ticks 5000
```

### Key Metrics

- **Bloc Formation Rate:** Percentage of simulations forming stable blocs
- **Network Modularity:** Community structure strength (0–1)
- **System Legitimacy:** Institutional trust level (0–1)
- **Bloc Count:** Number of distinct faction clusters

### Experimental Results (2026-03-02)

All five geopolitical scenarios showed:
- **100% bloc formation rate** (17–20 blocs per simulation)
- **High modularity** (0.63–0.73) indicating strong community structure
- **Variable legitimacy** (0.64–0.97 depending on scenario)

---

## Understanding the Metrics

### Mean Fit
- **What it is:** Average match between factions and their positions
- **Range:** 0 (terrible match) to 1 (perfect match)
- **Higher is better:** Yes

### Gini Coefficient
- **What it is:** Inequality measure
- **Range:** 0 (perfect equality) to 1 (one has everything)
- **Lower is better:** Depends on your values

### Active Factions
- **What it is:** Number still competing
- **Range:** 0 to starting number (usually 60)
- **Higher is better:** For diversity, yes

### Monoculture Fraction
- **What it is:** Fraction sharing the same agenda
- **Range:** 0 (all different) to 1 (all identical)
- **Lower is better:** For diversity, yes

---

## Advanced: Strategic Learning (Updated 2026-03-02)

**WARNING: Experimental Feature** — This extension turns the toy model into a more complex simulator. Reproducibility and simplicity are reduced. Default: OFF.

### What It Does

Strategic learning adds short-term memory and reinforcement learning to factions, enabling adaptive behavior. The updated extension (strategic_learning_v2.py) supports multiple algorithms:

- **Q-Learning**: Off-policy TD learning (baseline)
- **SARSA**: On-policy TD learning
- **Expected SARSA**: Softmax-weighted expectation
- **Deep Q-Network (DQN)**: Neural network approximation (requires TensorFlow)
- **Heuristic**: Bounded rationality with satisficing

**Additional Features:**
- **Opponent Modeling**: Fictitious play, Bayesian learning of opponent types
- **Social Learning**: Imitation of successful agents, Q-table copying
- **Memory**: Last 10–100 outcomes per position (configurable)

### Mathematical Formulation

Memory decay follows exponential discounting:
$$w_t = \lambda^{T-t}$$
where $\lambda$ is the memory decay factor (default: 0.9), $T$ is current tick, and $t$ is outcome tick.

Q-value updates use standard temporal difference learning:
$$Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max_{a'} Q(s',a') - Q(s,a)]$$
where $\alpha$ is learning rate (default: 0.1), $\gamma$ is discount factor (default: 0.95).

### Configuration

| Flag | Default | Description |
|------|---------|-------------|
| `STRATEGIC_ENABLED` | False | Master switch |
| `LEARNING_RATE` | 0.1 | Q-learning rate $\alpha$ |
| `DISCOUNT_FACTOR` | 0.95 | Future reward discount $\gamma$ |
| `EPSILON` | 0.1 | Exploration rate $\epsilon$ |
| `EXPLORATION_DECAY` | 0.995 | Per-tick $\epsilon$ decay |
| `MEMORY_DECAY` | 0.9 | Memory persistence $\lambda$ |
| `ALGORITHM` | Q_LEARNING | Learning algorithm (Q_LEARNING, SARSA, EXPECTED_SARSA, DQN, HEURISTIC) |

### Usage Example (Python API)

```python
from crucible import ImmutableConfig, Model
from crucible.extensions.strategic_learning_v2 import LearningAlgorithm

# Q-Learning agent (default)
cfg = ImmutableConfig(
    STRATEGIC_ENABLED=True,
    LEARNING_RATE=0.1,
    DISCOUNT_FACTOR=0.95,
    EPSILON=0.1,
    N_TICKS=8000,  # Extended runtime for learning
)

# SARSA agent for comparison
cfg_sarsa = ImmutableConfig(
    STRATEGIC_ENABLED=True,
    ALGORITHM=LearningAlgorithm.SARSA,
    N_TICKS=8000,
)

model = Model(cfg, seed=42)
results = model.run()
```

### ⚠️ Warning: Empirical Results

Full sweep results (Phase 2, 120 runs) show:

| Outcome | Baseline | Strategic Learning |
|---------|----------|-------------------|
| Healthy | 0.0% | 0.8% |
| Monoculture | 85.0% | 1.7% |
| **Extinction** | **15.0%** | **98.3%** |

**Key Finding:** Strategic learning dramatically increases extinction risk (98.3% vs 15.0% baseline), suggesting Q-learning agents over-compete and deplete resources faster than reactive agents.

### Should You Use Strategic Learning?

| Use Case | Recommendation |
|----------|---------------|
| Learning CRUCIBLE basics | ❌ Keep default (OFF) |
| Policy exploration | ❌ Keep default (OFF) |
| Research on adaptive agents | ✅ Enable with caution |
| Comparing learning algorithms | ✅ Enable (use multi-algorithm support) |
| Reproducible baseline results | ❌ Keep default (OFF) |

---

## Advanced: Empirical Calibration (Updated 2026-03-02)

**WARNING: Experimental Feature** — This extension turns the toy model into a more complex simulator. Reproducibility and simplicity are reduced. Default: OFF.

### What It Does

The updated calibration extension (calibration_v2.py) fits model parameters to empirical data using multiple optimization strategies:

- **Multiple Optimizers**: Differential Evolution, CMA-ES, Bayesian Optimization, Nelder-Mead
- **Validation Workflows**: Train/test split, K-fold cross-validation, bootstrap confidence intervals
- **Data Ingestion Pipeline**: Load from CSV, Excel, SQL, FRED API with metadata tracking
- **Pre-packaged Datasets**: US wealth Gini (1913–2020), US income Gini (1967–2020), industry concentration, political polarization

### Mathematical Formulation

The objective function minimizes weighted MSE:
$$\mathcal{L}(\theta) = \sum_{k} w_k \cdot \frac{1}{T_k} \sum_{t=1}^{T_k} (y_{k,t}^{\text{sim}}(\theta) - y_{k,t}^{\text{obs}})^2$$
where $\theta$ are model parameters, $w_k$ are target weights, and $y_{k,t}$ are metric values.

Confidence intervals use bootstrap resampling:
$$\text{CI}_{95\%} = [\hat{\theta}_{(2.5)}, \hat{\theta}_{(97.5)}]$$

### Usage Example (Python API)

```python
from crucible.extensions.calibration_v2 import (
    CalibrationEngine, OptimizerType, quick_calibrate
)
from crucible.extensions.data_ingestion import load_us_wealth_inequality

# Quick calibration with CMA-ES
results = quick_calibrate(
    targets_dict={'capital_gini': empirical_values},
    base_config=ImmutableConfig(N_TICKS=500),
    optimizer=OptimizerType.CMA_ES,
    max_iterations=50,
)

# Full calibration with validation
dataset = load_us_wealth_inequality()
engine = CalibrationEngine(ImmutableConfig())
engine.add_target('capital_gini', dataset.values)
results = engine.calibrate(
    optimizer=OptimizerType.BAYESIAN,
    n_trials=3,
    use_validation=True,
    validation_split=0.2,
    n_folds=5,
)

print(f"Best parameters: {results['best_params']}")
print(f"95% CI: {results['confidence_intervals']}")
```

### Supported Metrics

| Metric | Description |
|--------|-------------|
| `capital_gini` | Wealth inequality (Gini coefficient) |
| `extinction_rate` | Fraction of extinct factions |
| `agenda_std` | Ideological dispersion |
| `monoculture_indicator` | Convergence measure |

### Available Optimizers

| Optimizer | Description | When to Use |
|-----------|-------------|-------------|
| `DIFFERENTIAL_EVOLUTION` | Global optimization (default) | General purpose |
| `CMA_ES` | Covariance Matrix Adaptation | High-dimensional spaces |
| `BAYESIAN` | Gaussian process-based | Expensive evaluations |
| `NELDER_MEAD` | Local refinement | Fine-tuning |
| `BASIN_HOPPING` | Global with local searches | Rugged landscapes |

### ⚠️ Warning: Empirical Results

Full sweep results (Phase 5, 120 runs) show:

| Target Type | Runs | Monoculture | Extinction |
|-------------|------|-------------|------------|
| No target (baseline) | 40 | 100.0% | 0.0% |
| Gini target | 40 | 100.0% | 0.0% |
| Extinction target | 40 | 100.0% | 0.0% |

**Key Finding:** All calibration runs resulted in monoculture, suggesting default parameters are in monoculture regime regardless of calibration target.

### Should You Use Calibration?

| Use Case | Recommendation |
|----------|---------------|
| Learning CRUCIBLE basics | ❌ Keep default (OFF) |
| Policy exploration | ❌ Keep default (OFF) |
| Fitting to empirical data | ✅ Enable with caution |
| Research on parameter sensitivity | ✅ Enable |
| Cross-validation studies | ✅ Enable (use validation workflows) |
| Reproducible baseline results | ❌ Keep default (OFF) |

---

## ⚠️ Experimental Features Summary (2026-03-02)

CRUCIBLE includes multiple **experimental** extensions that significantly increase model complexity:

| Feature | Default | Effect | Warning |
|---------|---------|--------|---------|
| Strategic Learning | OFF | Multi-algorithm RL agents | 98.3% extinction risk |
| Empirical Calibration | OFF | Parameter fitting with validation | May not escape monoculture regime |
| Market Mechanisms | OFF | 6 market structures, HHI tracking | Adds price formation complexity |
| Innovation System | OFF | R&D, spillovers, AI acceleration, GPT emergence | Productivity dynamics alter yields |
| Behavioral Paradigms | OFF | 6 decision models (rational, prospect theory, etc.) | Genuinely different micro-foundations |
| Geopolitical Extension | OFF | 3D agendas, faction templates, scenarios | Real-world actor archetypes |

**Default: All features are OFF.** The core model remains a simple, reactive agent simulation.

---

## Common Questions

### Q: What should I set ALPHA to?

**A:** It depends on what you're studying:
- **0.0–0.3:** Wealth/capital dominates (plutocracy)
- **0.4–0.6:** Balanced (mixed economy)
- **0.7–1.0:** Merit dominates (meritocracy)

Try sweeping ALPHA from 0 to 1 to see the full range of outcomes.

### Q: What does MU (contagion) represent?

**A:** How much losers copy winners. High MU means:
- Ideologies spread quickly
- Successful strategies are imitated
- Can lead to monoculture

Low MU means:
- Diverse ideologies persist
- Less herd behavior
- More experimentation

### Q: Why do factions go extinct?

**A:** Factions pay overhead costs each tick. If they:
- Keep losing contests (low capital gains)
- Are poorly matched to positions (low fit)
- Face external shocks (pandemic, tax)

...they run out of capital and exit.

### Q: How is this useful for real policy?

**A:** CRUCIBLE doesn't predict outcomes. It helps you:
- **Think through dynamics:** What happens when you change rules?
- **Identify trade-offs:** Merit vs. equality, diversity vs. efficiency
- **Generate hypotheses:** What might happen in similar real systems?

**Don't** use CRUCIBLE to justify specific policies. **Do** use it to explore intuitions.

---

## Troubleshooting

### "Streamlit won't start"

```bash
# Make sure you're in the right folder
cd /path/to/Crucible

# Make sure virtual environment is active
source venv/bin/activate

# Try reinstalling dependencies
pip install -r requirements.txt
```

### "Simulation is slow"

Reduce these settings:
- **N_TICKS:** Try 1000 instead of 10000
- **N_FACTIONS:** Try 30 instead of 60
- **N_POSITIONS:** Try 15 instead of 25

### "I got an error"

1. Check the error message
2. Try resetting to default parameters
3. Restart with a fresh browser tab

---

## Next Steps

1. **Try the presets** to understand baseline dynamics
2. **Adjust one parameter at a time** to see its effect
3. **Run multiple trials** (same settings, different random seeds)
4. **Export results** for reports or presentations
5. **Read the thesis** (`crucible_thesis.pdf`) for deeper understanding

---

## Citation

If you use CRUCIBLE in published work:

```
Hildebrand, C. (2026). CRUCIBLE: Competitive Resource Utilization 
Convergence in Bounded Load Environments. https://github.com/childebrand/crucible
```

---

## License

MIT License — free to use, modify, and share.

---

**Remember:** CRUCIBLE is a thinking tool, not a crystal ball. Use it to ask better questions, not to find definitive answers.
