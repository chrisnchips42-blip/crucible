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

## Advanced: Strategic Learning

**WARNING: Experimental Feature** — This extension turns the toy model into a more complex simulator. Reproducibility and simplicity are reduced. Default: OFF.

### What It Does

Strategic learning adds short-term memory and Q-learning to factions, enabling adaptive behavior:

- **Memory**: Last 10 outcomes per position (tick, outcome, reward)
- **Q-learning for movement**: State = (fit, capital, congestion); Actions = stay, move
- **Q-learning for bidding**: Actions = bid_normal, bid_aggressive, bid_conservative
- **Epsilon-greedy**: Exploration decays over time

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

### Usage Example (Python API)

```python
from crucible import ImmutableConfig, Model

cfg = ImmutableConfig(
    STRATEGIC_ENABLED=True,
    LEARNING_RATE=0.1,
    DISCOUNT_FACTOR=0.95,
    EPSILON=0.1,
    N_TICKS=8000,  # Extended runtime for learning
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
| Reproducible baseline results | ❌ Keep default (OFF) |

---

## Advanced: Empirical Calibration

**WARNING: Experimental Feature** — This extension turns the toy model into a more complex simulator. Reproducibility and simplicity are reduced. Default: OFF.

### What It Does

The calibration extension fits model parameters to empirical data using scipy.optimize:

- **Optimizer**: differential_evolution (global) + Nelder-Mead (local refinement)
- **Targets**: capital_gini, extinction_rate, agenda_std, monoculture_fraction
- **Objective**: Minimize weighted mean squared error (MSE)
- **Output**: Best parameters + bootstrap confidence intervals

### Mathematical Formulation

The objective function minimizes weighted MSE:
$$\mathcal{L}(\theta) = \sum_{k} w_k \cdot \frac{1}{T_k} \sum_{t=1}^{T_k} (y_{k,t}^{\text{sim}}(\theta) - y_{k,t}^{\text{obs}})^2$$
where $\theta$ are model parameters, $w_k$ are target weights, and $y_{k,t}$ are metric values.

Confidence intervals use bootstrap resampling:
$$\text{CI}_{95\%} = [\hat{\theta}_{(2.5)}, \hat{\theta}_{(97.5)}]$$

### Usage Example (Python API)

```python
from crucible.extensions import calibrate_to_csv

results = calibrate_to_csv(
    csv_paths={
        'capital_gini': 'data/empirical/gini.csv',
        'extinction_rate': 'data/empirical/extinction.csv'
    },
    param_bounds={
        'ALPHA': (0.1, 0.9),
        'MU': (0.0, 1.0),
        'NOISE': (0.0, 0.3)
    },
    weights={
        'capital_gini': 1.0,
        'extinction_rate': 2.0  # Higher weight
    },
    n_trials=3,
    maxiter=100,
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
| Reproducible baseline results | ❌ Keep default (OFF) |

---

## ⚠️ Experimental Features Summary

CRUCIBLE includes two **experimental** extensions that significantly increase model complexity:

| Feature | Default | Effect | Warning |
|---------|---------|--------|---------|
| Strategic Learning | OFF | Q-learning agents | 98.3% extinction risk |
| Empirical Calibration | OFF | Parameter fitting | May not escape monoculture regime |

**Default: Both features are OFF.** The core model remains a simple, reactive agent simulation.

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
