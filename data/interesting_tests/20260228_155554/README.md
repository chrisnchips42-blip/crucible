# CRUCIBLE: All Interesting Tests - Summary Report

**Generated:** 2026-02-28T15:58:17.821023

**Elapsed time:** 2.4 minutes

**Trials per condition:** 30

**Quick mode:** False

**Parallel execution:** True (workers: 8)


---

## Hypothesis Summary

### Contagion Sweep

- **Finding:** Monoculture transition at μ* ≈ 0.7

- **Evidence:** Monoculture rate: 53.33%

### Merit Sweep

- **Finding:** Pure merit (α=1) produces 3% healthy/convergence

- **Evidence:** Outcome distribution: {'extinction': 0.7, 'healthy': 0.03333333333333333, 'monoculture': 0.26666666666666666}

### Drift Sweep

- **Finding:** Analysis complete

- **Evidence:** N/A

### Noise Sweep

- **Finding:** Optimal noise σ* ≈ 0.02

- **Evidence:** Mean fit at optimum: 0.8391

### Incumbent Sweep

- **Finding:** Analysis complete

- **Evidence:** N/A


---

## Tests Run


### Contagion Sweep

**Hypothesis:** High contagion (MU) produces monoculture

**Parameter:** MU

**Values tested:** [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


### Merit Sweep

**Hypothesis:** Pure merit (ALPHA=1) prevents entrenchment

**Parameter:** ALPHA

**Values tested:** [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


### Drift Sweep

**Hypothesis:** Environmental drift neutralizes advantages

**Parameter:** REQ_DRIFT_VAR

**Values tested:** [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]


### Noise Sweep

**Hypothesis:** Optimal perceptual noise σ* > 0 exists

**Parameter:** NOISE

**Values tested:** [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]


### Incumbent Sweep

**Hypothesis:** High incumbent share produces entrenchment

**Parameter:** INCUMBENT_SHARE

**Values tested:** [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


### Phase Space

**Hypothesis:** Sharp phase transition at critical μ*(α)


### Preset Comparisons

**Hypothesis:** Different political systems produce distinct outcomes

**Items tested:** ['singapore', 'pure_merit', 'nordic', 'libertarian', 'authoritarian', 'technocracy', 'plutocracy', 'meritocratic_democracy']


### Theory Comparisons

**Hypothesis:** Alternative theories produce distinct dynamics

**Items tested:** ['classical', 'marxist', 'behavioral']


---

## Output Files

- `results.json` - Full JSON report with all data

- `README.md` - This summary file

- `*_summary.csv` - CSV summaries for each sweep
