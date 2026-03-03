"""
CRUCIBLE GUI - Streamlit Interface

A modern, intuitive web-based GUI for the CRUCIBLE simulation framework.

Usage:
    streamlit run crucible_gui/app.py

Features:
- Interactive parameter configuration with sliders, dropdowns, and inputs
- Political system presets with one-click loading
- Single simulation runs with live progress
- Batch sweeps over parameter ranges
- Interactive Plotly visualizations
- Results export (CSV, JSON, PNG)
- Reproducibility tracking (seed, config export)
- Model limitations banner on every tab
- Tooltips with exact math formulas
- Export reproducible notebook (.ipynb)
- Validation for conflicting flags
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import json
import io
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from crucible.config.config import Config
from crucible.config.config_new import ImmutableConfig
from crucible.core.model import Model
from crucible.experiments.runner import ExperimentRunner
from crucible.experiments.sweep import ParameterSweep
from crucible.analysis.analyzer import Analyzer
from crucible.config.presets import get_preset, list_presets


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def render_limitations_banner():
    """Render the model limitations banner with link to thesis."""
    st.markdown("""
    <div style="background-color: #fff3cd; border-left: 4px solid #ffc107; padding: 1rem; margin-bottom: 1rem; border-radius: 0.25rem;">
        <strong>⚠️ Model Limitations:</strong> This is a toy model, not predictive. Agents have no memory or strategy (unless experimental extensions enabled). 
        Parameters are not fit to real-world data. Results are illustrative only. 
        See <a href="crucible_thesis.pdf#page=22" target="_blank">Thesis §7 Limitations</a> for details.
    </div>
    """, unsafe_allow_html=True)


def get_math_tooltip(param_name: str) -> str:
    """Return exact math formula tooltip for a parameter."""
    tooltips = {
        'ALPHA': r"**Merit Weight (α)**\n\nBid formula (multiplicative): `bid = (capital/(capital+1))^(1-α) × fit^α`\n\n• α=0: Pure capital\n• α=1: Pure merit\n• fit = 1 - |agenda - requirement|",
        
        'MU': r"**Contagion Probability (μ)**\n\nAfter contest loss, probability agent imitates winner's agenda:\n\n`agenda_new = agenda_winner + noise`\n\nModels ideological spread through social learning.",
        
        'NOISE': r"**Perceptual Noise (σ)**\n\nGaussian noise added to fitness perception:\n\n`fit_perceived = fit_true + ε,  ε ~ N(0, σ²)`\n\nModels uncertainty in evaluating positions.",
        
        'REQ_DRIFT_VAR': r"**Environmental Drift Variance**\n\nPer-tick variance in position requirements:\n\n`req_{t+1} = req_t + ε,  ε ~ N(0, variance)`\n\nModels changing institutional demands.",
        
        'INCUMBENT_SHARE': r"**Incumbent Capital Concentration**\n\nFraction of total capital held by incumbent factions at initialization:\n\n`capital_incumbent_total = INCUMBENT_SHARE × Σ capital`\n\nModels wealth inequality.",
        
        'OVERHEAD': r"**Per-Tick Overhead Cost**\n\nCapital deduction per tick:\n\n`capital_{t+1} = capital_t - overhead`\n\nModels operational costs.",
        
        'DRAW': r"**Base Resource Draw**\n\nResources consumed per tick:\n\n`resource_consumed = draw × occupants`\n\nModels resource extraction.",
        
        'YIELD': r"**Yield Coefficient**\n\nCapital gain from successful position holding:\n\n`capital_gain = yield × fit × resource_stock`\n\nModels productivity.",
        
        'WIN_COST': r"**Contest Win Cost**\n\nCapital cost of winning a contest:\n\n`capital_new = capital_old - win_cost`\n\nModels contest expenditure.",
        
        'LOSE_COST': r"**Contest Loss Cost**\n\nCapital cost of losing a contest:\n\n`capital_new = capital_old - lose_cost`\n\nModels failed investment.",
        
        'LAMBDA_IMITATE': r"**Imitation Strength**\n\nHow closely agents copy successful strategies:\n\n`agenda_adjustment = λ × (agenda_success - agenda_self)`\n\nModels social learning intensity.",
        
        'STAY_PROB': r"**Stay Probability**\n\nProbability agent remains at current position:\n\n`P(move) = 1 - stay_prob`\n\nModels institutional inertia.",
        
        'IDENTITY_STRENGTH': r"**Identity Strength**\n\nResistance to agenda change:\n\n`agenda_change *= (1 - identity_strength)`\n\nModels ideological rigidity.",
        
        'HOMOPHILY_STRENGTH': r"**Homophily Strength**\n\nPreference for similar neighbors:\n\n`P(connection) ∝ 1 - |agenda_i - agenda_j| × homophily`\n\nModels network clustering.",
        
        'SYSTEM_LEGITIMACY': r"**System Legitimacy**\n\nBaseline trust in institutions:\n\nAffects revolt probability and compliance.\n\nHigher = more stable system.",
        
        'MARXIST_EXPLOITATION_RATE': r"**Marxist Exploitation Rate**\n\nSurplus value extraction:\n\n`surplus = capital × exploitation_rate`\n\nRedistributes from workers to capitalists.",
        
        'BEHAVIORAL_LOSS_AVERSION': r"**Loss Aversion Coefficient**\n\nLosses weighted more heavily than gains:\n\n`utility_loss = loss_aversion × |loss|`\n\nTypical: 1.5-2.5 (prospect theory).",
    }
    return tooltips.get(param_name, f"Parameter: {param_name}")


def check_config_conflicts(cfg_dict: dict) -> tuple:
    """
    Check for conflicting configuration flags.
    Returns (has_conflict, conflict_message).
    """
    conflicts = []
    
    # Strategic learning + Calibration conflict
    strategic_enabled = cfg_dict.get('STRATEGIC_ENABLED', False)
    # Note: Calibration is typically run via CLI, but we check if user tries to enable both
    if strategic_enabled:
        # Check for other experimental features that might conflict
        policy_shocks = cfg_dict.get('POLICY_SHOCKS_ENABLED', False)
        if policy_shocks:
            conflicts.append("Strategic Learning + Policy Shocks: Both experimental extensions enabled. May produce unpredictable interactions.")
    
    # High drift + Early stop conflict
    drift_var = cfg_dict.get('REQ_DRIFT_VAR', 0.0)
    early_stop = cfg_dict.get('EARLY_STOP', True)
    if drift_var > 0.005 and early_stop:
        conflicts.append("High environmental drift with early stopping: Simulation may terminate prematurely due to transient dynamics.")
    
    # Very low N_TICKS with high RECORD_INTERVAL
    n_ticks = cfg_dict.get('N_TICKS', 10000)
    record_interval = cfg_dict.get('RECORD_INTERVAL', 10)
    if n_ticks < record_interval * 5:
        conflicts.append(f"Low tick count ({n_ticks}) with record interval {record_interval}: May produce insufficient data points.")
    
    if conflicts:
        return True, "\n\n".join(conflicts)
    return False, ""


def generate_notebook(cfg_dict: dict, seed: int) -> str:
    """Generate a Jupyter notebook (.ipynb) with all parameters and reproducible code."""
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# CRUCIBLE Simulation Notebook\n\n",
                    f"**Generated:** {datetime.now().isoformat()}\n\n",
                    "This notebook reproduces the simulation with exact parameters.\n\n",
                    "## Model Limitations\n\n",
                    "**⚠️ Important:** This is a toy model, not predictive. See thesis §7 for details."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Install CRUCIBLE if needed\n",
                    "# !pip install git+https://github.com/childebrand/crucible.git\n",
                    "\n",
                    "from crucible import ImmutableConfig, Model\n",
                    "import numpy as np"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Configuration Parameters"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Random seed for reproducibility\n",
                    f"RANDOM_SEED = {seed}\n",
                    "\n",
                    "# Core parameters\n",
                    "config = ImmutableConfig(\n"
                ] + [f"    {key}={json.dumps(value)},\n" for key, value in cfg_dict.items() if key != 'RANDOM_SEED'] + [
                    ")\n",
                    "\n",
                    "print(f\"Configuration loaded: ALPHA={config.ALPHA}, MU={config.MU}, NOISE={config.NOISE}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Run Simulation"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Initialize and run\n",
                    "model = Model(config, seed=RANDOM_SEED)\n",
                    "results = model.run(verbose=True)\n",
                    "\n",
                    "print(f\"Outcome: {results['outcome']}\")\n",
                    "print(f\"Final active factions: {results['final_active']}\")\n",
                    "print(f\"Mean fit: {results['final_mean_fit']:.4f}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Analyze Results"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "\n",
                    "# Convert snapshots to DataFrame\n",
                    "df = pd.DataFrame(model.snapshot_log)\n",
                    "\n",
                    "# Plot time series\n",
                    "fig, axes = plt.subplots(2, 2, figsize=(12, 8))\n",
                    "df.plot('tick', 'mean_fit', ax=axes[0,0], title='Mean Fit')\n",
                    "df.plot('tick', 'n_active', ax=axes[0,1], title='Active Factions')\n",
                    "df.plot('tick', 'gini', ax=axes[1,0], title='Gini Coefficient')\n",
                    "df.plot('tick', 'monoculture_fraction', ax=axes[1,1], title='Monoculture')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    return json.dumps(notebook_content, indent=2)


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="CRUCIBLE Simulation Framework",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': "https://github.com/childebrand/crucible",
        'Report a bug': "https://github.com/childebrand/crucible/issues",
        'About': "# CRUCIBLE\n\nCompetitive Resource Utilization Convergence in Bounded Load Environments\n\nA multi-agent simulation framework for studying institutional competition."
    }
)

# Custom CSS for modern look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
        font-weight: 600;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False

if 'simulation_complete' not in st.session_state:
    st.session_state.simulation_complete = False

if 'last_results' not in st.session_state:
    st.session_state.last_results = None

if 'last_config' not in st.session_state:
    st.session_state.last_config = None

if 'sweep_results' not in st.session_state:
    st.session_state.sweep_results = None


# ============================================================================
# HEADER
# ============================================================================

st.markdown('<p class="main-header">🔬 CRUCIBLE</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Competitive Resource Utilization Convergence in Bounded Load Environments</p>', unsafe_allow_html=True)
st.markdown("---")


# ============================================================================
# SIDEBAR - NAVIGATION & QUICK ACTIONS
# ============================================================================

with st.sidebar:
    st.header("🎯 Quick Actions")
    
    # Preset selector
    preset_names = list(list_presets()['political_systems'].keys())
    selected_preset = st.selectbox(
        "Load Political System Preset",
        options=["Custom"] + preset_names,
        help="Select a preset to auto-configure parameters"
    )
    
    if selected_preset != "Custom":
        if st.button("Apply Preset", use_container_width=True):
            # Store preset choice in session state for application
            st.session_state.selected_preset = selected_preset
            st.rerun()
    
    st.divider()
    
    st.header("ℹ️ About")
    st.markdown("""
    **CRUCIBLE** is a multi-agent simulation framework for studying institutional competition.
    
    **Key Parameters:**
    - **ALPHA**: Merit vs capital weighting (0=capital, 1=merit)
    - **MU**: Contagion/imitation probability
    - **NOISE**: Perceptual uncertainty
    
    **Outcomes:**
    - 🟢 Healthy: Diverse competition
    - 🟡 Convergence: Partial homogenization
    - 🟠 Monoculture: Single agenda dominates
    - 🔴 Extinction: Mass elimination
    """)
    
    st.divider()
    
    st.header("📊 Results History")
    if st.session_state.last_results:
        st.success("Last run completed")
        st.metric("Outcome", st.session_state.last_results.get('outcome', 'N/A'))
    else:
        st.info("No runs yet")


# ============================================================================
# APPLY PRESET IF SELECTED
# ============================================================================

if 'selected_preset' in st.session_state and st.session_state.selected_preset != "Custom":
    try:
        preset_cfg = get_preset(st.session_state.selected_preset)
        # Store preset config values
        for key, value in preset_cfg.to_dict().items():
            st.session_state[f"cfg_{key}"] = value
        st.success(f"✅ Applied '{st.session_state.selected_preset}' preset!")
    except Exception as e:
        st.error(f"Error applying preset: {e}")
    finally:
        del st.session_state.selected_preset


# ============================================================================
# MAIN CONTENT - TABS
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ Configuration",
    "▶️ Run Simulation",
    "📈 Results",
    "🔬 Batch Sweep"
])


# ============================================================================
# TAB 1: CONFIGURATION
# ============================================================================

with tab1:
    st.header("Simulation Configuration")
    st.markdown("Configure all simulation parameters. Use presets for quick setup or customize manually.")
    
    # Render limitations banner
    render_limitations_banner()
    
    # Create expanders for each category
    exp_network = st.expander("🌐 Network & Positions", expanded=False)
    exp_factions = st.expander("👥 Factions & Population", expanded=False)
    exp_economics = st.expander("💰 Economics", expanded=False)
    exp_contests = st.expander("⚔️ Contests", expanded=False)
    exp_contagion = st.expander("🦠 Contagion & Perception", expanded=False)
    exp_simulation = st.expander("⏱️ Simulation Controls", expanded=False)
    exp_theory = st.expander("🎭 Theory System", expanded=False)
    
    # Network & Positions
    with exp_network:
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("N_POSITIONS",
                          key="cfg_N_POSITIONS",
                          value=25,
                          min_value=5,
                          max_value=200,
                          help=get_math_tooltip("N_POSITIONS"))
            st.selectbox("GRAPH_TYPE",
                        key="cfg_GRAPH_TYPE",
                        options=["barabasi_albert", "watts_strogatz", "erdos_renyi"],
                        help="Network topology: Barabási-Albert (scale-free), Watts-Strogatz (small-world), or Erdős-Rényi (random)")
            st.number_input("GRAPH_M",
                          key="cfg_GRAPH_M",
                          value=2,
                          min_value=1,
                          max_value=10,
                          help="Edges to attach per new node (Barabási-Albert scale-free networks)")
            st.number_input("GRAPH_K",
                          key="cfg_GRAPH_K",
                          value=4,
                          min_value=2,
                          max_value=20,
                          help="Nearest neighbors for rewiring (Watts-Strogatz small-world)")
            st.slider("GRAPH_P",
                     key="cfg_GRAPH_P",
                     value=0.1,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help="Rewiring probability (Watts-Strogatz): 0=regular lattice, 1=random graph")

        with col2:
            st.number_input("CAPACITY",
                          key="cfg_CAPACITY",
                          value=1.0,
                          min_value=0.1,
                          max_value=10.0,
                          step=0.1,
                          help="Position capacity: maximum comfortable occupancy")
            st.number_input("RESISTANCE",
                          key="cfg_RESISTANCE",
                          value=0.1,
                          min_value=0.0,
                          max_value=1.0,
                          step=0.05,
                          help="Congestion resistance: higher = slower congestion increase")
            st.number_input("FAILURE_THRESHOLD",
                          key="cfg_FAILURE_THRESHOLD",
                          value=2.0,
                          min_value=1.0,
                          max_value=10.0,
                          step=0.5,
                          help="Congestion level causing position failure")
            st.selectbox("REQ_INITIAL_DIST",
                        key="cfg_REQ_INITIAL_DIST",
                        options=["uniform", "normal", "beta", "clustered"],
                        help="Initial distribution of position requirements")
            st.slider("REQ_DRIFT_VAR",
                     key="cfg_REQ_DRIFT_VAR",
                     value=0.0,
                     min_value=0.0,
                     max_value=0.1,
                     step=0.001,
                     help=get_math_tooltip("REQ_DRIFT_VAR"))
    
    # Factions & Population
    with exp_factions:
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("N_FACTIONS",
                          key="cfg_N_FACTIONS",
                          value=60,
                          min_value=10,
                          max_value=500,
                          help="Number of competing factions in the simulation")
            st.selectbox("INIT_MODE",
                        key="cfg_INIT_MODE",
                        options=["fair", "adversarial", "clustered"],
                        help="Initialization mode: fair (equal), adversarial (unequal), clustered (ideological groups)")
            st.slider("INCUMBENT_SHARE",
                     key="cfg_INCUMBENT_SHARE",
                     value=0.0,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help=get_math_tooltip("INCUMBENT_SHARE"))
            st.number_input("INCUMBENT_SIZE",
                          key="cfg_INCUMBENT_SIZE",
                          value=10,
                          min_value=1,
                          max_value=100,
                          help="Number of incumbent factions")

        with col2:
            st.slider("AGENDA_DIST_MEAN",
                     key="cfg_AGENDA_DIST_MEAN",
                     value=0.5,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help="Mean of agenda distribution (ideological center)")
            st.slider("AGENDA_DIST_STD",
                     key="cfg_AGENDA_DIST_STD",
                     value=0.2,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help="Standard deviation of agenda distribution (ideological diversity)")
            st.selectbox("MOVEMENT_TYPE",
                        key="cfg_MOVEMENT_TYPE",
                        options=["random_walk", "greedy_perceived"],
                        help="Movement strategy: random walk or greedy optimization based on perceived fitness")
            st.slider("STAY_PROB",
                     key="cfg_STAY_PROB",
                     value=0.25,
                     min_value=0.0,
                     max_value=0.9,
                     step=0.05,
                     help=get_math_tooltip("STAY_PROB"))
    
    # Economics
    with exp_economics:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.slider("OVERHEAD",
                     key="cfg_OVERHEAD",
                     value=0.008,
                     min_value=0.0,
                     max_value=0.1,
                     step=0.001,
                     help=get_math_tooltip("OVERHEAD"))
            st.slider("DRAW",
                     key="cfg_DRAW",
                     value=0.05,
                     min_value=0.0,
                     max_value=0.5,
                     step=0.01,
                     help=get_math_tooltip("DRAW"))

        with col2:
            st.slider("YIELD",
                     key="cfg_YIELD",
                     value=0.15,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.01,
                     help=get_math_tooltip("YIELD"))
            st.slider("WIN_COST",
                     key="cfg_WIN_COST",
                     value=0.03,
                     min_value=0.0,
                     max_value=0.5,
                     step=0.01,
                     help=get_math_tooltip("WIN_COST"))

        with col3:
            st.slider("LOSE_COST",
                     key="cfg_LOSE_COST",
                     value=0.008,
                     min_value=0.0,
                     max_value=0.5,
                     step=0.01,
                     help=get_math_tooltip("LOSE_COST"))
    
    # Contests
    with exp_contests:
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("BID_FORMULA",
                        key="cfg_BID_FORMULA",
                        options=["multiplicative", "additive", "ratio"],
                        help="Bid calculation: multiplicative (default), additive, or ratio-based")
            st.slider("ALPHA",
                     key="cfg_ALPHA",
                     value=0.5,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help=get_math_tooltip("ALPHA"))

        with col2:
            st.selectbox("CONTEST_SELECTION",
                        key="cfg_CONTEST_SELECTION",
                        options=["weakest", "random", "fittest"],
                        help="How defenders are selected for contests")

    # Contagion & Perception
    with exp_contagion:
        col1, col2 = st.columns(2)
        with col1:
            st.slider("MU",
                     key="cfg_MU",
                     value=0.0,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help=get_math_tooltip("MU"))
            st.slider("LAMBDA_IMITATE",
                     key="cfg_LAMBDA_IMITATE",
                     value=0.3,
                     min_value=0.0,
                     max_value=1.0,
                     step=0.05,
                     help=get_math_tooltip("LAMBDA_IMITATE"))

        with col2:
            st.slider("NOISE",
                     key="cfg_NOISE",
                     value=0.0,
                     min_value=0.0,
                     max_value=0.5,
                     step=0.01,
                     help=get_math_tooltip("NOISE"))
            st.selectbox("CONTAGION_TRIGGER",
                        key="cfg_CONTAGION_TRIGGER",
                        options=["loss_only", "any_contest"],
                        help="When contagion occurs: only after losses, or after any contest")
    
    # Simulation Controls
    with exp_simulation:
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("N_TICKS",
                          key="cfg_N_TICKS",
                          value=10000,
                          min_value=100,
                          max_value=100000,
                          step=100,
                          help="Number of simulation ticks to run")
            st.number_input("RECORD_INTERVAL",
                          key="cfg_RECORD_INTERVAL",
                          value=10,
                          min_value=1,
                          max_value=100,
                          help="Interval for recording snapshots")
            st.number_input("RANDOM_SEED",
                          key="cfg_RANDOM_SEED",
                          value=42,
                          min_value=0,
                          max_value=1000000,
                          help="Random seed for reproducibility")

        with col2:
            st.checkbox("EARLY_STOP",
                       key="cfg_EARLY_STOP",
                       value=True,
                       help="Stop simulation early on monoculture/extinction")
            st.slider("MONOCULTURE_THRESHOLD",
                     key="cfg_MONOCULTURE_THRESHOLD",
                     value=0.95,
                     min_value=0.5,
                     max_value=1.0,
                     step=0.05,
                     help="Fraction of population for monoculture detection")
            st.checkbox("VERBOSE",
                       key="cfg_VERBOSE",
                       value=False,
                       help="Print detailed progress during simulation")

    # Theory System
    with exp_theory:
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("THEORY",
                        key="cfg_THEORY",
                        options=["classical", "marxist", "behavioral"],
                        help="Select socio-economic theory paradigm")

        with col2:
            # Show theory-specific parameters based on selection
            theory = st.session_state.get('cfg_THEORY', 'classical')

            if theory == 'marxist':
                st.number_input("MARXIST_EXPLOITATION_RATE",
                              key="cfg_MARXIST_EXPLOITATION_RATE",
                              value=0.3,
                              min_value=0.0,
                              max_value=1.0,
                              step=0.05,
                              help=get_math_tooltip("MARXIST_EXPLOITATION_RATE"))
                st.number_input("MARXIST_REVOLUTION_THRESHOLD",
                              key="cfg_MARXIST_REVOLUTION_THRESHOLD",
                              value=0.8,
                              min_value=0.5,
                              max_value=1.0,
                              step=0.05,
                              help="Gini threshold triggering revolt")
            elif theory == 'behavioral':
                st.number_input("BEHAVIORAL_LOSS_AVERSION",
                              key="cfg_BEHAVIORAL_LOSS_AVERSION",
                              value=2.0,
                              min_value=1.0,
                              max_value=5.0,
                              step=0.1,
                              help=get_math_tooltip("BEHAVIORAL_LOSS_AVERSION"))
                st.slider("BEHAVIORAL_HERDING_TENDENCY",
                         key="cfg_BEHAVIORAL_HERDING_TENDENCY",
                         value=0.2,
                         min_value=0.0,
                         max_value=1.0,
                         step=0.05,
                         help="Tendency to follow crowd behavior")
    
    # Experimental Extensions
    with st.expander("🧪 Experimental Extensions"):
        st.warning("⚠️ These features are experimental and turn the toy model into a more complex simulator.")
        
        col1, col2 = st.columns(2)
        with col1:
            st.checkbox("STRATEGIC_ENABLED",
                       key="cfg_STRATEGIC_ENABLED",
                       value=False,
                       help="Enable strategic learning agents with Q-learning (experimental)")
            if st.session_state.get('cfg_STRATEGIC_ENABLED', False):
                st.slider("LEARNING_RATE",
                         key="cfg_LEARNING_RATE",
                         value=0.1,
                         min_value=0.01,
                         max_value=0.5,
                         step=0.01,
                         help="Q-learning alpha: how quickly agents update beliefs")
                st.slider("DISCOUNT_FACTOR",
                         key="cfg_DISCOUNT_FACTOR",
                         value=0.95,
                         min_value=0.5,
                         max_value=0.99,
                         step=0.01,
                         help="Q-learning gamma: weight of future rewards")
                st.slider("EPSILON",
                         key="cfg_EPSILON",
                         value=0.1,
                         min_value=0.01,
                         max_value=0.5,
                         step=0.01,
                         help="Exploration rate for epsilon-greedy policy")
        
        with col2:
            st.info("More experimental extensions available via CLI: policy shocks, calibration, dynamic networks")


# ============================================================================
# TAB 2: RUN SIMULATION
# ============================================================================

with tab2:
    st.header("Run Simulation")
    
    # Render limitations banner
    render_limitations_banner()

    # Show current config summary
    with st.expander("📋 Current Configuration Summary", expanded=False):
        config_preview = {
            'ALPHA': st.session_state.get('cfg_ALPHA', 0.5),
            'MU': st.session_state.get('cfg_MU', 0.0),
            'NOISE': st.session_state.get('cfg_NOISE', 0.0),
            'N_FACTIONS': st.session_state.get('cfg_N_FACTIONS', 60),
            'N_POSITIONS': st.session_state.get('cfg_N_POSITIONS', 25),
            'N_TICKS': st.session_state.get('cfg_N_TICKS', 10000),
            'THEORY': st.session_state.get('cfg_THEORY', 'classical'),
            'STRATEGIC_ENABLED': st.session_state.get('cfg_STRATEGIC_ENABLED', False),
        }
        st.json(config_preview)

    # Validation: Check for conflicting flags
    cfg_dict_preview = {}
    for key in Config.__dataclass_fields__.keys():
        value = st.session_state.get(f'cfg_{key}', None)
        if value is not None:
            cfg_dict_preview[key] = value
    
    has_conflict, conflict_message = check_config_conflicts(cfg_dict_preview)
    
    if has_conflict:
        st.warning(f"⚠️ Configuration Conflicts Detected:\n\n{conflict_message}")

    # Quick options for long runs
    col_quick, col_space = st.columns([3, 1])
    with col_quick:
        quick_mode = st.checkbox(
            "⚡ Quick Mode",
            value=False,
            help="Reduce N_TICKS to 500 and adjust RECORD_INTERVAL for faster execution"
        )

    # Run button with validation
    col1, col2, col3 = st.columns([3, 1, 2])
    with col1:
        run_button = st.button("🚀 Run Simulation", type="primary", use_container_width=True,
                              disabled=st.session_state.simulation_running)
    
    with col3:
        # Export Notebook button
        if st.session_state.last_config:
            notebook_json = generate_notebook(st.session_state.last_config, 
                                              st.session_state.last_config.get('RANDOM_SEED', 42))
            st.download_button(
                label="📥 Export Reproducible Notebook (.ipynb)",
                data=notebook_json,
                file_name=f"crucible_notebook_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ipynb",
                mime="application/x-ipynb+json",
                use_container_width=True
            )
        else:
            st.button("📥 Export Reproducible Notebook", 
                     disabled=True, 
                     use_container_width=True,
                     help="Run a simulation first to generate notebook")

    with col2:
        if st.session_state.simulation_running:
            st.spinner("Running...")

    # Run simulation
    if run_button and not st.session_state.simulation_running:
        st.session_state.simulation_running = True
        st.session_state.simulation_complete = False

        # Create progress container
        progress_container = st.container()
        with progress_container:
            progress_bar = st.progress(0)
            status_text = st.empty()
            tick_counter = st.empty()

        try:
            # Build config from session state
            cfg_dict = {}
            for key in Config.__dataclass_fields__.keys():
                value = st.session_state.get(f'cfg_{key}', None)
                if value is not None:
                    cfg_dict[key] = value

            # Apply quick mode
            if quick_mode:
                status_text.text("Quick mode: Reducing simulation length...")
                cfg_dict['N_TICKS'] = min(cfg_dict.get('N_TICKS', 10000), 500)
                cfg_dict['RECORD_INTERVAL'] = max(cfg_dict.get('RECORD_INTERVAL', 10) // 2, 1)

            cfg = Config.from_dict(cfg_dict)
            st.session_state.last_config = cfg_dict

            # Run simulation with progress tracking
            status_text.text("Initializing simulation...")
            model = Model(cfg, seed=cfg.RANDOM_SEED)

            # Custom progress tracking wrapper
            status_text.text("Running simulation...")
            
            # Run with manual tick-by-tick progress for long simulations
            if cfg.N_TICKS > 100:
                # For longer runs, show tick progress
                for tick in range(cfg.N_TICKS):
                    model.step()
                    
                    # Update progress every 5% of ticks
                    if tick % max(1, cfg.N_TICKS // 20) == 0:
                        progress = min(100, int((tick / cfg.N_TICKS) * 100))
                        progress_bar.progress(progress)
                        tick_counter.text(f"Tick: {tick}/{cfg.N_TICKS}")
                
                # Finalize
                model.is_done = True
                summary = model.get_summary()
            else:
                # Short runs: just run normally
                summary = model.run(verbose=False)

            # Update progress
            progress_bar.progress(100)
            tick_counter.text(f"Tick: {cfg.N_TICKS}/{cfg.N_TICKS}")
            status_text.text("✅ Complete!")

            # Store results
            st.session_state.last_results = {
                'summary': summary,
                'snapshots': model.snapshot_log,
                'metrics': model.metrics,
            }
            st.session_state.simulation_complete = True
            st.session_state.simulation_running = False

            # Show success
            st.success("Simulation completed successfully!")
            st.rerun()

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            st.session_state.simulation_running = False
            st.session_state.simulation_complete = False
    
    # Show results if available
    if st.session_state.simulation_complete and st.session_state.last_results:
        results = st.session_state.last_results
        summary = results['summary']
        
        st.divider()
        st.subheader("📊 Results Summary")
        
        # Outcome metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            outcome = summary.get('outcome', 'unknown')
            outcome_emoji = {'healthy': '🟢', 'convergence': '🟡', 'monoculture': '🟠', 'extinction': '🔴'}.get(outcome, '⚪')
            st.metric("Outcome", f"{outcome_emoji} {outcome}")
        with col2:
            st.metric("Final Active", summary.get('final_active', 0))
        with col3:
            st.metric("Mean Fit", f"{summary.get('final_mean_fit', 0):.4f}")
        with col4:
            st.metric("Gini", f"{summary.get('final_gini', 0):.4f}")
        
        # Time series plots
        st.subheader("📈 Time Series")
        
        if results['snapshots']:
            df_snapshots = pd.DataFrame(results['snapshots'])
            
            # Create time series plot
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Mean Fit', 'Active Factions', 'Gini Coefficient', 'Monoculture Fraction'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            fig.add_trace(go.Scatter(x=df_snapshots['tick'], y=df_snapshots['mean_fit'],
                                    name='Mean Fit', line=dict(color='#1f77b4')),
                         row=1, col=1)
            
            fig.add_trace(go.Scatter(x=df_snapshots['tick'], y=df_snapshots['n_active'],
                                    name='Active', line=dict(color='#2ca02c')),
                         row=1, col=2)
            
            fig.add_trace(go.Scatter(x=df_snapshots['tick'], y=df_snapshots['gini'],
                                    name='Gini', line=dict(color='#ff7f0e')),
                         row=2, col=1)
            
            fig.add_trace(go.Scatter(x=df_snapshots['tick'], y=df_snapshots['monoculture_fraction'],
                                    name='Monoculture', line=dict(color='#d62728')),
                         row=2, col=2)
            
            fig.update_layout(height=600, showlegend=False)
            fig.update_xaxes(title_text="Tick")
            st.plotly_chart(fig, use_container_width=True)
        
        # Export options
        st.divider()
        st.subheader("💾 Export Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            # Export config as YAML
            config_yaml = f"""# CRUCIBLE Configuration
# Generated: {datetime.now().isoformat()}

"""
            for key, value in st.session_state.last_config.items():
                config_yaml += f"{key}: {value}\n"
            
            st.download_button(
                label="📥 Download Config (YAML)",
                data=config_yaml,
                file_name=f"crucible_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml",
                mime="text/yaml",
                use_container_width=True
            )
        
        with col2:
            # Export summary as JSON
            st.download_button(
                label="📥 Download Summary (JSON)",
                data=json.dumps(summary, indent=2, default=str),
                file_name=f"crucible_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col3:
            # Export snapshots as CSV
            if results['snapshots']:
                df_snapshots = pd.DataFrame(results['snapshots'])
                csv = df_snapshots.to_csv(index=False)
                st.download_button(
                    label="📥 Download Snapshots (CSV)",
                    data=csv,
                    file_name=f"crucible_snapshots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        # Reproducibility info
        st.info(f"""
        **Reproducibility Info:**
        - Random Seed: `{st.session_state.last_config.get('RANDOM_SEED', 42)}`
        - Timestamp: `{datetime.now().isoformat()}`
        - To reproduce: Use the same seed and configuration
        """)


# ============================================================================
# TAB 3: RESULTS (from previous runs)
# ============================================================================

with tab3:
    st.header("Results Analysis")
    
    # Render limitations banner
    render_limitations_banner()

    if not st.session_state.last_results:
        st.info("No simulation results yet. Run a simulation first!")
    else:
        results = st.session_state.last_results
        summary = results['summary']
        
        # Detailed metrics
        st.subheader("📊 Detailed Metrics")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Ticks", summary.get('total_ticks', 0))
            st.metric("Final Extinct", summary.get('final_extinct', 0))
            st.metric("Mean Fit (avg)", summary.get('mean_fit_over_time', 0))
        
        with col2:
            st.metric("Outcome", summary.get('outcome', 'unknown'))
            st.metric("Final Gini", f"{summary.get('final_gini', 0):.4f}")
            st.metric("Config", st.session_state.last_config.get('THEORY', 'classical'))
        
        # Metrics over time
        st.subheader("📈 Metrics Evolution")
        
        if results['metrics']:
            metrics_df = pd.DataFrame(results['metrics'])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=metrics_df['mean_fit'], name='Mean Fit', line=dict(color='#1f77b4')))
            fig.add_trace(go.Scatter(y=metrics_df['gini'], name='Gini', line=dict(color='#ff7f0e')))
            fig.add_trace(go.Scatter(y=metrics_df['n_active'], name='Active', line=dict(color='#2ca02c')))
            
            fig.update_layout(
                title="Metrics Over Time",
                xaxis_title="Record Interval",
                yaxis_title="Value",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# TAB 4: BATCH SWEEP
# ============================================================================

with tab4:
    st.header("🔬 Batch Parameter Sweep")
    st.markdown("Run multiple simulations across a parameter range to explore the parameter space.")
    
    # Render limitations banner
    render_limitations_banner()
    
    # Sweep configuration
    col1, col2 = st.columns(2)
    
    with col1:
        sweep_param = st.selectbox(
            "Parameter to Sweep",
            options=['ALPHA', 'MU', 'NOISE', 'REQ_DRIFT_VAR', 'INCUMBENT_SHARE'],
            help="Select which parameter to vary"
        )
        
        n_trials = st.number_input("Trials per Configuration",
                                   value=5,
                                   min_value=1,
                                   max_value=100,
                                   help="Number of trials per parameter value")
    
    with col2:
        # Parameter range
        if sweep_param in ['ALPHA', 'MU', 'INCUMBENT_SHARE']:
            min_val = st.number_input("Min Value", value=0.0, step=0.05)
            max_val = st.number_input("Max Value", value=1.0, step=0.05)
            step_val = st.number_input("Step", value=0.1, step=0.05)
        elif sweep_param == 'NOISE':
            min_val = st.number_input("Min Value", value=0.0, step=0.01)
            max_val = st.number_input("Max Value", value=0.2, step=0.01)
            step_val = st.number_input("Step", value=0.02, step=0.01)
        else:  # DRIFT_VAR
            min_val = st.number_input("Min Value", value=0.0, step=0.001, format="%.4f")
            max_val = st.number_input("Max Value", value=0.01, step=0.001, format="%.4f")
            step_val = st.number_input("Step", value=0.001, step=0.001, format="%.4f")
        
        param_values = np.arange(min_val, max_val + step_val/2, step_val).tolist()
        st.write(f"**Values:** {param_values}")
    
    # Run sweep button
    st.divider()
    
    if st.button("🚀 Run Parameter Sweep", type="primary", use_container_width=True,
                disabled=st.session_state.simulation_running):
        st.session_state.simulation_running = True
        st.session_state.sweep_results = None
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Build base config
            cfg_dict = {}
            for key in Config.__dataclass_fields__.keys():
                value = st.session_state.get(f'cfg_{key}', None)
                if value is not None:
                    cfg_dict[key] = value
            
            # Reduce ticks for sweeps
            cfg_dict['N_TICKS'] = min(cfg_dict.get('N_TICKS', 3000), 1000)
            
            cfg = Config.from_dict(cfg_dict)
            
            # Create sweep
            sweep = ParameterSweep(cfg, output_dir="data/gui_sweeps")
            
            param_grid = {sweep_param: param_values}
            
            status_text.text(f"Running sweep: {len(param_values)} values × {n_trials} trials = {len(param_values) * n_trials} runs")
            
            # Run sweep
            results = sweep.grid_sweep(
                param_grid=param_grid,
                n_trials=n_trials,
                verbose=False
            )
            
            progress_bar.progress(100)
            status_text.text("✅ Sweep complete!")
            
            st.session_state.sweep_results = {
                'param': sweep_param,
                'values': param_values,
                'results': results,
            }
            st.session_state.simulation_running = False
            
            st.success("Parameter sweep completed!")
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.session_state.simulation_running = False
    
    # Show sweep results
    if st.session_state.sweep_results:
        sweep_data = st.session_state.sweep_results
        
        st.divider()
        st.subheader(f"📊 Sweep Results: {sweep_data['param']}")
        
        # Aggregate results by parameter value
        agg_results = []
        for val in sweep_data['values']:
            matching = [r for r in sweep_data['results'] 
                       if r.get('sweep_params', {}).get(sweep_data['param']) == val 
                       and 'error' not in r]
            
            if matching:
                outcomes = [r.get('outcome', 'unknown') for r in matching]
                outcome_dist = {o: outcomes.count(o)/len(outcomes) for o in set(outcomes)}
                
                mean_fits = [r.get('final_mean_fit', 0) for r in matching]
                active = [r.get('final_active', 0) for r in matching]
                
                agg_results.append({
                    sweep_data['param']: val,
                    'mean_fit': np.mean(mean_fits),
                    'mean_fit_std': np.std(mean_fits),
                    'mean_active': np.mean(active),
                    **{f'outcome_{k}': v for k, v in outcome_dist.items()}
                })
        
        if agg_results:
            df_agg = pd.DataFrame(agg_results)
            
            # Plot results
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.line(df_agg, x=sweep_data['param'], y='mean_fit',
                             error_y='mean_fit_std',
                             title='Mean Fit vs Parameter',
                             markers=True)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.line(df_agg, x=sweep_data['param'], y='mean_active',
                             title='Active Factions vs Parameter',
                             markers=True)
                st.plotly_chart(fig, use_container_width=True)
            
            # Outcome distribution heatmap
            st.subheader("Outcome Distribution")
            
            outcome_cols = [c for c in df_agg.columns if c.startswith('outcome_')]
            if outcome_cols:
                df_outcomes = df_agg[[sweep_data['param']] + outcome_cols].copy()
                df_outcomes.columns = [sweep_data['param']] + [c.replace('outcome_', '') for c in outcome_cols]
                
                # Melt for heatmap
                df_melted = df_outcomes.melt(id_vars=[sweep_data['param']], 
                                            var_name='Outcome', 
                                            value_name='Frequency')
                
                fig = px.bar(df_melted, x=sweep_data['param'], y='Frequency',
                            color='Outcome', barmode='stack',
                            title='Outcome Distribution')
                st.plotly_chart(fig, use_container_width=True)
            
            # Data table
            st.subheader("📋 Detailed Results")
            st.dataframe(df_agg.round(4))


# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p><strong>CRUCIBLE</strong> - Competitive Resource Utilization Convergence in Bounded Load Environments</p>
    <p>A multi-agent simulation framework for studying institutional competition</p>
</div>
""", unsafe_allow_html=True)
