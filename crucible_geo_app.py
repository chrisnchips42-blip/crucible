"""
CRUCIBLE Geopolitical Simulation Interface

Streamlit app for journalists and policy makers to explore geopolitical scenarios.
No Python visible. No parameter names on main screen. Advanced settings hidden.

Pages:
1. SCENARIO SELECTOR - Choose preset or build custom scenario
2. RESULTS - Narrative output, charts, key events, download
3. ABOUT - Model documentation and limitations

Usage:
    streamlit run crucible_geo_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import json
import io
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import CRUCIBLE geopolitical features
from crucible.scenarios.scenario_loader import ScenarioLoader, list_available_scenarios
from crucible.data.faction_loader import FactionTemplateLoader
from crucible.analysis.narrative import NarrativeEngine, SimulationResults, DISCLAIMER_TEXT
from crucible.extensions.geopolitical import GeopoliticalModel, GeopoliticalConfig


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="CRUCIBLE Geopolitical Simulator",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better readability
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .narrative-text {
        font-size: 1.1rem;
        line-height: 1.8;
        text-align: justify;
    }
    .key-event {
        background-color: #f0f0f0;
        padding: 0.5rem 1rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
    .disclaimer {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin-top: 2rem;
        font-size: 0.9rem;
    }
    .stButton>button {
        width: 100%;
        font-size: 1.1rem;
        padding: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False
if 'results' not in st.session_state:
    st.session_state.results = None
if 'scenario_name' not in st.session_state:
    st.session_state.scenario_name = None
if 'model' not in st.session_state:
    st.session_state.model = None


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def run_simulation(scenario_name: str, seed: int = 42) -> tuple:
    """
    Run a geopolitical simulation.
    
    Args:
        scenario_name: Name of the scenario
        seed: Random seed
        
    Returns:
        Tuple of (model, results, narrative_results)
    """
    loader = ScenarioLoader()
    model = loader.load(scenario_name, seed=seed)
    
    # Run the simulation
    results = model.run()
    
    # Convert to NarrativeEngine format
    narrative_results = convert_to_narrative_results(model, results, scenario_name)
    
    return model, results, narrative_results


def convert_to_narrative_results(model, results: dict, scenario_name: str) -> SimulationResults:
    """
    Convert model results to NarrativeEngine SimulationResults format.
    
    Args:
        model: GeopoliticalModel instance
        results: Raw results dictionary
        scenario_name: Name of the scenario
        
    Returns:
        SimulationResults object
    """
    # Extract faction data
    initial_capital = {}
    final_capital = {}
    final_agenda = {}
    surviving = []
    extinct = []
    faction_names = {}
    
    for fac_id, faction in model.factions.items():
        # Estimate initial capital (scaled from template)
        initial_capital[fac_id] = 1.0  # Baseline
        final_capital[fac_id] = faction.capital
        final_agenda[fac_id] = faction.governance_position  # Use governance as primary
        
        faction_names[fac_id] = getattr(faction, 'name', f'Faction {fac_id}')
        
        if getattr(faction, 'is_extinct', False):
            extinct.append(fac_id)
        else:
            surviving.append(fac_id)
    
    return SimulationResults(
        scenario_name=scenario_name,
        n_factions=len(model.factions),
        n_positions=len(model.positions),
        n_ticks=results.get('final_tick', model.tick),
        final_capital=final_capital,
        initial_capital=initial_capital,
        final_agenda=final_agenda,
        extinct_factions=extinct,
        surviving_factions=surviving,
        event_history=results.get('event_history', []),
        faction_names=faction_names
    )


def create_timeline_chart(model, results: dict) -> plt.Figure:
    """
    Create timeline chart of faction capital over time.
    
    Args:
        model: GeopoliticalModel instance
        results: Results dictionary
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Color by governance dimension
    colors = []
    for fac_id, faction in model.factions.items():
        gov = faction.governance_position
        # Blue for democratic (>0.5), red for authoritarian (<=0.5)
        if gov > 0.7:
            colors.append('#2E86AB')  # Blue
        elif gov > 0.5:
            colors.append('#56C596')  # Green-blue
        elif gov > 0.3:
            colors.append('#F6AE5D')  # Orange
        else:
            colors.append('#D75050')  # Red
    
    # Plot capital trajectories (simplified - would need history tracking)
    faction_ids = list(model.factions.keys())
    x = np.arange(model.tick)
    
    for i, (fac_id, faction) in enumerate(model.factions.items()):
        # For now, show final capital as horizontal line
        # Full implementation would track capital over time
        ax.axhline(y=faction.capital, color=colors[i], alpha=0.7, 
                   label=faction.name, linewidth=2)
    
    ax.set_xlabel('Simulation Tick', fontsize=12)
    ax.set_ylabel('Capital (Resources)', fontsize=12)
    ax.set_title('Faction Resources Over Time', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def format_download_text(narrative_results: dict, scenario_name: str) -> str:
    """
    Format results as plain text for download.
    
    Args:
        narrative_results: Dictionary from NarrativeEngine
        scenario_name: Scenario name
        
    Returns:
        Formatted text string
    """
    lines = [
        f"CRUCIBLE Geopolitical Simulation Results",
        f"=========================================",
        f"",
        f"Scenario: {scenario_name}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"HEADLINE",
        f"--------",
        f"{narrative_results['headline']}",
        f"",
        f"SUMMARY",
        f"-------",
        f"{narrative_results['summary']}",
        f"",
        f"KEY EVENTS",
        f"----------",
    ]
    
    for i, event in enumerate(narrative_results['key_events'], 1):
        lines.append(f"{i}. {event}")
    
    lines.extend([
        f"",
        f"FACTION REPORTS",
        f"---------------",
    ])
    
    for fac_id, report in narrative_results['faction_reports'].items():
        lines.append(f"\n{report}\n")
    
    lines.extend([
        f"",
        f"DISCLAIMER",
        f"----------",
        f"{DISCLAIMER_TEXT}",
    ])
    
    return "\n".join(lines)


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

st.sidebar.title("🌍 CRUCIBLE")
st.sidebar.markdown("**Geopolitical Simulator**")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Scenario Selector", "📈 Results", "ℹ️ About"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Simulation Settings**")

# Advanced settings expander
with st.sidebar.expander("⚙️ Advanced Settings"):
    seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=99999,
        value=42,
        help="Random seed for reproducibility"
    )
    
    st.markdown("**Model Parameters**")
    alpha = st.slider(
        "Merit Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="0 = pure capital, 1 = pure merit"
    )
    
    mu = st.slider(
        "Contagion (μ)",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        help="Ideological spread probability"
    )
    
    identity_strength = st.slider(
        "Identity Strength",
        min_value=0.0,
        max_value=1.0,
        value=0.75,
        step=0.05,
        help="Resistance to agenda change"
    )

st.sidebar.markdown("---")
st.sidebar.info(
    "**Tip:** Each simulation takes approximately 5 seconds to complete."
)


# =============================================================================
# PAGE 1: SCENARIO SELECTOR
# =============================================================================

if page == "📊 Scenario Selector":
    st.markdown('<p class="main-header">Choose a Geopolitical Scenario</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Select a preset scenario or build your own custom scenario</p>',
        unsafe_allow_html=True
    )
    
    # Scenario type selection
    scenario_type = st.radio(
        "Scenario Type",
        ["📋 Preset Scenario", "🔧 Custom Scenario"],
        horizontal=True
    )
    
    loader = ScenarioLoader()
    faction_loader = FactionTemplateLoader()
    
    if scenario_type == "📋 Preset Scenario":
        # Get available scenarios
        scenarios = loader.list_scenarios()
        scenario_options = {s['name']: s['description'] for s in scenarios}
        
        selected_scenario = st.selectbox(
            "Choose a scenario",
            options=list(scenario_options.keys()),
            format_func=lambda x: x.replace('_', ' ').title()
        )
        
        # Show scenario description
        if selected_scenario:
            info = loader.get_scenario_info(selected_scenario)
            if info:
                st.markdown(f"**Description:** {info['description'].strip()}")
                
                st.markdown("**Factions involved:**")
                faction_names = [
                    faction_loader.get_template(f).display_name 
                    for f in info['factions']
                    if faction_loader.get_template(f)
                ]
                st.write(", ".join(faction_names))
                
                st.markdown(f"**Duration:** {info['n_ticks']} ticks")
                
                if info['shocks']:
                    with st.expander("View scheduled events"):
                        for shock in info['shocks']:
                            st.markdown(f"- Tick {shock.get('tick', '?')}: {shock.get('description', 'Event')}")
    
    else:  # Custom Scenario
        st.markdown("**Select factions to include:**")
        
        available_factions = faction_loader.list_available()
        faction_display = {
            f: faction_loader.get_template(f).display_name 
            for f in available_factions
        }
        
        selected_factions = st.multiselect(
            "Choose factions",
            options=available_factions,
            format_func=lambda x: faction_display[x],
            default=['united_states', 'china', 'russia']
        )
        
        custom_name = st.text_input("Scenario name", value="Custom Scenario")
        custom_ticks = st.slider("Simulation duration", 1000, 10000, 3000, 500)
        
        if len(selected_factions) < 2:
            st.warning("Please select at least 2 factions")
    
    # Run button
    st.markdown("---")
    col1, col2 = st.columns([3, 1])
    
    with col1:
        run_button = st.button(
            "🚀 RUN SIMULATION",
            type="primary",
            use_container_width=True
        )
    
    if run_button:
        if scenario_type == "📋 Preset Scenario":
            scenario_to_run = selected_scenario
        else:
            if len(selected_factions) < 2:
                st.error("Please select at least 2 factions for custom scenario")
                scenario_to_run = None
            else:
                scenario_to_run = selected_scenario if selected_scenario else None
        
        if scenario_to_run or (scenario_type == "🔧 Custom Scenario" and len(selected_factions) >= 2):
            with st.spinner("Running simulation... This takes about 5 seconds."):
                try:
                    if scenario_type == "📋 Preset Scenario":
                        model, results, narrative_results = run_simulation(
                            scenario_to_run, seed=seed
                        )
                    else:
                        # Run custom scenario
                        config = GeopoliticalConfig(
                            seed=seed,
                            economic_weight=0.3,
                            governance_weight=0.4,
                            foreign_policy_weight=0.3
                        )
                        model = GeopoliticalModel(config)
                        
                        for fac_name in selected_factions:
                            model.add_faction_from_template(fac_name)
                        
                        results = model.run(custom_ticks)
                        narrative_results = convert_to_narrative_results(
                            model, results, custom_name
                        )
                    
                    # Store in session state
                    st.session_state.simulation_run = True
                    st.session_state.results = narrative_results
                    st.session_state.scenario_name = scenario_to_run or custom_name
                    st.session_state.model = model
                    
                    st.success("Simulation complete! Navigate to Results tab.")
                    
                    # Auto-navigate to results
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Simulation failed: {str(e)}")


# =============================================================================
# PAGE 2: RESULTS
# =============================================================================

elif page == "📈 Results":
    if not st.session_state.simulation_run:
        st.markdown('<p class="main-header">No Results Yet</p>', unsafe_allow_html=True)
        st.markdown(
            "Run a simulation first from the Scenario Selector page."
        )
        st.stop()
    
    results = st.session_state.results
    scenario_name = st.session_state.scenario_name
    model = st.session_state.model
    
    # Generate narrative
    engine = NarrativeEngine()
    narrative_output = engine.generate_full_report(results)
    
    # Headline
    st.markdown(f'<p class="main-header">{narrative_output["headline"]}</p>', 
                unsafe_allow_html=True)
    
    # Summary
    st.markdown("### Summary")
    st.markdown(
        f'<div class="narrative-text">{narrative_output["summary"]}</div>',
        unsafe_allow_html=True
    )
    
    # Timeline chart
    st.markdown("### Resource Timeline")
    fig = create_timeline_chart(model, {})
    st.pyplot(fig)
    
    # Key events
    st.markdown("### Key Events")
    for event in narrative_output['key_events']:
        st.markdown(f'<div class="key-event">• {event}</div>', 
                    unsafe_allow_html=True)
    
    # Expandable detailed statistics
    with st.expander("📊 See detailed statistics"):
        st.markdown("### Faction Statistics")
        
        stats_data = []
        for fac_id, faction in model.factions.items():
            stats_data.append({
                'Faction': faction.name,
                'Final Capital': f"{faction.capital:.3f}",
                'Economic': f"{faction.economic_position:.2f}",
                'Governance': f"{faction.governance_position:.2f}",
                'Foreign Policy': f"{faction.foreign_policy_position:.2f}",
                'Status': 'Extinct' if getattr(faction, 'is_extinct', False) else 'Active'
            })
        
        stats_df = pd.DataFrame(stats_data)
        st.dataframe(stats_df, use_container_width=True)
        
        st.markdown("### Individual Faction Reports")
        for fac_id, report in narrative_output['faction_reports'].items():
            st.markdown(f"**{model.factions[fac_id].name}**")
            st.markdown(report)
            st.markdown("---")
    
    # Download button
    st.markdown("---")
    download_text = format_download_text(narrative_output, scenario_name)
    
    st.download_button(
        label="📥 Download Summary (.txt)",
        data=download_text,
        file_name=f"crucible_{scenario_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain"
    )


# =============================================================================
# PAGE 3: ABOUT
# =============================================================================

elif page == "ℹ️ About":
    st.markdown('<p class="main-header">About CRUCIBLE</p>', unsafe_allow_html=True)
    
    # What this model is
    st.markdown("### What This Model Is")
    st.markdown("""
    CRUCIBLE (Competitive Resource Utilization Convergence in Bounded Load Environments)
    is a computational simulation of geopolitical competition. It models how actors
    compete for positions of influence while managing resources and adapting to
    changing conditions.
    
    **Key features:**
    - Three-dimensional agenda space (Economic, Governance, Foreign Policy)
    - Real-world faction templates based on 2023-2024 data
    - Preset geopolitical scenarios (Cold War 2.0, Taiwan Strait, etc.)
    - Narrative output for easy interpretation
    """)
    
    # What it is NOT
    st.markdown("### What This Model Is NOT")
    st.warning("""
    ⚠️ **This is NOT a predictive model.**
    
    - Does NOT predict real-world outcomes
    - Does NOT account for all relevant factors
    - Should NOT be used as the sole basis for policy decisions
    - Does NOT replace expert analysis or intelligence
    
    This is a **toy model** for exploring competitive dynamics under simplified
    assumptions. Results are illustrative only.
    """)
    
    # How to interpret results
    st.markdown("### How to Interpret Results")
    st.markdown("""
    **Headlines** summarize the dominant outcome pattern.
    
    **Summaries** describe:
    - Overall outcome (survival rates, attrition)
    - Best and worst performers
    - Key turning points
    - Cautious implications
    
    **Key Events** highlight critical moments in the simulation.
    
    **Faction Reports** show individual trajectories.
    
    **Remember:** Run multiple simulations with different seeds to see the
    range of possible outcomes. Single runs are illustrative, not definitive.
    """)
    
    # Documentation link
    st.markdown("### Documentation")
    st.markdown("""
    For full technical documentation, see:
    - [Technical Reference](crucible_technical.pdf) - API documentation
    - [Thesis](crucible_thesis.pdf) - Model description and limitations
    
    Source code available at project repository.
    """)
    
    # Author credit
    st.markdown("---")
    st.markdown("""
    **CRUCIBLE Geopolitical Simulator**
    
    Developed by Chris Hildebrand
    
    Licensed under MIT License
    """)
    
    # Disclaimer
    st.markdown(f'<div class="disclaimer"><strong>DISCLAIMER:</strong> {DISCLAIMER_TEXT}</div>',
                unsafe_allow_html=True)
