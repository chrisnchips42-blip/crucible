"""
CRUCIBLE Preset Configurations

Pre-defined configurations mapping to political system archetypes.
"""

from ..config.config import Config


# ============================================================================
# POLITICAL SYSTEM PRESETS
# ============================================================================

def get_preset(name: str) -> Config:
    """
    Get a preset configuration by name.

    Args:
        name: Preset name (e.g., 'singapore', 'pure_merit', 'nordic')

    Returns:
        Config object with preset values
    """
    presets = {
        'singapore': lambda: create_singapore_preset(),
        'pure_merit': lambda: create_pure_merit_preset(),
        'nordic': lambda: create_nordic_preset(),
        'libertarian': lambda: create_libertarian_preset(),
        'authoritarian': lambda: create_authoritarian_preset(),
        'anarchic': lambda: create_anarchic_preset(),
        'technocracy': lambda: create_technocracy_preset(),
        'plutocracy': lambda: create_plutocracy_preset(),
        'democratic_socialism': lambda: create_democratic_socialism_preset(),
        'meritocratic_democracy': lambda: create_meritocratic_democracy_preset(),
        'strategic_revolt_test': lambda: create_strategic_revolt_test_preset(),
    }

    if name not in presets:
        available = ', '.join(presets.keys())
        raise ValueError(f"Unknown preset '{name}'. Available: {available}")

    return presets[name]()


def create_singapore_preset() -> Config:
    """
    Singapore: Hybrid Democratic Meritocracy

    Key features:
    - High merit weighting (ALPHA)
    - Low ideological conformity (MU)
    - Stable institutions (low drift)
    - Some noise for experimentation
    - Strong identity/ideological coherence
    - High system legitimacy
    """
    return Config(
        # Core parameters
        ALPHA=0.8,           # High merit weighting
        MU=0.15,             # Low contagion (pluralism)
        NOISE=0.05,          # Optimal noise for exploration
        REQ_DRIFT_VAR=0.0001,  # Very stable rules

        # Economics
        OVERHEAD=0.005,      # Low overhead (efficient gov)
        YIELD=0.18,          # High yield for competence
        WIN_COST=0.02,       # Low contest costs

        # Initialization
        INIT_MODE='fair',
        N_POSITIONS=25,
        N_FACTIONS=50,

        # Social mechanics
        IDENTITY_STRENGTH=0.6,       # Strong ideological coherence
        HOMOPHILY_STRENGTH=0.4,      # Moderate homophily (network stability)
        CONTEST_FREQUENCY=0.15,      # Regular but controlled competition
        CAPITAL_VISIBILITY=0.9,      # High transparency
        SOCIAL_CAPITAL_WEIGHT=0.2,   # Reputation matters
        SOCIAL_CAPITAL_DECAY=0.99,   # Slow decay (long memory)
        CONTAGION_STATUS_BIAS=0.3,   # Status-biased learning
        SYSTEM_LEGITIMACY=0.7,       # High institutional trust
        LEGITIMACY_SENSITIVITY=0.08, # Stable legitimacy

        # Simulation
        N_TICKS=5000,
        EARLY_STOP=True,

        # Description
        VERBOSE=True,
    )


def create_pure_merit_preset() -> Config:
    """
    Pure Meritocracy
    
    Key features:
    - ALPHA = 1.0 (pure fit, no capital influence)
    - MU = 0 (no contagion)
    - Baseline for comparison
    """
    return Config(
        ALPHA=1.0,           # Pure merit
        MU=0.0,              # No contagion
        NOISE=0.0,           # No noise
        REQ_DRIFT_VAR=0.0,   # Static requirements
        
        OVERHEAD=0.008,
        YIELD=0.15,
        
        INIT_MODE='fair',
        N_TICKS=5000,
    )


def create_nordic_preset() -> Config:
    """
    Nordic Social Democracy

    Key features:
    - Balanced merit and equality
    - Low overhead (efficient welfare)
    - Moderate noise (policy experimentation)
    - Stable institutions
    - High social capital and trust
    """
    return Config(
        ALPHA=0.6,           # Moderate merit
        MU=0.2,              # Some social learning
        NOISE=0.08,          # Policy experimentation
        REQ_DRIFT_VAR=0.0002,  # Gradual reform

        OVERHEAD=0.006,      # Efficient but redistributive
        YIELD=0.16,
        DRAW=0.04,           # Lower base draw (safety net)

        # Social mechanics
        IDENTITY_STRENGTH=0.4,       # Moderate identity (flexible)
        HOMOPHILY_STRENGTH=0.3,      # Moderate homophily
        CONTEST_FREQUENCY=0.12,      # Regular competition
        CAPITAL_VISIBILITY=0.85,     # High transparency
        ENTRY_COST=0.3,              # Moderate entry barriers
        SOCIAL_CAPITAL_WEIGHT=0.25,  # Reputation matters
        SOCIAL_CAPITAL_DECAY=0.97,   # Medium decay
        CONTAGION_STATUS_BIAS=0.15,  # Mild status bias
        SYSTEM_LEGITIMACY=0.75,      # High trust
        LEGITIMACY_SENSITIVITY=0.1,  # Responsive legitimacy

        INIT_MODE='fair',
        N_TICKS=5000,
    )


def create_libertarian_preset() -> Config:
    """
    Libertarian / Laissez-Faire
    
    Key features:
    - Low ALPHA (capital dominates)
    - Low overhead
    - No safety net
    """
    return Config(
        ALPHA=0.2,           # Capital-dominated
        MU=0.1,              # Low conformity
        NOISE=0.02,          # Low noise
        
        OVERHEAD=0.002,      # Minimal state
        YIELD=0.2,           # High returns to success
        DRAW=0.08,           # High base costs (no safety net)
        
        INIT_MODE='adversarial',
        INCUMBENT_SHARE=0.5, # Some initial inequality
        
        N_TICKS=5000,
    )


def create_authoritarian_preset() -> Config:
    """
    Authoritarian / Totalitarian

    Key features:
    - High MU (conformity pressure)
    - Low noise (controlled information)
    - Capital/force determines outcomes
    - Low transparency, high identity rigidity
    """
    return Config(
        ALPHA=0.3,           # Some merit, but force matters
        MU=0.8,              # High conformity
        LAMBDA_IMITATE=0.5,  # Strong imitation
        NOISE=0.01,          # Controlled information

        OVERHEAD=0.01,       # High state extraction
        YIELD=0.1,           # Lower returns

        # Social mechanics
        IDENTITY_STRENGTH=0.8,       # Rigid ideology
        HOMOPHILY_STRENGTH=0.6,      # High homophily (echo chambers)
        CONTEST_FREQUENCY=0.05,      # Controlled competition
        CAPITAL_VISIBILITY=0.3,      # Low transparency (opaque elite)
        ENTRY_COST=0.8,              # High entry barriers
        SOCIAL_CAPITAL_WEIGHT=0.4,   # Connections matter greatly
        CONTAGION_STATUS_BIAS=0.5,   # Strong status bias
        SYSTEM_LEGITIMACY=0.4,       # Moderate legitimacy (fear-based)
        LEGITIMACY_SENSITIVITY=0.15, # Volatile legitimacy

        INIT_MODE='adversarial',
        INCUMBENT_SHARE=0.7, # Entrenched elite

        N_TICKS=5000,
    )


def create_anarchic_preset() -> Config:
    """
    Anarchic / High-Change System

    Key features:
    - High drift (constant change)
    - Low overhead
    - No central authority
    - Low identity strength, high fluidity
    """
    return Config(
        ALPHA=0.5,           # Balanced
        MU=0.05,             # Low conformity
        NOISE=0.15,          # High uncertainty
        REQ_DRIFT_VAR=0.01,  # High environmental change

        OVERHEAD=0.001,      # Minimal extraction
        YIELD=0.1,

        # Social mechanics
        IDENTITY_STRENGTH=0.1,       # Very fluid identity
        HOMOPHILY_STRENGTH=0.1,      # Low homophily (open network)
        CONTEST_FREQUENCY=0.3,       # Frequent competition
        CAPITAL_VISIBILITY=0.95,     # High transparency
        ENTRY_COST=0.1,              # Low entry barriers
        EXIT_BARRIER=0.05,           # Low exit barriers
        SOCIAL_CAPITAL_WEIGHT=0.05,  # Reputation matters little
        SOCIAL_CAPITAL_DECAY=0.9,    # Fast decay (short memory)
        CONTAGION_STATUS_BIAS=0.05,  # Minimal status bias
        SYSTEM_LEGITIMACY=0.3,       # Low institutional trust
        LEGITIMACY_SENSITIVITY=0.2,  # Highly volatile legitimacy

        N_POSITIONS=30,      # More positions
        N_FACTIONS=80,       # More factions

        N_TICKS=5000,
    )


def create_technocracy_preset() -> Config:
    """
    Technocracy
    
    Key features:
    - Very high ALPHA (expert rule)
    - Low noise (data-driven)
    - Low drift (evidence-based stability)
    """
    return Config(
        ALPHA=0.95,          # Near-pure merit
        MU=0.1,              # Low conformity
        NOISE=0.02,          # Low noise (precision)
        REQ_DRIFT_VAR=0.0001,  # Evidence-based stability
        
        OVERHEAD=0.008,
        YIELD=0.2,           # High returns to expertise
        
        N_FACTIONS=40,       # Fewer, more competent factions
        
        N_TICKS=5000,
    )


def create_plutocracy_preset() -> Config:
    """
    Plutocracy / Kleptocracy
    
    Key features:
    - Very low ALPHA (wealth rules)
    - High incumbent advantage
    - Capital compounds
    """
    return Config(
        ALPHA=0.05,          # Near-pure capital
        MU=0.3,              # Moderate conformity
        NOISE=0.01,          # Low noise (controlled)
        
        OVERHEAD=0.015,      # High extraction
        YIELD=0.08,          # Low returns for non-elite
        
        INIT_MODE='adversarial',
        INCUMBENT_SHARE=0.8, # Extreme initial inequality
        INCUMBENT_SIZE=5,    # Small elite
        
        N_TICKS=5000,
    )


def create_democratic_socialism_preset() -> Config:
    """
    Democratic Socialism
    
    Key features:
    - Moderate ALPHA
    - Low overhead for essentials
    - High safety net
    - Worker participation
    """
    return Config(
        ALPHA=0.5,           # Balanced merit/equality
        MU=0.25,             # Social solidarity
        NOISE=0.06,          # Democratic experimentation
        
        OVERHEAD=0.008,
        YIELD=0.14,
        DRAW=0.03,           # Strong safety net
        
        INIT_MODE='fair',
        N_FACTIONS=70,       # Broad participation
        
        N_TICKS=5000,
    )


def create_meritocratic_democracy_preset() -> Config:
    """
    Meritocratic Democracy (Recommended Baseline)

    Key features:
    - High but not extreme ALPHA
    - Low MU (pluralism)
    - Optimal noise
    - Stable institutions

    This is the "best" system according to model results.
    """
    return Config(
        ALPHA=0.75,          # High merit
        MU=0.15,             # Low conformity
        NOISE=0.05,          # Optimal noise
        REQ_DRIFT_VAR=0.0002,  # Stable but adaptable

        OVERHEAD=0.006,      # Efficient
        YIELD=0.16,          # Good returns
        WIN_COST=0.025,      # Moderate contest costs
        LOSE_COST=0.006,

        INIT_MODE='fair',
        N_POSITIONS=25,
        N_FACTIONS=60,

        N_TICKS=5000,
        EARLY_STOP=True,
    )


def create_strategic_revolt_test_preset() -> Config:
    """
    Strategic Revolt Test (Experimental)
    
    Key features:
    - Strategic learning ENABLED (agents learn from experience)
    - High inequality conditions (triggers revolt mechanics)
    - Moderate merit weighting
    - Low system legitimacy (volatile)
    - High behavioral loss aversion
    
    Tests interaction between strategic learning and revolt dynamics.
    WARNING: Experimental feature - results may be unpredictable.
    """
    return Config(
        # Core parameters
        ALPHA=0.6,           # Moderate merit weighting
        MU=0.3,              # Moderate contagion
        NOISE=0.08,          # Some uncertainty
        
        # Economics - high inequality
        OVERHEAD=0.01,       # High overhead
        YIELD=0.12,          # Lower returns (stress)
        WIN_COST=0.04,       # High contest costs
        LOSE_COST=0.015,     # Significant loss penalty
        INCUMBENT_SHARE=0.6, # High initial inequality
        INCUMBENT_SIZE=5,    # Small elite
        
        # Theory - behavioral (loss aversion triggers revolt)
        THEORY='behavioral',
        BEHAVIORAL_LOSS_AVERSION=2.5,  # High sensitivity to losses
        BEHAVIORAL_HERDING_TENDENCY=0.4,  # Moderate herding
        
        # Social mechanics - low legitimacy
        SYSTEM_LEGITIMACY=0.3,       # Low trust
        LEGITIMACY_SENSITIVITY=0.2,  # Volatile
        IDENTITY_STRENGTH=0.4,       # Moderate identity
        HOMOPHILY_STRENGTH=0.3,      # Moderate clustering
        
        # Strategic learning ENABLED (experimental)
        STRATEGIC_ENABLED=True,
        LEARNING_RATE=0.15,          # Moderate learning speed
        DISCOUNT_FACTOR=0.9,         # Future-oriented
        EPSILON=0.15,                # Exploration
        
        # Simulation
        N_TICKS=8000,
        EARLY_STOP=False,  # Don't early stop - want to see revolt dynamics
        VERBOSE=True,
    )


# ============================================================================
# EXPERIMENT PRESETS
# ============================================================================

def get_experiment_preset(name: str) -> dict:
    """
    Get preset experiment configurations.
    
    Returns dict with param_grid for sweeps.
    """
    experiments = {
        'mu_alpha_phase': {
            'description': 'MU-ALPHA phase space mapping',
            'param_grid': {
                'MU': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                'ALPHA': [0.0, 0.25, 0.5, 0.75, 1.0],
            },
            'n_trials': 30,
        },
        'noise_optimization': {
            'description': 'Optimal noise detection',
            'param_grid': {
                'NOISE': [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2],
                'ALPHA': [0.5, 0.75],
            },
            'n_trials': 30,
        },
        'drift_interactions': {
            'description': 'Environmental drift effects',
            'param_grid': {
                'REQ_DRIFT_VAR': [0.0, 0.0001, 0.001, 0.01],
                'MU': [0.0, 0.5, 1.0],
            },
            'n_trials': 30,
        },
        'entrenchment': {
            'description': 'Incumbent entrenchment study',
            'base_config': create_plutocracy_preset(),
            'param_grid': {
                'ALPHA': [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
                'MU': [0.0, 0.3, 0.6],
            },
            'n_trials': 30,
        },
    }
    
    if name not in experiments:
        available = ', '.join(experiments.keys())
        raise ValueError(f"Unknown experiment '{name}'. Available: {available}")
    
    return experiments[name]


# ============================================================================
# PRESET LISTING
# ============================================================================

def list_presets() -> dict:
    """List all available presets with descriptions."""
    return {
        'political_systems': {
            'singapore': 'Hybrid democratic meritocracy (high ALPHA, low MU, stable)',
            'pure_merit': 'Pure meritocracy baseline (ALPHA=1, MU=0)',
            'nordic': 'Nordic social democracy (balanced, efficient, stable)',
            'libertarian': 'Laissez-faire capitalism (low ALPHA, low overhead)',
            'authoritarian': 'Authoritarian regime (high MU, controlled)',
            'anarchic': 'High-change anarchic system (high drift)',
            'technocracy': 'Rule by experts (very high ALPHA, low noise)',
            'plutocracy': 'Rule by wealth (very low ALPHA, high inequality)',
            'democratic_socialism': 'Democratic socialism (moderate, safety net)',
            'meritocratic_democracy': 'Meritocratic democracy (recommended baseline)',
            'strategic_revolt_test': '🧪 Strategic learning + revolt dynamics (EXPERIMENTAL)',
        },
        'experiments': {
            'mu_alpha_phase': 'MU-ALPHA phase space mapping',
            'noise_optimization': 'Optimal perceptual noise detection',
            'drift_interactions': 'Environmental drift interactions',
            'entrenchment': 'Incumbent entrenchment study',
        },
    }
