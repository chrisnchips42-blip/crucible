"""
CRUCIBLE JIT-Accelerated Helper Functions

Optional Numba/JIT acceleration for performance-critical loops.
Falls back to pure Python if Numba is not available.

Usage:
    from crucible.utils.jit_helpers import jit_bid_calculation, jit_contagion_check
    
    # Functions automatically use JIT if available
    bid = jit_bid_calculation(capital, fit, alpha, capital_visibility)
"""

import numpy as np
from typing import Optional, Tuple, List
import warnings

# Try to import Numba
try:
    from numba import jit, njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Create dummy decorators that return the original function
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


# ============================================================================
# JIT-Accelerated Bid Calculation
# ============================================================================

@njit(cache=True, fastmath=True)
def jit_bid_calculation(
    capital: float,
    fit: float,
    alpha: float,
    capital_visibility: float = 1.0,
    social_capital: float = 0.0,
    social_capital_weight: float = 0.0,
    bid_formula: int = 0,  # 0=multiplicative, 1=additive, 2=ratio
    rng_value: float = 0.0
) -> float:
    """
    JIT-accelerated bid calculation.
    
    Parameters:
        capital: Faction capital
        fit: Fit score (1 - |agenda - requirement|)
        alpha: Merit weight parameter
        capital_visibility: Visibility factor [0, 1]
        social_capital: Social capital score
        social_capital_weight: Weight for social capital
        bid_formula: 0=multiplicative, 1=additive, 2=ratio
        rng_value: Pre-generated random value for visibility noise
    
    Returns:
        Calculated bid score
    """
    # Normalize capital
    normalized_capital = capital / (capital + 1.0)
    
    # Apply capital visibility (imperfect information)
    if capital_visibility < 1.0:
        visibility_noise = (1.0 - capital_visibility) * 0.2
        perceived_capital = normalized_capital * (1.0 + visibility_noise * rng_value)
        perceived_capital = max(0.0, min(1.0, perceived_capital))
    else:
        perceived_capital = normalized_capital
    
    # Calculate base bid based on formula type
    if bid_formula == 0:  # multiplicative
        # Safe power calculation
        if perceived_capital > 0 and fit > 0:
            base_bid = (perceived_capital ** (1.0 - alpha)) * (fit ** alpha)
        else:
            base_bid = 0.0
    elif bid_formula == 1:  # additive
        base_bid = (1.0 - alpha) * perceived_capital + alpha * fit
    elif bid_formula == 2:  # ratio
        fit_safe = max(fit, 1e-10)
        if fit <= 0:
            base_bid = perceived_capital * 0.001
        else:
            base_bid = (perceived_capital ** (1.0 - alpha)) / (fit_safe ** (-alpha))
    else:
        base_bid = perceived_capital
    
    # Add social capital component
    if social_capital_weight > 0:
        social_bonus = social_capital * social_capital_weight
        base_bid *= (1.0 + social_bonus)
    
    return base_bid


@njit(cache=True, fastmath=True)
def jit_batch_bid_calculations(
    capitals: np.ndarray,
    fits: np.ndarray,
    alphas: np.ndarray,
    capital_visibilities: np.ndarray,
    social_capitals: np.ndarray,
    social_capital_weights: np.ndarray,
    bid_formulas: np.ndarray,
    rng_values: np.ndarray
) -> np.ndarray:
    """
    JIT-accelerated batch bid calculations.
    
    Parameters:
        capitals: Array of capital values
        fits: Array of fit values
        alphas: Array of alpha values
        capital_visibilities: Array of visibility values
        social_capitals: Array of social capital values
        social_capital_weights: Array of weight values
        bid_formulas: Array of formula type codes
        rng_values: Array of random values
    
    Returns:
        Array of calculated bids
    """
    n = len(capitals)
    bids = np.empty(n, dtype=np.float64)
    
    for i in range(n):
        bids[i] = jit_bid_calculation(
            capitals[i], fits[i], alphas[i],
            capital_visibilities[i], social_capitals[i],
            social_capital_weights[i], bid_formulas[i], rng_values[i]
        )
    
    return bids


# ============================================================================
# JIT-Accelerated Contagion Check
# ============================================================================

@njit(cache=True, fastmath=True)
def jit_contagion_check(
    mu: float,
    lambda_imitate: float,
    winner_agenda: float,
    loser_agenda: float,
    winner_capital: float,
    loser_capital: float,
    contagion_status_bias: float = 0.0,
    rng_value: float = 0.0
) -> Tuple[bool, float]:
    """
    JIT-accelerated contagion check.
    
    Parameters:
        mu: Base contagion probability
        lambda_imitate: Imitation rate parameter
        winner_agenda: Winner's agenda value
        loser_agenda: Loser's agenda value
        winner_capital: Winner's capital
        loser_capital: Loser's capital
        contagion_status_bias: Status bias parameter
        rng_value: Pre-generated random value [0, 1]
    
    Returns:
        Tuple of (should_apply_contagion, agenda_change_amount)
    """
    if mu <= 0:
        return False, 0.0
    
    # Bounded confidence: check distance
    agenda_distance = abs(winner_agenda - loser_agenda)
    
    # Imitation strength decays with distance
    # Using exp(-lambda * distance) approximation
    imitation_prob = mu * np.exp(-lambda_imitate * agenda_distance)
    
    # Apply status bias
    if contagion_status_bias > 0:
        capital_ratio = winner_capital / max(1.0, loser_capital)
        # tanh approximation for status bonus
        status_bonus = contagion_status_bias * np.tanh(capital_ratio - 1.0)
        imitation_prob *= (1.0 + status_bonus)
    
    # Check if contagion occurs
    if rng_value > imitation_prob:
        return False, 0.0
    
    # Calculate direction and step size
    direction = 1.0 if winner_agenda > loser_agenda else -1.0
    step_size = 0.01 + rng_value * (lambda_imitate - 0.01)
    
    return True, direction * step_size


@njit(cache=True, fastmath=True)
def jit_batch_contagion_checks(
    mu: float,
    lambda_imitate: float,
    winner_agendas: np.ndarray,
    loser_agendas: np.ndarray,
    winner_capitals: np.ndarray,
    loser_capitals: np.ndarray,
    contagion_status_bias: float = 0.0,
    rng_values: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    JIT-accelerated batch contagion checks.
    
    Parameters:
        mu: Base contagion probability
        lambda_imitate: Imitation rate parameter
        winner_agendas: Array of winner agendas
        loser_agendas: Array of loser agendas
        winner_capitals: Array of winner capitals
        loser_capitals: Array of loser capitals
        contagion_status_bias: Status bias parameter
        rng_values: Array of random values (or None)
    
    Returns:
        Tuple of (apply_flags array, change_amounts array)
    """
    n = len(winner_agendas)
    apply_flags = np.zeros(n, dtype=np.bool_)
    change_amounts = np.zeros(n, dtype=np.float64)
    
    if rng_values is None:
        rng_values = np.random.random(n)
    
    for i in range(n):
        apply_flags[i], change_amounts[i] = jit_contagion_check(
            mu, lambda_imitate,
            winner_agendas[i], loser_agendas[i],
            winner_capitals[i], loser_capitals[i],
            contagion_status_bias, rng_values[i]
        )
    
    return apply_flags, change_amounts


# ============================================================================
# JIT-Accelerated Fit Calculation
# ============================================================================

@njit(cache=True, fastmath=True)
def jit_calculate_fit(agenda: float, requirement: float) -> float:
    """
    JIT-accelerated fit calculation.
    
    Parameters:
        agenda: Faction agenda value
        requirement: Position requirement value
    
    Returns:
        Fit score [0, 1]
    """
    fit = 1.0 - abs(agenda - requirement)
    return max(0.0, fit)


@njit(cache=True, fastmath=True)
def jit_batch_calculate_fits(
    agendas: np.ndarray,
    requirements: np.ndarray
) -> np.ndarray:
    """
    JIT-accelerated batch fit calculations.
    
    Parameters:
        agendas: Array of agenda values
        requirements: Array of requirement values
    
    Returns:
        Array of fit scores
    """
    n = len(agendas)
    fits = np.empty(n, dtype=np.float64)
    
    for i in range(n):
        fit = 1.0 - abs(agendas[i] - requirements[i])
        fits[i] = max(0.0, fit)
    
    return fits


# ============================================================================
# JIT-Accelerated Resource Yield
# ============================================================================

@njit(cache=True, fastmath=True)
def jit_calculate_resource_yield(
    resource_stock: float,
    initial_stock: float,
    depletion_threshold: float,
    congestion_multiplier: float,
    sector_capital_importance: float,
    faction_capital: float
) -> float:
    """
    JIT-accelerated resource yield calculation.
    
    Parameters:
        resource_stock: Current resource stock
        initial_stock: Initial/max resource stock
        depletion_threshold: Threshold for depletion effects
        congestion_multiplier: Congestion-based multiplier
        sector_capital_importance: Sector's capital importance
        faction_capital: Faction's capital
    
    Returns:
        Calculated resource yield
    """
    # Resource availability factor
    if resource_stock <= 0:
        resource_factor = 0.0
    else:
        stock_ratio = resource_stock / initial_stock
        if stock_ratio > depletion_threshold:
            resource_factor = 1.0
        else:
            resource_factor = stock_ratio / depletion_threshold
    
    # Capital bonus
    capital_bonus = 1.0 + sector_capital_importance * (faction_capital / (faction_capital + 1.0))
    
    # Final yield
    yield_value = resource_factor * congestion_multiplier * capital_bonus
    
    return yield_value


# ============================================================================
# Pure Python Fallbacks (used when JIT is disabled or for small batches)
# ============================================================================

def py_bid_calculation(
    capital: float,
    fit: float,
    alpha: float,
    capital_visibility: float = 1.0,
    social_capital: float = 0.0,
    social_capital_weight: float = 0.0,
    bid_formula: str = "multiplicative",
    rng_value: float = 0.0
) -> float:
    """Pure Python bid calculation fallback."""
    import numpy as np
    
    normalized_capital = capital / (capital + 1)
    
    if capital_visibility < 1.0:
        visibility_noise = (1 - capital_visibility) * 0.2
        perceived_capital = normalized_capital * (1 + visibility_noise * rng_value)
        perceived_capital = np.clip(perceived_capital, 0, 1)
    else:
        perceived_capital = normalized_capital
    
    if bid_formula == "multiplicative":
        if perceived_capital > 0 and fit > 0:
            base_bid = (perceived_capital ** (1 - alpha)) * (fit ** alpha)
        else:
            base_bid = 0.0
    elif bid_formula == "additive":
        base_bid = (1 - alpha) * perceived_capital + alpha * fit
    elif bid_formula == "ratio":
        fit_safe = max(fit, 1e-10)
        if fit <= 0:
            base_bid = perceived_capital * 0.001
        else:
            base_bid = (perceived_capital ** (1 - alpha)) / (fit_safe ** (-alpha))
    else:
        base_bid = perceived_capital
    
    if social_capital_weight > 0:
        social_bonus = social_capital * social_capital_weight
        base_bid *= (1 + social_bonus)
    
    return base_bid


def py_contagion_check(
    mu: float,
    lambda_imitate: float,
    winner_agenda: float,
    loser_agenda: float,
    winner_capital: float,
    loser_capital: float,
    contagion_status_bias: float = 0.0,
    rng_value: float = 0.0
) -> Tuple[bool, float]:
    """Pure Python contagion check fallback."""
    import numpy as np
    
    if mu <= 0:
        return False, 0.0
    
    agenda_distance = abs(winner_agenda - loser_agenda)
    imitation_prob = mu * np.exp(-lambda_imitate * agenda_distance)
    
    if contagion_status_bias > 0:
        capital_ratio = winner_capital / max(1, loser_capital)
        status_bonus = contagion_status_bias * np.tanh(capital_ratio - 1)
        imitation_prob *= (1 + status_bonus)
    
    if rng_value > imitation_prob:
        return False, 0.0
    
    direction = 1 if winner_agenda > loser_agenda else -1
    step_size = 0.01 + rng_value * (lambda_imitate - 0.01)
    
    return True, direction * step_size


# ============================================================================
# Helper Functions for Easy Integration
# ============================================================================

def get_bid_function(use_jit: bool = None):
    """
    Get the appropriate bid calculation function.
    
    Parameters:
        use_jit: Force JIT usage (True/False) or auto-detect (None)
    
    Returns:
        Function handle for bid calculation
    """
    if use_jit is None:
        use_jit = NUMBA_AVAILABLE
    
    if use_jit and NUMBA_AVAILABLE:
        return jit_bid_calculation
    else:
        return py_bid_calculation


def get_contagion_function(use_jit: bool = None):
    """
    Get the appropriate contagion check function.
    
    Parameters:
        use_jit: Force JIT usage (True/False) or auto-detect (None)
    
    Returns:
        Function handle for contagion check
    """
    if use_jit is None:
        use_jit = NUMBA_AVAILABLE
    
    if use_jit and NUMBA_AVAILABLE:
        return jit_contagion_check
    else:
        return py_contagion_check


def is_jit_available() -> bool:
    """Check if Numba JIT is available."""
    return NUMBA_AVAILABLE


def get_jit_status() -> str:
    """Get human-readable JIT status."""
    if NUMBA_AVAILABLE:
        return "Numba JIT available and enabled"
    else:
        return "Numba not available, using pure Python fallback"


# Warm up JIT compilation on import (optional, adds ~100ms startup)
def _warmup_jit():
    """Pre-compile JIT functions to avoid first-call latency."""
    if not NUMBA_AVAILABLE:
        return
    
    try:
        # Warm up with sample data
        _ = jit_bid_calculation(1.0, 0.5, 0.5, 1.0, 0.0, 0.0, 0, 0.5)
        _ = jit_contagion_check(0.5, 0.3, 0.5, 0.4, 1.0, 1.0, 0.0, 0.5)
        _ = jit_calculate_fit(0.5, 0.6)
        _ = jit_calculate_resource_yield(50.0, 100.0, 0.2, 1.0, 0.5, 1.0)
    except Exception:
        pass  # Ignore warmup errors


# Auto-warmup on import
_warmup_jit()
