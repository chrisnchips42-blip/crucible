"""CRUCIBLE Utilities Package"""

from .logging import setup_logger, format_p_value, format_significance
from .checkpoint import CheckpointManager, ResumableExperiment, Checkpoint
from .jit_helpers import (
    is_jit_available, get_jit_status,
    jit_bid_calculation, jit_contagion_check,
    jit_calculate_fit, jit_calculate_resource_yield,
    get_bid_function, get_contagion_function
)

__all__ = [
    'setup_logger', 'format_p_value', 'format_significance',
    'CheckpointManager', 'ResumableExperiment', 'Checkpoint',
    'is_jit_available', 'get_jit_status',
    'jit_bid_calculation', 'jit_contagion_check',
    'jit_calculate_fit', 'jit_calculate_resource_yield',
    'get_bid_function', 'get_contagion_function'
]
