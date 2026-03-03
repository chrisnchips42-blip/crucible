"""
CRUCIBLE Utilities
Logging, visualization helpers, and data handling.
"""

import logging
from pathlib import Path
import sys


def setup_logger(name: str = "crucible", 
                 level: int = logging.INFO,
                 log_file: str = None) -> logging.Logger:
    """
    Set up a logger for CRUCIBLE.
    
    Args:
        name: Logger name
        level: Logging level
        log_file: Optional file path for logging
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def format_p_value(p_value: float) -> str:
    """Format p-value for reporting."""
    if p_value < 0.001:
        return "p < 0.001"
    elif p_value < 0.01:
        return f"p = {p_value:.3f}"
    elif p_value < 0.05:
        return f"p = {p_value:.2f}"
    else:
        return f"p = {p_value:.3f}"


def format_significance(p_value: float, alpha: float = 0.01) -> str:
    """Format significance stars."""
    if p_value < 0.001:
        return "***"
    elif p_value < alpha:
        return "*"
    else:
        return "ns"
