"""
CRUCIBLE Theory System

Alternative socio-economic and game-theoretic paradigms for institutional competition.

Available theories:
- classical: Default CRUCIBLE model (neutral institutional competition)
- marxist: Class struggle with capitalist/worker dynamics
- behavioral: Cognitive biases affecting decision-making
- institutionalist: Endogenous rule evolution
- evolutionary: Strategy inheritance and mutation

Usage:
    from crucible.theories import TheoryManager, get_theory

    # Preferred: Create manager explicitly
    manager = TheoryManager.create()
    theory = manager.get_theory("marxist")

    # Or use convenience function (backward compatibility)
    theory = get_theory("classical")
"""

from .base import (
    TheoryPlugin, 
    TheoryManager, 
    theory_plugin,
    get_theory_manager,
    create_theory_manager,
    get_theory,
)
from .classical import ClassicalTheory

__all__ = [
    'TheoryPlugin',
    'TheoryManager',
    'theory_plugin',
    'ClassicalTheory',
    'get_theory',
    'get_theory_manager',
    'create_theory_manager',  # Preferred for dependency injection
]
