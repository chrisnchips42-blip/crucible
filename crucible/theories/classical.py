"""
Classical Theory - Default CRUCIBLE Model

The baseline institutional competition model with:
- Neutral faction behavior
- Standard contest resolution (fit + capital weighted)
- Basic economic dynamics
- Bounded-confidence contagion (optional)

This theory represents the "vanilla" CRUCIBLE simulation
without any additional socio-economic assumptions.
"""

from typing import Dict, Any, Optional, TYPE_CHECKING
import numpy as np

from crucible.theories.base import TheoryPlugin

if TYPE_CHECKING:
    from crucible.core.entities import Faction, Position
    from crucible.core.model import Model


class ClassicalTheory(TheoryPlugin):
    """
    Classical institutional competition theory.
    
    This is the default CRUCIBLE model with no additional
    socio-economic assumptions. Factions compete based on
    institutional fit and accumulated capital.
    """

    @property
    def name(self) -> str:
        return "classical"

    @property
    def display_name(self) -> str:
        return "Classical (Default)"

    @property
    def description(self) -> str:
        return "Baseline institutional competition with neutral faction behavior"

    @property
    def config_schema(self) -> Dict[str, Any]:
        return {}

    def activate(self, model: Optional['Model']) -> None:
        pass

    def get_metrics(self, model: 'Model') -> Dict[str, float]:
        """Return standard CRUCIBLE metrics."""
        active = [f for f in model.factions.values() if not f.is_extinct]
        if not active:
            return {}
        
        return {
            'n_active': len(active),
            'mean_capital': np.mean([f.capital for f in active]),
            'mean_fit': np.mean([f.fit_history[-1] if f.fit_history else 0 for f in active]),
        }
