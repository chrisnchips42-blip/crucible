"""
Example Plugin: Hegemon Agent

An agent that tries to dominate the network by forming coalitions
and aggressively challenging opponents.
"""

from crucible.plugins import AgentPlugin
import numpy as np


class HegemonAgent:
    """
    Aggressive agent that seeks dominance.
    
    - Challenges any neighbor with lower capital
    - Forms coalitions with similar-agenda factions
    - Shares resources with coalition members
    """
    
    def __init__(self, faction_id, agenda, capital=1.0):
        self.id = faction_id
        self.agenda = agenda
        self.capital = capital
        self.position_id = None
        self.coalition_members = set()
        self.is_extinct = False
    
    def step(self, cfg, model, rng):
        # Apply overhead
        self.capital = max(0, self.capital - cfg.OVERHEAD)
        
        # If on a position, get yield
        if self.position_id is not None:
            pos = model.positions[self.position_id]
            if not pos.is_failed:
                fit = 1.0 - abs(self.agenda - pos.requirement)
                self.capital += cfg.YIELD * max(0, fit)
        
        # Check extinction
        if self.capital <= 0:
            self.is_extinct = True
    
    def choose_action(self, model, rng):
        """Choose aggressive action."""
        if self.position_id is None:
            return 'move_random'
        
        position = model.positions[self.position_id]
        
        # Challenge weakest neighbor if we have capital advantage
        neighbors = list(model.graph.neighbors(self.position_id))
        
        for neighbor_id in neighbors:
            neighbor_pos = model.positions[neighbor_id]
            for occupant_id in neighbor_pos.occupants:
                occupant = model.factions[occupant_id]
                if not occupant.is_extinct and occupant.capital < self.capital * 0.8:
                    return f'challenge_{neighbor_id}'
        
        # Otherwise move toward center
        return 'move_random'


class HegemonPlugin(AgentPlugin):
    """Plugin for Hegemon agent."""
    
    @property
    def name(self) -> str:
        return "hegemon"
    
    @property
    def version(self) -> str:
        return "1.0.0"
    
    @property
    def description(self) -> str:
        return "Aggressive agent that seeks network dominance through challenges and coalitions"
    
    def get_agent_class(self) -> type:
        return HegemonAgent
    
    @property
    def agent_config(self) -> dict:
        return {
            'challenge_threshold': 0.8,  # Challenge if capital > 80% of target
            'coalition_preference': True,
        }
    
    def activate(self) -> None:
        print("Hegemon agent plugin activated")
    
    def deactivate(self) -> None:
        print("Hegemon agent plugin deactivated")


# Auto-register when module is imported
from crucible.plugins import register_plugin
register_plugin(HegemonPlugin())
