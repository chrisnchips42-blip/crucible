"""
CRUCIBLE Dynamic Network Evolution

Network topology that evolves based on:
- Faction capital and influence
- Alliance formation
- Regulatory capture (high-capital factions rewiring rules)
- Institutional change
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field


@dataclass
class DynamicNetworkConfig:
    """Configuration for dynamic network evolution."""
    # Edge dynamics
    edge_creation_prob: float = 0.01  # Probability of new edge per tick
    edge_deletion_prob: float = 0.005  # Probability of edge removal
    preferential_attachment: bool = True  # Rich-get-richer edge formation

    # Homophily
    homophily_strength: float = 0.3  # Preference for similar neighbors [0-1]
    homophily_attribute: str = "agenda"  # "agenda" or "capital"

    # Regulatory capture
    capture_threshold: float = 2.0  # Capital ratio for capture ability
    capture_cost: float = 0.1  # Capital cost to attempt capture
    capture_success_base: float = 0.3  # Base success probability

    # Alliance dynamics
    alliance_formation_prob: float = 0.02
    alliance_dissolution_prob: float = 0.01
    agenda_similarity_threshold: float = 0.3  # Max distance for alliance

    # Institutional change
    change_threshold: float = 0.5  # Fraction needed to trigger change
    change_cost: float = 0.05  # Cost per faction to participate


class DynamicNetwork:
    """
    Network that evolves based on faction behavior.
    
    Features:
    - Endogenous edge creation/deletion
    - Regulatory capture mechanics
    - Alliance networks
    - Institutional rule changes
    """
    
    def __init__(self, base_graph: nx.Graph, config: DynamicNetworkConfig = None):
        self.graph = base_graph.copy()
        self.config = config or DynamicNetworkConfig()
        
        # Track network history
        self.edge_history: List[Tuple[str, int, int]] = []  # (action, n1, n2)
        self.capture_events: List[dict] = []
        
        # Alliance network (separate from position network)
        self.alliance_graph = nx.Graph()
        
        # Institutional parameters (can be changed)
        self.institutional_params = {
            'ALPHA': 0.5,
            'MU': 0.0,
            'edge_cost': 0.0,
        }
    
    def step(self, factions: Dict, rng: np.random.Generator) -> dict:
        """
        Update network based on faction states.
        
        Returns dict of network changes.
        """
        changes = {
            'edges_added': 0,
            'edges_removed': 0,
            'captures': 0,
            'alliances_formed': 0,
            'alliances_dissolved': 0,
            'institutional_changes': [],
        }
        
        # Edge dynamics
        changes['edges_added'] += self._update_edges(factions, rng)
        changes['edges_removed'] += self._prune_edges(factions, rng)
        
        # Regulatory capture attempts
        changes['captures'] += self._check_capture_attempts(factions, rng)
        
        # Alliance dynamics
        changes['alliances_formed'] += self._update_alliances(factions, rng)
        
        # Record network state
        self._record_state()
        
        return changes
    
    def _update_edges(self, factions: Dict, rng: np.random.Generator) -> int:
        """Add new edges based on preferential attachment and homophily."""
        if not self.config.edge_creation_prob:
            return 0

        edges_added = 0
        nodes = list(self.graph.nodes())

        for node in nodes:
            if rng.random() > self.config.edge_creation_prob:
                continue

            # Get candidates (nodes not already connected)
            candidates = []
            candidate_scores = []

            for other_node in nodes:
                if other_node != node and not self.graph.has_edge(node, other_node):
                    other_occ = self._get_position_occupants(other_node, factions)
                    node_occ = self._get_position_occupants(node, factions)
                    
                    if other_occ and node_occ:
                        candidates.append(other_node)
                        
                        # Calculate connection score
                        score = 1.0
                        
                        # Preferential attachment component
                        if self.config.preferential_attachment:
                            other_cap = sum(f.capital for f in other_occ if not f.is_extinct)
                            score *= (1 + other_cap)
                        
                        # Homophily component
                        if self.config.homophily_strength > 0:
                            homophily_score = self._calculate_homophily(
                                node, other_node, factions
                            )
                            score *= (1 + self.config.homophily_strength * homophily_score)
                        
                        candidate_scores.append(score)

            if candidates and candidate_scores:
                # Normalize scores to probabilities
                total_score = sum(candidate_scores)
                if total_score > 0:
                    probs = [s / total_score for s in candidate_scores]
                    target = rng.choice(candidates, p=probs)
                    self.graph.add_edge(node, target)
                    edges_added += 1

        return edges_added

    def _calculate_homophily(self, node1: int, node2: int, 
                             factions: Dict) -> float:
        """
        Calculate homophily score between two nodes.
        
        Returns a score in [0, 1] where 1 means very similar.
        """
        occ1 = self._get_position_occupants(node1, factions)
        occ2 = self._get_position_occupants(node2, factions)
        
        if not occ1 or not occ2:
            return 0.0
        
        # Get average attribute values for each position
        if self.config.homophily_attribute == "agenda":
            attr1 = np.mean([f.agenda for f in occ1 if not f.is_extinct])
            attr2 = np.mean([f.agenda for f in occ2 if not f.is_extinct])
        else:  # capital
            attr1 = np.mean([f.capital for f in occ1 if not f.is_extinct])
            attr2 = np.mean([f.capital for f in occ2 if not f.is_extinct])
        
        # Convert distance to similarity score
        distance = abs(attr1 - attr2)
        if self.config.homophily_attribute == "capital":
            # Normalize capital distance
            distance = min(distance / max(1, max(attr1, attr2)), 1)
        
        return 1.0 - distance
    
    def _prune_edges(self, factions: Dict, rng: np.random.Generator) -> int:
        """Remove edges based on faction failures or low fit."""
        if not self.config.edge_deletion_prob:
            return 0
        
        edges_removed = 0
        edges_to_check = list(self.graph.edges())
        
        for edge in edges_to_check:
            if rng.random() > self.config.edge_deletion_prob:
                continue
            
            # Remove edge if both positions have extinct factions
            n1_occupants = self._get_position_occupants(edge[0], factions)
            n2_occupants = self._get_position_occupants(edge[1], factions)
            
            n1_extinct = all(f.is_extinct for f in n1_occupants) if n1_occupants else True
            n2_extinct = all(f.is_extinct for f in n2_occupants) if n2_occupants else True
            
            if n1_extinct and n2_extinct:
                self.graph.remove_edge(*edge)
                edges_removed += 1
        
        return edges_removed
    
    def _check_capture_attempts(self, factions: Dict, 
                                 rng: np.random.Generator) -> int:
        """
        Check for regulatory capture attempts.
        
        High-capital factions can attempt to rewire the network
        or change institutional parameters.
        """
        captures = 0
        
        # Find high-capital factions
        for faction in factions.values():
            if faction.is_extinct:
                continue
            
            # Calculate average capital
            avg_capital = np.mean([f.capital for f in factions.values() if not f.is_extinct])
            
            # Check if faction can attempt capture
            if faction.capital < avg_capital * self.config.capture_threshold:
                continue
            
            # Attempt capture with some probability
            if rng.random() > 0.1:  # 10% chance per tick
                continue
            
            # Pay cost
            faction.capital *= (1 - self.config.capture_cost)
            
            # Success probability increases with capital ratio
            capital_ratio = faction.capital / avg_capital
            success_prob = self.config.capture_success_base * np.log(capital_ratio + 1)
            
            if rng.random() < success_prob:
                # Successful capture!
                captures += 1
                
                # Capture options:
                capture_type = rng.choice(['rewire', 'parameter_change', 'barrier'])
                
                if capture_type == 'rewire':
                    # Rewire connections to favor this faction
                    self._capture_rewire(faction, factions, rng)
                
                elif capture_type == 'parameter_change':
                    # Change institutional parameters
                    self._capture_parameter_change(faction, rng)
                
                elif capture_type == 'barrier':
                    # Create barriers to entry
                    self._capture_barrier(faction, rng)
                
                self.capture_events.append({
                    'faction_id': faction.id,
                    'type': capture_type,
                    'capital_ratio': capital_ratio,
                })
        
        return captures
    
    def _capture_rewire(self, faction, factions: Dict, rng: np.random.Generator) -> None:
        """Rewire network to favor the capturing faction."""
        if faction.position_id is None:
            return
        
        # Add edges from this position to high-traffic nodes
        current_degree = self.graph.degree[faction.position_id]
        target_degree = current_degree + rng.integers(1, 4)
        
        other_nodes = [n for n in self.graph.nodes() 
                       if n != faction.position_id and 
                       not self.graph.has_edge(faction.position_id, n)]
        
        while self.graph.degree[faction.position_id] < target_degree and other_nodes:
            target = rng.choice(other_nodes)
            other_nodes.remove(target)
            self.graph.add_edge(faction.position_id, target)
    
    def _capture_parameter_change(self, faction, rng: np.random.Generator) -> None:
        """Change institutional parameters to favor capturer."""
        # Capturer typically wants lower ALPHA (more capital influence)
        change = rng.uniform(-0.1, 0.05)  # Slight bias toward lower ALPHA
        self.institutional_params['ALPHA'] = np.clip(
            self.institutional_params['ALPHA'] + change, 0, 1
        )
        
        # May also want lower MU (less imitation of others)
        if faction.capital > np.random.uniform(0, 3):
            self.institutional_params['MU'] = np.clip(
                self.institutional_params['MU'] - 0.05, 0, 1
            )
    
    def _capture_barrier(self, faction, rng: np.random.Generator) -> None:
        """Create barriers to entry (edge costs)."""
        self.institutional_params['edge_cost'] = rng.uniform(0.01, 0.05)
    
    def _update_alliances(self, factions: Dict, 
                          rng: np.random.Generator) -> int:
        """Update alliance network."""
        alliances_formed = 0
        
        # Get active factions
        active = [f for f in factions.values() if not f.is_extinct]
        
        # Check for new alliances
        for i, f1 in enumerate(active):
            for f2 in active[i+1:]:
                # Already allied?
                if self.alliance_graph.has_edge(f1.id, f2.id):
                    continue
                
                # Check agenda similarity
                agenda_distance = abs(f1.agenda - f2.agenda)
                
                if agenda_distance > self.config.agenda_similarity_threshold:
                    continue
                
                # Form alliance with some probability
                if rng.random() < self.config.alliance_formation_prob:
                    self.alliance_graph.add_edge(f1.id, f2.id)
                    alliances_formed += 1
        
        # Check for alliance dissolutions
        alliances_dissolved = 0
        for edge in list(self.alliance_graph.edges()):
            if rng.random() < self.config.alliance_dissolution_prob:
                self.alliance_graph.remove_edge(*edge)
                alliances_dissolved += 1
        
        return alliances_formed - alliances_dissolved
    
    def _get_position_occupants(self, position_id: int, 
                                 factions: Dict) -> List:
        """Get factions occupying a position."""
        occupants = []
        for faction in factions.values():
            if faction.position_id == position_id and not faction.is_extinct:
                occupants.append(faction)
        return occupants
    
    def _record_state(self) -> None:
        """Record current network state."""
        self.edge_history.append((
            'state',
            self.graph.number_of_edges(),
            self.alliance_graph.number_of_edges(),
        ))
    
    def get_network_metrics(self) -> Dict[str, float]:
        """Calculate current network metrics."""
        return {
            'n_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'avg_degree': np.mean([d for _, d in self.graph.degree()]),
            'clustering': nx.average_clustering(self.graph),
            'n_alliances': self.alliance_graph.number_of_edges(),
            'n_capture_events': len(self.capture_events),
            'institutional_ALPHA': self.institutional_params['ALPHA'],
            'institutional_MU': self.institutional_params['MU'],
        }
    
    def trigger_institutional_change(self, participating_factions: List,
                                      new_params: Dict[str, float]) -> bool:
        """
        Trigger institutional change via faction vote.
        
        Returns True if change was successful.
        """
        if not participating_factions:
            return False
        
        # Check if enough factions participate
        total_factions = len([f for f in participating_factions if not f.is_extinct])
        required = int(len(participating_factions) * self.config.change_threshold)
        
        if total_factions < required:
            return False
        
        # Apply changes (with costs)
        for faction in participating_factions[:required]:
            faction.capital *= (1 - self.config.change_cost)
        
        # Update parameters
        for param, value in new_params.items():
            if param in self.institutional_params:
                self.institutional_params[param] = np.clip(value, 0, 1)
        
        return True


class DemocracyLayer:
    """
    Democratic governance layer for institutional change.
    
    Factions can vote on:
    - ALPHA (merit vs capital weighting)
    - MU (contagion rules)
    - Network structure
    - Entry/exit rules
    """
    
    def __init__(self, dynamic_network: DynamicNetwork):
        self.network = dynamic_network
        self.proposals: List[dict] = []
        self.voting_history: List[dict] = []
    
    def propose_change(self, proposer, change_type: str, 
                       proposed_value: float, cost: float = 0.1) -> int:
        """Submit a proposal for institutional change."""
        proposal_id = len(self.proposals)
        
        proposal = {
            'id': proposal_id,
            'proposer_id': proposer.id,
            'type': change_type,
            'proposed_value': proposed_value,
            'cost': cost,
            'votes_for': 0,
            'votes_against': 0,
            'status': 'active',
        }
        
        # Pay proposal cost
        proposer.capital *= (1 - cost)
        
        self.proposals.append(proposal)
        return proposal_id
    
    def vote(self, faction, proposal_id: int, vote: bool) -> None:
        """Cast a vote on a proposal."""
        if proposal_id >= len(self.proposals):
            return
        
        proposal = self.proposals[proposal_id]
        
        if vote:
            proposal['votes_for'] += 1
        else:
            proposal['votes_against'] += 1
    
    def resolve_proposals(self, rng: np.random.Generator) -> List[dict]:
        """Resolve all active proposals."""
        resolved = []
        
        for proposal in self.proposals:
            if proposal['status'] != 'active':
                continue
            
            total_votes = proposal['votes_for'] + proposal['votes_against']
            
            if total_votes == 0:
                proposal['status'] = 'failed_no_quorum'
                resolved.append(proposal)
                continue
            
            # Simple majority wins
            if proposal['votes_for'] > proposal['votes_against']:
                proposal['status'] = 'passed'
                
                # Apply change
                if proposal['type'] in self.network.institutional_params:
                    self.network.institutional_params[proposal['type']] = proposal['proposed_value']
            else:
                proposal['status'] = 'failed'
            
            resolved.append(proposal)
        
        # Record history
        self.voting_history.extend(resolved)
        
        # Clean up old proposals
        self.proposals = [p for p in self.proposals if p['status'] == 'active']
        
        return resolved
    
    def get_participation_rate(self) -> float:
        """Calculate average voting participation rate."""
        if not self.voting_history:
            return 0.0
        
        total_votes = sum(p['votes_for'] + p['votes_against'] 
                         for p in self.voting_history)
        return total_votes / len(self.voting_history)


def create_dynamic_network(base_graph: nx.Graph, 
                           config: DynamicNetworkConfig = None) -> DynamicNetwork:
    """Factory function to create dynamic network."""
    return DynamicNetwork(base_graph, config)
