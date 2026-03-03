"""
CRUCIBLE Narrative Output Engine

Converts simulation results into readable English paragraphs for journalists
and policy makers. Uses template-based generation (no LLM API required).

Writing style: Journalistic, 8th grade reading level, avoids jargon.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import numpy as np


# =============================================================================
# DISCLAIMER TEXT (required at end of all summaries)
# =============================================================================

DISCLAIMER_TEXT = (
    "IMPORTANT: This is a simplified computational model for exploratory "
    "purposes only. It does not predict real-world outcomes and should not "
    "be used as the basis for policy decisions. Results are illustrative of "
    "competitive dynamics under stated assumptions only."
)


# =============================================================================
# TEMPLATE LIBRARY
# =============================================================================

class HeadlineTemplates:
    """Templates for generating headlines."""
    
    DOMINANCE = [
        "Simulation suggests {faction} consolidates dominance under current trajectory",
        "Model finds {faction} emerges as leading power in {scenario} scenario",
        "{faction} projected to strengthen position over simulation period",
    ]
    
    COLLAPSE = [
        "Simulation suggests {faction} bloc collapses to {winner} axis in {percent}% of runs",
        "Model finds instability leads to {winner} dominance in {scenario}",
        "{faction} influence declines significantly under tested conditions",
    ]
    
    INSTABILITY = [
        "Warning: All tested configurations produce instability within {ticks} ticks",
        "Model suggests high risk of systemic disruption in {scenario}",
        "Simulation indicates fragile balance with frequent power shifts",
    ]
    
    MULTIPOLAR = [
        "Simulation finds no single dominant power in {scenario} scenario",
        "Model suggests balanced competition among multiple actors",
        "Results indicate sustained multi-actor competition without clear winner",
    ]
    
    CONVERGENCE = [
        "Simulation suggests convergence toward {outcome} outcome",
        "Model finds actors increasingly similar over time",
        "Results indicate trend toward ideological homogeneity",
    ]


class SummaryTemplates:
    """Templates for generating summary paragraphs."""
    
    OPENING = [
        "In this simulation of {scenario}, {n_factions} actors competed over {n_ticks} time periods. "
        "The model tracked changes in resources, influence, and positioning across a network of {n_positions} key positions.",
        
        "This scenario modeled {n_factions} actors in a {scenario} setting over {n_ticks} simulation ticks. "
        "Actors competed for control of {n_positions} strategic positions while managing their resources and adapting to changing conditions.",
        
        "The {scenario} scenario ran for {n_ticks} ticks with {n_factions} competing actors. "
        "Throughout the simulation, actors vied for advantageous positions while their resources and influence fluctuated.",
    ]
    
    OUTCOME_DIST = [
        "By the end of the simulation, {surviving} of the original {n_factions} actors remained active. "
        "{outcome_desc}",
        
        "The final state showed {surviving} surviving actors out of {n_factions} initial participants. "
        "{outcome_desc}",
        
        "When the simulation concluded, {surviving} actors remained in the system. "
        "{outcome_desc}",
    ]
    
    BEST_PERFORMER = [
        "{faction} performed best among all actors. "
        "This actor {reason} and ended with {capital} times their starting resources.",
        
        "The strongest performer was {faction}, which {reason}. "
        "Final resource levels reached {capital} times the initial amount.",
        
        "{faction} emerged as the top performer. "
        "Through {reason}, this actor accumulated {capital} times their original resources.",
    ]
    
    WORST_PERFORMER = [
        "{faction} struggled the most, {reason}. "
        "This actor {extinction_status}.",
        
        "The weakest performer was {faction}, which {reason}. "
        "{extinction_status}",
        
        "{faction} faced the greatest challenges, {reason}. "
        "{extinction_status}",
    ]
    
    TURNING_POINT = [
        "A key turning point occurred at tick {tick}, when {event}. "
        "This event shifted the balance of competition significantly.",
        
        "The most significant event happened at tick {tick}: {event}. "
        "After this point, the simulation trajectory changed noticeably.",
        
        "At tick {tick}, a critical event occurred: {event}. "
        "This marked a shift in the overall dynamics of the simulation.",
    ]
    
    IMPLICATION = [
        "These results suggest that under the assumptions built into this model, "
        "{implication}. However, real-world outcomes depend on many factors not captured here.",
        
        "While simplified, this simulation hints that {implication}. "
        "Actual outcomes would depend on numerous additional variables.",
        
        "The model indicates {implication}, though this should be interpreted cautiously "
        "given the simplified nature of the simulation.",
    ]


class FactionReportTemplates:
    """Templates for faction-specific reports."""
    
    THRIVING = [
        "{faction} thrived throughout the simulation. "
        "Starting with {start_cap} resources, this actor ended with {end_cap} - a {change}% change. "
        "Their agenda position of {agenda} placed them {alignment} with the dominant trend.",
        
        "{faction} showed strong performance across the simulation period. "
        "Resources grew from {start_cap} to {end_cap} ({change}% change). "
        "With an agenda of {agenda}, this actor was {alignment} with prevailing conditions.",
    ]
    
    DECLINING = [
        "{faction} faced declining fortunes over time. "
        "Resources fell from {start_cap} to {end_cap} ({change}% change). "
        "Their agenda of {agenda} may have contributed to {alignment} with dominant positions.",
        
        "{faction} experienced resource decline throughout the run. "
        "Starting at {start_cap}, capital dropped to {end_cap} ({change}% change). "
        "An agenda position of {agenda} left this actor {alignment} with the mainstream.",
    ]
    
    EXTINCT = [
        "{faction} was eliminated from the simulation at tick {extinct_tick}. "
        "Starting resources of {start_cap} proved insufficient to maintain operations. "
        "This actor's agenda of {agenda} may have limited their competitive position.",
        
        "{faction} exited the simulation at tick {extinct_tick}. "
        "Despite beginning with {start_cap} resources, this actor could not sustain viability. "
        "Their agenda position of {agenda} contributed to competitive disadvantages.",
    ]
    
    STABLE = [
        "{faction} maintained relatively stable conditions. "
        "Resources shifted from {start_cap} to {end_cap} ({change}% change). "
        "An agenda of {agenda} kept this actor {alignment} with system requirements.",
        
        "{faction} showed steady performance without major swings. "
        "Capital moved from {start_cap} to {end_cap} ({change}% change). "
        "With agenda {agenda}, this actor remained {alignment} to prevailing norms.",
    ]


class EventTemplates:
    """Templates for converting events to plain English."""
    
    FACTION_EXTINCT = [
        "At tick {tick}, {faction} was eliminated from the system",
        "{faction} exited the simulation at tick {tick}",
        "The simulation lost {faction} at tick {tick}",
    ]
    
    LEGITIMACY_HIGH = [
        "System legitimacy rose to {value} at tick {tick}, indicating strong institutional support",
        "At tick {tick}, institutional legitimacy reached {value} - a high level",
        "Legitimacy climbed to {value} at tick {tick}, suggesting stable institutions",
    ]
    
    LEGITIMACY_LOW = [
        "System legitimacy fell to {value} at tick {tick}, signaling institutional stress",
        "At tick {tick}, legitimacy dropped to {value} - a concerning level",
        "Institutional legitimacy weakened to {value} at tick {tick}",
    ]
    
    CONTEST_UPSET = [
        "At tick {tick}, an underdog defeated a favored actor in a key contest",
        "A surprising contest outcome occurred at tick {tick} when a weaker actor prevailed",
        "Tick {tick} saw an unexpected contest result favoring the disadvantaged actor",
    ]
    
    RESOURCE_SHOCK = [
        "A resource shock at tick {tick} affected multiple actors",
        "At tick {tick}, resource availability shifted significantly",
        "Resource conditions changed abruptly at tick {tick}",
    ]


# =============================================================================
# NARRATIVE ENGINE
# =============================================================================

@dataclass
class SimulationResults:
    """Container for simulation results used by NarrativeEngine."""
    scenario_name: str
    n_factions: int
    n_positions: int
    n_ticks: int
    final_capital: Dict[int, float]
    initial_capital: Dict[int, float]
    final_agenda: Dict[int, float]
    extinct_factions: List[int]
    surviving_factions: List[int]
    event_history: List[Dict[str, Any]]
    capital_history: Optional[Dict[int, List[float]]] = None
    faction_names: Optional[Dict[int, str]] = None


class NarrativeEngine:
    """
    Converts simulation results into readable English narratives.
    
    This engine uses template-based generation to produce journalistic-style
    reports suitable for journalists and policy makers. No LLM API required.
    
    Writing level: 8th grade reading level
    Style: Journalistic, avoids academic jargon
    """
    
    def __init__(self, rng: Optional[np.random.Generator] = None):
        """
        Initialize the NarrativeEngine.
        
        Args:
            rng: Optional random number generator for template selection.
                 If None, uses default numpy RNG with seed 42.
        """
        self.rng = rng if rng is not None else np.random.default_rng(42)
    
    def _select_template(self, templates: List[str]) -> str:
        """Randomly select a template from the list."""
        idx = self.rng.integers(0, len(templates))
        return templates[idx]
    
    def _get_faction_name(self, faction_id: int, results: SimulationResults) -> str:
        """Get faction name or default to ID."""
        if results.faction_names and faction_id in results.faction_names:
            return results.faction_names[faction_id]
        return f"Faction {faction_id}"
    
    def _format_percent(self, value: float) -> str:
        """Format as percentage string."""
        return f"{value * 100:.1f}%"
    
    def _format_number(self, value: float) -> str:
        """Format number for readability."""
        if value >= 1000:
            return f"{value:.0f}"
        elif value >= 1:
            return f"{value:.2f}"
        else:
            return f"{value:.3f}"
    
    def _classify_outcome(self, results: SimulationResults) -> str:
        """Classify the overall outcome type."""
        survival_rate = len(results.surviving_factions) / max(results.n_factions, 1)
        
        if survival_rate < 0.3:
            return "extinction"
        elif survival_rate < 0.6:
            return "high_attrition"
        elif survival_rate < 0.9:
            return "moderate_attrition"
        else:
            return "low_attrition"
    
    def _get_alignment_description(self, agenda: float) -> tuple:
        """Get alignment description based on agenda value."""
        if agenda > 0.7:
            return "well aligned", "mainstream"
        elif agenda > 0.4:
            return "moderately aligned", "center"
        else:
            return "poorly aligned", "fringe"
    
    # ==========================================================================
    # PUBLIC API METHODS
    # ==========================================================================
    
    def generate_headline(self, results: SimulationResults) -> str:
        """
        Generate a single punchy headline summarizing the dominant outcome.
        
        Args:
            results: Simulation results container
            
        Returns:
            Headline string (plain English)
            
        Examples:
            >>> engine = NarrativeEngine()
            >>> headline = engine.generate_headline(results)
            >>> print(headline)
            "Simulation suggests democratic bloc consolidates dominance..."
        """
        survival_rate = len(results.surviving_factions) / max(results.n_factions, 1)
        
        # Find best performer
        if results.surviving_factions:
            best_id = max(
                results.surviving_factions,
                key=lambda f: results.final_capital.get(f, 0)
            )
            best_name = self._get_faction_name(best_id, results)
            best_mult = results.final_capital.get(best_id, 1) / max(results.initial_capital.get(best_id, 1), 0.001)
        else:
            best_id = None
            best_name = "No survivors"
            best_mult = 0
        
        # Determine outcome type and select template
        if survival_rate < 0.3:
            # High extinction - find who won
            if best_id is not None and best_mult > 2:
                template = self.rng.choice(HeadlineTemplates.COLLAPSE)
                return template.format(
                    faction="Competing",
                    winner=best_name,
                    percent=int(survival_rate * 100),
                    scenario=results.scenario_name
                )
            else:
                template = self.rng.choice(HeadlineTemplates.INSTABILITY)
                return template.format(
                    ticks=results.n_ticks // 3,
                    scenario=results.scenario_name
                )
        
        elif survival_rate > 0.8 and best_mult > 3:
            # Clear winner
            template = self.rng.choice(HeadlineTemplates.DOMINANCE)
            return template.format(
                faction=best_name,
                scenario=results.scenario_name
            )
        
        elif survival_rate > 0.7 and 0.5 < best_mult < 1.5:
            # Stable multipolar
            template = self.rng.choice(HeadlineTemplates.MULTIPOLAR)
            return template.format(scenario=results.scenario_name)
        
        else:
            # Convergence or moderate outcome
            template = self.rng.choice(HeadlineTemplates.CONVERGENCE)
            if survival_rate > 0.5:
                outcome = "stable competitive"
            else:
                outcome = "consolidated"
            return template.format(outcome=outcome)
    
    def generate_summary(self, results: SimulationResults) -> str:
        """
        Generate a 3-4 paragraph plain English summary.
        
        Covers:
        - What happened overall (outcome distribution)
        - Which faction performed best/worst and why
        - What the key turning point was
        - What this might suggest (carefully hedged)
        - Required disclaimer
        
        Args:
            results: Simulation results container
            
        Returns:
            Multi-paragraph summary string (plain English)
        """
        paragraphs = []
        
        # Paragraph 1: Overview
        opening = self._select_template(SummaryTemplates.OPENING)
        para1 = opening.format(
            scenario=results.scenario_name,
            n_factions=results.n_factions,
            n_ticks=results.n_ticks,
            n_positions=results.n_positions
        )
        paragraphs.append(para1)
        
        # Paragraph 2: Outcome distribution
        surviving = len(results.surviving_factions)
        extinct = len(results.extinct_factions)
        outcome_type = self._classify_outcome(results)
        
        if outcome_type == "extinction":
            outcome_desc = f"{extinct} actors ({self._format_percent(extinct / max(results.n_factions, 1))}) were eliminated, indicating harsh competitive conditions."
        elif outcome_type == "high_attrition":
            outcome_desc = f"{extinct} actors exited while {surviving} remained, showing significant competitive pressure."
        elif outcome_type == "moderate_attrition":
            outcome_desc = f"{extinct} actors were eliminated while {surviving} survived, reflecting moderate competition."
        else:
            outcome_desc = f"Most actors ({surviving} of {results.n_factions}) survived, suggesting relatively stable conditions."
        
        outcome_template = self._select_template(SummaryTemplates.OUTCOME_DIST)
        para2 = outcome_template.format(
            surviving=surviving,
            n_factions=results.n_factions,
            outcome_desc=outcome_desc
        )
        paragraphs.append(para2)
        
        # Paragraph 3: Best and worst performers
        if results.surviving_factions:
            # Best performer
            best_id = max(
                results.surviving_factions,
                key=lambda f: results.final_capital.get(f, 0)
            )
            best_name = self._get_faction_name(best_id, results)
            best_start = results.initial_capital.get(best_id, 1)
            best_end = results.final_capital.get(best_id, 0)
            best_mult = best_end / max(best_start, 0.001)
            best_reason = "successfully adapted to changing conditions and secured advantageous positions"
            
            best_template = self._select_template(SummaryTemplates.BEST_PERFORMER)
            para3a = best_template.format(
                faction=best_name,
                reason=best_reason,
                capital=self._format_number(best_mult)
            )
            
            # Worst performer
            if results.extinct_factions:
                worst_id = results.extinct_factions[0]
                worst_name = self._get_faction_name(worst_id, results)
                worst_extinct = "was eliminated before the simulation ended"
                worst_reason = "failed to secure sufficient resources and lost competitive position"
                
                worst_template = self._select_template(SummaryTemplates.WORST_PERFORMER)
                para3b = worst_template.format(
                    faction=worst_name,
                    reason=worst_reason,
                    extinction_status=worst_extinct
                )
                
                paragraphs.append(para3a + " " + para3b)
            else:
                paragraphs.append(para3a)
        
        # Paragraph 4: Turning point
        key_event = self._find_key_event(results.event_history)
        if key_event:
            turning_template = self._select_template(SummaryTemplates.TURNING_POINT)
            para4 = turning_template.format(
                tick=key_event.get('tick', 'unknown'),
                event=key_event.get('description', 'a significant shift occurred')
            )
            paragraphs.append(para4)
        
        # Paragraph 5: Implications (hedged)
        if results.surviving_factions and len(results.surviving_factions) > results.n_factions * 0.7:
            implication = "stable systems with diverse actors can persist under the modeled conditions"
        elif len(results.extinct_factions) > results.n_factions * 0.5:
            implication = "competitive pressures can lead to significant consolidation"
        else:
            implication = "outcomes depend sensitively on initial conditions and parameter choices"
        
        impl_template = self._select_template(SummaryTemplates.IMPLICATION)
        para5 = impl_template.format(implication=implication)
        paragraphs.append(para5)
        
        # Required disclaimer
        paragraphs.append(DISCLAIMER_TEXT)
        
        return "\n\n".join(paragraphs)
    
    def generate_faction_report(self, faction_id: int, results: SimulationResults) -> str:
        """
        Generate one paragraph report for a specific faction.
        
        Args:
            faction_id: ID of the faction to report on
            results: Simulation results container
            
        Returns:
            Single paragraph describing faction's trajectory
        """
        faction_name = self._get_faction_name(faction_id, results)
        start_cap = results.initial_capital.get(faction_id, 0)
        end_cap = results.final_capital.get(faction_id, 0)
        agenda = results.final_agenda.get(faction_id, 0.5)
        
        # Calculate change
        if start_cap > 0:
            change_pct = ((end_cap - start_cap) / start_cap) * 100
        else:
            change_pct = 0
        
        alignment, position = self._get_alignment_description(agenda)
        
        # Determine trajectory type
        is_extinct = faction_id in results.extinct_factions
        
        if is_extinct:
            # Find extinction tick from event history
            extinct_tick = "unknown"
            for event in results.event_history:
                if (event.get('event_type') == 'FACTION_EXTINCT' and 
                    event.get('data', {}).get('faction_id') == faction_id):
                    extinct_tick = event.get('tick', 'unknown')
                    break
            
            template = self._select_template(FactionReportTemplates.EXTINCT)
            return template.format(
                faction=faction_name,
                start_cap=self._format_number(start_cap),
                end_cap=self._format_number(end_cap),
                change=self._format_number(change_pct),
                agenda=self._format_number(agenda),
                extinct_tick=extinct_tick
            )
        
        elif change_pct > 20:
            template = self._select_template(FactionReportTemplates.THRIVING)
            return template.format(
                faction=faction_name,
                start_cap=self._format_number(start_cap),
                end_cap=self._format_number(end_cap),
                change=self._format_number(change_pct),
                agenda=self._format_number(agenda),
                alignment=alignment
            )
        
        elif change_pct < -20:
            template = self._select_template(FactionReportTemplates.DECLINING)
            return template.format(
                faction=faction_name,
                start_cap=self._format_number(start_cap),
                end_cap=self._format_number(end_cap),
                change=self._format_number(change_pct),
                agenda=self._format_number(agenda),
                alignment=alignment
            )
        
        else:
            template = self._select_template(FactionReportTemplates.STABLE)
            return template.format(
                faction=faction_name,
                start_cap=self._format_number(start_cap),
                end_cap=self._format_number(end_cap),
                change=self._format_number(change_pct),
                agenda=self._format_number(agenda),
                alignment=alignment
            )
    
    def generate_key_events(self, event_history: List[Dict[str, Any]], 
                            top_n: int = 10) -> List[str]:
        """
        Generate list of the most significant events as plain English sentences.
        
        Uses ContestResultEvent, FactionExtinctEvent, LegitimacyChangedEvent
        to identify turning points.
        
        Args:
            event_history: List of event dictionaries from simulation
            top_n: Number of top events to return (default 10)
            
        Returns:
            List of plain English event descriptions
        """
        significant_events = []
        
        for event in event_history:
            event_type = event.get('event_type', '')
            tick = event.get('tick', 0)
            data = event.get('data', {})
            
            # Faction extinction events (high priority)
            if event_type == 'FACTION_EXTINCT':
                faction_id = data.get('faction_id', 'unknown')
                significant_events.append({
                    'tick': tick,
                    'priority': 1,
                    'description': f"At tick {tick}, Faction {faction_id} was eliminated from the system",
                    'type': 'extinction'
                })
            
            # Legitimacy changes (high priority for extreme values)
            elif event_type == 'LEGITIMACY_CHANGED':
                value = data.get('new_value', 0.5)
                if value < 0.3 or value > 0.8:
                    level = "high" if value > 0.8 else "low"
                    significant_events.append({
                        'tick': tick,
                        'priority': 2,
                        'description': f"At tick {tick}, system legitimacy reached {level} level ({value:.2f})",
                        'type': 'legitimacy'
                    })
            
            # Contest results with upsets
            elif event_type == 'CONTEST_RESULT':
                winner_cap = data.get('winner_capital', 0)
                loser_cap = data.get('loser_capital', 0)
                if loser_cap > winner_cap * 1.5:  # Underdog won
                    significant_events.append({
                        'tick': tick,
                        'priority': 2,
                        'description': f"At tick {tick}, an underdog defeated a favored actor in a key contest",
                        'type': 'upset'
                    })
            
            # Resource shocks
            elif event_type == 'RESOURCE_SHOCK':
                magnitude = data.get('magnitude', 0)
                significant_events.append({
                    'tick': tick,
                    'priority': 3,
                    'description': f"At tick {tick}, a resource shock affected the system (magnitude: {magnitude:.2f})",
                    'type': 'shock'
                })
            
            # Position failures
            elif event_type == 'POSITION_FAILED':
                pos_id = data.get('position_id', 'unknown')
                significant_events.append({
                    'tick': tick,
                    'priority': 3,
                    'description': f"At tick {tick}, Position {pos_id} failed due to congestion",
                    'type': 'failure'
                })
        
        # Sort by priority then by tick
        significant_events.sort(key=lambda x: (x['priority'], x['tick']))
        
        # Return top N as plain strings
        return [e['description'] for e in significant_events[:top_n]]
    
    def _find_key_event(self, event_history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Find the single most significant event for summary."""
        events = self.generate_key_events(event_history, top_n=1)
        if events:
            # Extract tick and description from the formatted string
            event_str = events[0]
            parts = event_str.split(', ')
            if len(parts) >= 2:
                tick_str = parts[0].replace('At tick ', '')
                return {
                    'tick': tick_str,
                    'description': ', '.join(parts[1:])
                }
        return None
    
    def generate_full_report(self, results: SimulationResults) -> Dict[str, Any]:
        """
        Generate a complete narrative report package.
        
        Args:
            results: Simulation results container
            
        Returns:
            Dictionary with all report components:
            - headline: str
            - summary: str
            - faction_reports: Dict[int, str]
            - key_events: List[str]
        """
        return {
            'headline': self.generate_headline(results),
            'summary': self.generate_summary(results),
            'faction_reports': {
                fid: self.generate_faction_report(fid, results)
                for fid in set(results.surviving_factions + results.extinct_factions)
            },
            'key_events': self.generate_key_events(results.event_history),
        }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def results_from_model(model, scenario_name: str = "Custom") -> SimulationResults:
    """
    Convert a CRUCIBLE Model instance to SimulationResults.
    
    Args:
        model: CRUCIBLE Model instance (after running)
        scenario_name: Name for the scenario
        
    Returns:
        SimulationResults container
    """
    # Extract faction data
    initial_capital = {}
    final_capital = {}
    final_agenda = {}
    surviving = []
    extinct = []
    
    for fid, faction in model.factions.items():
        initial_capital[fid] = faction.capital  # This is final, need to track initial
        final_capital[fid] = faction.capital
        final_agenda[fid] = faction.agenda
        
        if hasattr(faction, 'is_extinct') and faction.is_extinct:
            extinct.append(fid)
        else:
            surviving.append(fid)
    
    # Get event history from model's event bus
    event_history = []
    if hasattr(model, 'event_log'):
        for event in model.event_log:
            if hasattr(event, 'to_dict'):
                event_history.append(event.to_dict())
            elif isinstance(event, dict):
                event_history.append(event)
    
    return SimulationResults(
        scenario_name=scenario_name,
        n_factions=len(model.factions),
        n_positions=len(model.positions),
        n_ticks=model.tick if hasattr(model, 'tick') else model.cfg.N_TICKS,
        final_capital=final_capital,
        initial_capital=initial_capital,  # Note: would need to track separately
        final_agenda=final_agenda,
        extinct_factions=extinct,
        surviving_factions=surviving,
        event_history=event_history,
    )
