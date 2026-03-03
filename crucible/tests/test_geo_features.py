"""
CRUCIBLE Geopolitical Features Test Suite

Tests for:
- Faction template loading
- Scenario loading and execution
- Geopolitical model with 3D agenda
- Narrative engine output

Run with: pytest tests/test_geo_features.py -v
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def faction_loader():
    """Create FactionTemplateLoader instance."""
    from crucible.data.faction_loader import FactionTemplateLoader
    return FactionTemplateLoader()


@pytest.fixture
def scenario_loader():
    """Create ScenarioLoader instance."""
    from crucible.scenarios.scenario_loader import ScenarioLoader
    return ScenarioLoader()


@pytest.fixture
def narrative_engine():
    """Create NarrativeEngine instance."""
    from crucible.analysis.narrative import NarrativeEngine
    return NarrativeEngine()


# =============================================================================
# FACTION TEMPLATE LOADER TESTS
# =============================================================================

class TestFactionTemplateLoader:
    """Tests for FactionTemplateLoader class."""
    
    def test_loader_initialization(self, faction_loader):
        """Test that loader initializes correctly."""
        assert faction_loader is not None
        assert len(faction_loader.list_available()) > 0
    
    def test_list_available(self, faction_loader):
        """Test listing available templates."""
        available = faction_loader.list_available()
        
        # Check required factions exist
        required = [
            'united_states', 'china', 'russia', 'european_union',
            'india', 'brazil', 'saudi_arabia', 'iran',
            'north_korea', 'ukraine', 'israel', 'nato',
            'japan', 'taiwan'
        ]
        
        for faction in required:
            assert faction in available, f"Missing faction: {faction}"
    
    def test_get_template(self, faction_loader):
        """Test getting individual template."""
        template = faction_loader.get_template('united_states')
        
        assert template is not None
        assert template.display_name == "United States"
        assert template.capital == 85
        assert len(template.agenda) == 3
        assert template.agenda[0] == 0.85  # Economic
        assert template.agenda[1] == 0.85  # Governance
        assert template.agenda[2] == 0.90  # Foreign Policy
    
    def test_template_metadata(self, faction_loader):
        """Test template metadata fields."""
        template = faction_loader.get_template('china')
        
        assert 'population_millions' in template.metadata
        assert 'nuclear_weapons' in template.metadata
        assert 'un_security_council' in template.metadata
        assert 'description' in template.metadata
        
        assert template.metadata['population_millions'] == 1425
        assert template.metadata['nuclear_weapons'] is True
        assert template.metadata['un_security_council'] is True
    
    def test_get_scenario_factions(self, faction_loader):
        """Test getting multiple factions for scenario."""
        factions = faction_loader.get_scenario_factions([
            'united_states', 'china', 'russia'
        ])
        
        assert len(factions) == 3
        assert [f.name for f in factions] == [
            'united_states', 'china', 'russia'
        ]
    
    def test_get_scenario_factions_missing(self, faction_loader):
        """Test error handling for missing factions."""
        with pytest.raises(ValueError, match="not found"):
            faction_loader.get_scenario_factions(['nonexistent_faction'])
    
    def test_create_factions_for_model(self, faction_loader):
        """Test creating model-ready faction configs."""
        configs = faction_loader.create_factions_for_model(
            ['united_states', 'china'],
            seed=42
        )
        
        assert len(configs) == 2
        assert configs[0]['id'] == 0
        assert configs[1]['id'] == 1
        assert 0 < configs[0]['capital'] < 1  # Scaled to 0-1
        assert 0 <= configs[0]['agenda'] <= 1
    
    def test_filter_by_attribute(self, faction_loader):
        """Test filtering factions by attribute."""
        nuclear_states = faction_loader.filter_by_attribute(
            'nuclear_weapons', True
        )
        
        assert len(nuclear_states) >= 5  # USA, China, Russia, India, Israel, NK
    
    def test_search_templates(self, faction_loader):
        """Test searching templates."""
        results = faction_loader.search_templates('democratic')
        assert len(results) > 0
        
        # Search for nuclear - should find states with nuclear in description
        results = faction_loader.search_templates('nuclear')
        assert len(results) >= 2  # At least Russia and North Korea mention nuclear


# =============================================================================
# SCENARIO LOADER TESTS
# =============================================================================

class TestScenarioLoader:
    """Tests for ScenarioLoader class."""
    
    def test_loader_initialization(self, scenario_loader):
        """Test that scenario loader initializes correctly."""
        assert scenario_loader is not None
    
    def test_list_scenarios(self, scenario_loader):
        """Test listing available scenarios."""
        scenarios = scenario_loader.list_scenarios()
        
        assert len(scenarios) >= 4
        
        scenario_names = [s['name'] for s in scenarios]
        required = [
            'cold_war_2',
            'taiwan_strait',
            'middle_east_realignment',
            'multipolar_world'
        ]
        
        for name in required:
            assert name in scenario_names, f"Missing scenario: {name}"
    
    def test_get_scenario_info(self, scenario_loader):
        """Test getting scenario metadata."""
        info = scenario_loader.get_scenario_info('cold_war_2')
        
        assert info is not None
        assert info['name'] == "Cold War 2.0"
        assert 'factions' in info
        assert 'n_ticks' in info
        assert 'special_config' in info
        assert 'shocks' in info
        
        assert len(info['factions']) == 6  # USA, EU, NATO, China, Russia, India
        assert info['n_ticks'] == 5000
    
    def test_scenario_factions(self, scenario_loader):
        """Test scenario faction loading."""
        factions = scenario_loader.get_scenario_factions('cold_war_2')
        
        assert len(factions) == 6
        faction_names = [f.name for f in factions]
        assert 'united_states' in faction_names
        assert 'china' in faction_names
        assert 'russia' in faction_names
    
    def test_scenario_config(self, scenario_loader):
        """Test scenario configuration."""
        config = scenario_loader.get_scenario_config('cold_war_2')
        
        assert config is not None
        assert config.N_TICKS == 5000
        assert config.ALPHA == 0.6
        assert config.MU == 0.15
    
    def test_search_scenarios(self, scenario_loader):
        """Test searching scenarios."""
        results = scenario_loader.search_scenarios('war')
        assert len(results) > 0
        
        results = scenario_loader.search_scenarios('crisis')
        assert len(results) > 0


# =============================================================================
# COLD WAR 2.0 END-TO-END TEST
# =============================================================================

class TestColdWar2Scenario:
    """End-to-end test for Cold War 2.0 scenario."""
    
    def test_cold_war_2_full_run(self, scenario_loader, narrative_engine):
        """
        Run Cold War 2.0 scenario end-to-end and verify results.
        
        This is the main integration test for the geopolitical features.
        """
        # Load scenario
        model = scenario_loader.load('cold_war_2', seed=42)
        
        assert model is not None
        assert len(model.factions) == 6
        
        # Run simulation
        results = model.run()
        
        assert results is not None
        assert 'final_tick' in results or 'tick' in results
        
        # Verify factions exist
        assert len(model.factions) == 6
        
        # Generate narrative
        from crucible.analysis.narrative import SimulationResults
        
        narrative_results = convert_model_to_narrative(
            model, results, 'Cold War 2.0'
        )
        
        # Test headline generation
        headline = narrative_engine.generate_headline(narrative_results)
        assert isinstance(headline, str)
        assert len(headline) > 20
        
        # Test summary generation
        summary = narrative_engine.generate_summary(narrative_results)
        assert isinstance(summary, str)
        assert 'IMPORTANT:' in summary  # Disclaimer present
        
        # Test faction reports
        faction_report = narrative_engine.generate_faction_report(
            0, narrative_results
        )
        assert isinstance(faction_report, str)
        
        # Test key events
        key_events = narrative_engine.generate_key_events(
            narrative_results.event_history
        )
        assert isinstance(key_events, list)
        
        # Test full report
        full_report = narrative_engine.generate_full_report(narrative_results)
        assert 'headline' in full_report
        assert 'summary' in full_report
        assert 'faction_reports' in full_report
        assert 'key_events' in full_report


def convert_model_to_narrative(model, results: dict, scenario_name: str):
    """Helper to convert model results to narrative format."""
    from crucible.analysis.narrative import SimulationResults
    
    initial_capital = {}
    final_capital = {}
    final_agenda = {}
    surviving = []
    extinct = []
    faction_names = {}
    
    for fac_id, faction in model.factions.items():
        initial_capital[fac_id] = 1.0
        final_capital[fac_id] = faction.capital
        # Use standard agenda attribute (base Faction has single-dimension agenda)
        final_agenda[fac_id] = faction.agenda
        faction_names[fac_id] = f'Faction {fac_id}'
        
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


# =============================================================================
# GEOPOLITICAL MODEL TESTS
# =============================================================================

class TestGeopoliticalModel:
    """Tests for GeopoliticalModel class."""
    
    def test_model_initialization(self):
        """Test GeopoliticalModel initialization."""
        from crucible.extensions.geopolitical import (
            GeopoliticalModel, GeopoliticalConfig
        )
        
        config = GeopoliticalConfig(seed=42)
        model = GeopoliticalModel(config)
        
        assert model is not None
        assert model.config.n_positions == 25
        assert model.config.n_factions == 60
    
    def test_weights_validation(self):
        """Test that weights must sum to 1.0."""
        from crucible.extensions.geopolitical import GeopoliticalConfig
        
        with pytest.raises(ValueError, match="sum to 1.0"):
            GeopoliticalConfig(
                economic_weight=0.5,
                governance_weight=0.5,
                foreign_policy_weight=0.5  # Sum = 1.5
            )
    
    def test_add_faction_from_template(self):
        """Test adding factions from templates."""
        from crucible.extensions.geopolitical import (
            GeopoliticalModel, GeopoliticalConfig
        )
        
        config = GeopoliticalConfig(seed=42, n_factions=10)
        model = GeopoliticalModel(config)
        
        # Clear default factions and add from template
        model.factions.clear()
        
        faction = model.add_faction_from_template('united_states')
        
        assert faction is not None
        assert faction.name == "United States"
        assert faction.economic_position == 0.85
        assert faction.governance_position == 0.85
        assert faction.foreign_policy_position == 0.90
    
    def test_distance_calculation(self):
        """Test weighted distance calculation."""
        from crucible.extensions.geopolitical import (
            GeopoliticalModel, GeopoliticalConfig
        )
        import numpy as np
        
        config = GeopoliticalConfig(seed=42)
        model = GeopoliticalModel(config)
        
        agenda1 = np.array([0.8, 0.8, 0.8])
        agenda2 = np.array([0.2, 0.2, 0.2])
        
        distance = model.calculate_distance(agenda1, agenda2)
        
        assert distance > 0
        assert distance < np.sqrt(3)  # Max possible distance
    
    def test_dimension_importance(self):
        """Test dimension importance analysis."""
        from crucible.extensions.geopolitical import (
            GeopoliticalModel, GeopoliticalConfig
        )
        
        config = GeopoliticalConfig(seed=42, n_factions=20)
        model = GeopoliticalModel(config)
        model.run(n_ticks=100)
        
        importance = model.analyze_dimension_importance()
        
        assert 'economic' in importance
        assert 'governance' in importance
        assert 'foreign_policy' in importance


# =============================================================================
# NARRATIVE ENGINE TESTS
# =============================================================================

class TestNarrativeEngine:
    """Tests for NarrativeEngine class."""
    
    def test_engine_initialization(self, narrative_engine):
        """Test NarrativeEngine initialization."""
        assert narrative_engine is not None
    
    def test_generate_headline(self, narrative_engine):
        """Test headline generation."""
        from crucible.analysis.narrative import SimulationResults
        
        results = SimulationResults(
            scenario_name="Test Scenario",
            n_factions=10,
            n_positions=25,
            n_ticks=1000,
            final_capital={0: 2.0, 1: 1.0, 2: 0.5},
            initial_capital={0: 1.0, 1: 1.0, 2: 1.0},
            final_agenda={0: 0.8, 1: 0.5, 2: 0.2},
            extinct_factions=[2],
            surviving_factions=[0, 1],
            event_history=[]
        )
        
        headline = narrative_engine.generate_headline(results)
        
        assert isinstance(headline, str)
        assert len(headline) > 10
        assert len(headline) < 200
    
    def test_generate_summary(self, narrative_engine):
        """Test summary generation."""
        from crucible.analysis.narrative import SimulationResults
        
        results = SimulationResults(
            scenario_name="Test Scenario",
            n_factions=10,
            n_positions=25,
            n_ticks=1000,
            final_capital={0: 2.0, 1: 1.0},
            initial_capital={0: 1.0, 1: 1.0},
            final_agenda={0: 0.8, 1: 0.5},
            extinct_factions=[],
            surviving_factions=[0, 1],
            event_history=[]
        )
        
        summary = narrative_engine.generate_summary(results)
        
        assert isinstance(summary, str)
        assert DISCLAIMER_TEXT in summary
    
    def test_generate_faction_report(self, narrative_engine):
        """Test faction report generation."""
        from crucible.analysis.narrative import SimulationResults
        
        results = SimulationResults(
            scenario_name="Test",
            n_factions=3,
            n_positions=10,
            n_ticks=500,
            final_capital={0: 2.5, 1: 1.0, 2: 0.3},
            initial_capital={0: 1.0, 1: 1.0, 2: 1.0},
            final_agenda={0: 0.8, 1: 0.5, 2: 0.2},
            extinct_factions=[2],
            surviving_factions=[0, 1],
            event_history=[],
            faction_names={0: "USA", 1: "China", 2: "Russia"}
        )
        
        report = narrative_engine.generate_faction_report(0, results)
        
        assert isinstance(report, str)
        assert "USA" in report
    
    def test_generate_key_events(self, narrative_engine):
        """Test key events generation."""
        event_history = [
            {
                'event_type': 'FACTION_EXTINCT',
                'tick': 500,
                'data': {'faction_id': 2}
            },
            {
                'event_type': 'LEGITIMACY_CHANGED',
                'tick': 300,
                'data': {'new_value': 0.15}
            }
        ]
        
        events = narrative_engine.generate_key_events(event_history)
        
        assert isinstance(events, list)
        assert len(events) > 0
        assert any("tick" in e.lower() for e in events)
    
    def test_generate_full_report(self, narrative_engine):
        """Test full report generation."""
        from crucible.analysis.narrative import SimulationResults
        
        results = SimulationResults(
            scenario_name="Test Scenario",
            n_factions=5,
            n_positions=15,
            n_ticks=800,
            final_capital={0: 1.5, 1: 1.2, 2: 0.8},
            initial_capital={0: 1.0, 1: 1.0, 2: 1.0},
            final_agenda={0: 0.7, 1: 0.5, 2: 0.3},
            extinct_factions=[2],
            surviving_factions=[0, 1],
            event_history=[],
            faction_names={0: "Faction A", 1: "Faction B", 2: "Faction C"}
        )
        
        report = narrative_engine.generate_full_report(results)
        
        assert 'headline' in report
        assert 'summary' in report
        assert 'faction_reports' in report
        assert 'key_events' in report
        
        assert isinstance(report['headline'], str)
        assert isinstance(report['summary'], str)
        assert isinstance(report['faction_reports'], dict)
        assert isinstance(report['key_events'], list)


# =============================================================================
# CONSTANTS
# =============================================================================

DISCLAIMER_TEXT = (
    "IMPORTANT: This is a simplified computational model for exploratory "
    "purposes only. It does not predict real-world outcomes and should not "
    "be used as the basis for policy decisions. Results are illustrative of "
    "competitive dynamics under stated assumptions only."
)


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
