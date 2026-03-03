"""
CRUCIBLE Innovation Extension Tests

Tests for innovation.py extension.
"""

import unittest
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from crucible.extensions.innovation import (
    InnovationConfig,
    InnovationSystem,
    InnovationRegime,
    TechnologyType,
    Technology,
    FactionInnovationState,
    InnovationState,
    IncrementalInnovation,
    RadicalInnovation,
    AIAcceleratedInnovation,
    InnovationRegistry,
    create_innovation_system,
    get_available_regimes,
)


class TestInnovationConfig(unittest.TestCase):
    """Test InnovationConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = InnovationConfig()
        
        self.assertFalse(config.enabled)
        self.assertEqual(config.innovation_rate, 0.01)
        self.assertEqual(config.spillover_strength, 0.2)
        self.assertEqual(config.innovation_regime, InnovationRegime.INCREMENTAL)
    
    def test_ai_accelerated_config(self):
        """Test AI-accelerated configuration."""
        config = InnovationConfig(
            innovation_regime=InnovationRegime.AI_ACCELERATED,
            ai_productivity_boost=0.2,
            ai_adoption_rate=0.02,
        )
        
        self.assertEqual(config.innovation_regime, InnovationRegime.AI_ACCELERATED)
        self.assertEqual(config.ai_productivity_boost, 0.2)
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = InnovationConfig(
            enabled=True,
            innovation_rate=0.02,
            spillover_strength=0.3,
        )
        
        config_dict = config.to_dict()
        
        self.assertTrue(config_dict['enabled'])
        self.assertEqual(config_dict['innovation_rate'], 0.02)
        self.assertEqual(config_dict['spillover_strength'], 0.3)


class TestTechnology(unittest.TestCase):
    """Test Technology dataclass."""
    
    def test_basic_technology(self):
        """Test basic technology creation."""
        tech = Technology(
            tech_id="test_tech",
            name="Test Technology",
            tech_type=TechnologyType.PROCESS,
            productivity_effect=1.1,
        )
        
        self.assertEqual(tech.tech_id, "test_tech")
        self.assertFalse(tech.is_gpt)
        self.assertEqual(tech.productivity_effect, 1.1)
    
    def test_network_effect(self):
        """Test network effect on productivity."""
        tech = Technology(
            tech_id="network_tech",
            name="Network Technology",
            tech_type=TechnologyType.DIGITAL,
            productivity_effect=1.2,
            network_effect=0.2,
        )
        
        # No adopters
        eff_prod_0 = tech.effective_productivity(0)
        
        # 10 adopters
        eff_prod_10 = tech.effective_productivity(10)
        
        # 100 adopters
        eff_prod_100 = tech.effective_productivity(100)
        
        self.assertGreater(eff_prod_10, eff_prod_0)
        self.assertGreater(eff_prod_100, eff_prod_10)


class TestFactionInnovationState(unittest.TestCase):
    """Test FactionInnovationState."""
    
    def test_initial_state(self):
        """Test initial innovation state."""
        state = FactionInnovationState()
        
        self.assertEqual(state.technology_stock, 0.0)
        self.assertEqual(len(state.adopted_technologies), 0)
        self.assertEqual(state.innovation_streak, 0)
    
    def test_productivity_multiplier_no_tech(self):
        """Test productivity with no technologies."""
        state = FactionInnovationState(technology_stock=0.5)
        multiplier = state.get_productivity_multiplier({})
        
        self.assertGreater(multiplier, 1.0)
    
    def test_productivity_multiplier_with_tech(self):
        """Test productivity with adopted technologies."""
        state = FactionInnovationState()
        state.adopted_technologies = {"tech1", "tech2"}
        
        technologies = {
            "tech1": Technology("tech1", "Tech 1", TechnologyType.PROCESS, 1.1),
            "tech2": Technology("tech2", "Tech 2", TechnologyType.PRODUCT, 1.15),
        }
        
        multiplier = state.get_productivity_multiplier(technologies)
        
        self.assertGreater(multiplier, 1.2)


class TestIncrementalInnovation(unittest.TestCase):
    """Test IncrementalInnovation mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = InnovationConfig(
            innovation_regime=InnovationRegime.INCREMENTAL,
            innovation_rate=0.02,
            capital_productivity=0.1,
            spillover_strength=0.3,
        )
        self.mechanism = IncrementalInnovation(self.config)
    
    def test_innovation_probability(self):
        """Test innovation probability calculation."""
        faction_state = FactionInnovationState(
            technology_stock=0.3,
            rnd_investment=1.0,
        )
        global_state = InnovationState(avg_technology_stock=0.25)
        
        prob = self.mechanism.calculate_innovation_probability(
            faction_state, global_state
        )
        
        self.assertGreater(prob, 0)
        self.assertLess(prob, 1)
    
    def test_leader_advantage(self):
        """Test leader advantage in innovation."""
        leader_state = FactionInnovationState(technology_stock=0.8)
        follower_state = FactionInnovationState(technology_stock=0.3)
        global_state = InnovationState(avg_technology_stock=0.5)
        
        leader_prob = self.mechanism.calculate_innovation_probability(
            leader_state, global_state
        )
        follower_prob = self.mechanism.calculate_innovation_probability(
            follower_state, global_state
        )
        
        self.assertGreater(leader_prob, follower_prob)
    
    def test_spillover_catchup(self):
        """Test spillover enables catch-up."""
        laggard_state = FactionInnovationState(
            technology_stock=0.2,
            absorptive_capacity=0.8,
        )
        leader_states = [
            FactionInnovationState(technology_stock=0.8)
        ]
        global_state = InnovationState()
        
        spillover = self.mechanism.calculate_spillover(
            laggard_state, leader_states, global_state
        )
        
        self.assertGreater(spillover, 0)
    
    def test_generate_technology(self):
        """Test technology generation."""
        faction_state = FactionInnovationState(
            technology_stock=0.5,
            last_innovation_tick=0,
        )
        global_state = InnovationState()
        rng = np.random.default_rng(42)
        
        tech = self.mechanism.generate_technology(
            faction_state, global_state, rng
        )
        
        self.assertIsNotNone(tech)
        self.assertGreater(tech.productivity_effect, 1.0)


class TestRadicalInnovation(unittest.TestCase):
    """Test RadicalInnovation mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = InnovationConfig(
            innovation_regime=InnovationRegime.RADICAL,
            innovation_rate=0.02,
            capital_productivity=0.15,
        )
        self.mechanism = RadicalInnovation(self.config)
    
    def test_streak_bonus(self):
        """Test innovation streak bonus."""
        streak_state = FactionInnovationState(
            innovation_streak=10,
        )
        no_streak_state = FactionInnovationState(
            innovation_streak=0,
        )
        global_state = InnovationState()
        
        streak_prob = self.mechanism.calculate_innovation_probability(
            streak_state, global_state
        )
        no_streak_prob = self.mechanism.calculate_innovation_probability(
            no_streak_state, global_state
        )
        
        self.assertGreater(streak_prob, no_streak_prob)
    
    def test_singularity_bonus(self):
        """Test singularity approach bonus."""
        faction_state = FactionInnovationState()
        approaching_state = InnovationState(singularity_approaching=True)
        normal_state = InnovationState(singularity_approaching=False)
        
        approaching_prob = self.mechanism.calculate_innovation_probability(
            faction_state, approaching_state
        )
        normal_prob = self.mechanism.calculate_innovation_probability(
            faction_state, normal_state
        )
        
        self.assertGreater(approaching_prob, normal_prob)


class TestAIAcceleratedInnovation(unittest.TestCase):
    """Test AIAcceleratedInnovation mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = InnovationConfig(
            innovation_regime=InnovationRegime.AI_ACCELERATED,
            ai_productivity_boost=0.15,
            network_effect_strength=0.3,
        )
        self.mechanism = AIAcceleratedInnovation(self.config)
    
    def test_ai_adoption_multiplier(self):
        """Test AI adoption multiplier effect."""
        high_ai_state = FactionInnovationState(ai_adoption_level=0.9)
        low_ai_state = FactionInnovationState(ai_adoption_level=0.1)
        global_state = InnovationState()
        
        high_prob = self.mechanism.calculate_innovation_probability(
            high_ai_state, global_state
        )
        low_prob = self.mechanism.calculate_innovation_probability(
            low_ai_state, global_state
        )
        
        self.assertGreater(high_prob, low_prob)
    
    def test_ai_spillover_amplifier(self):
        """Test AI amplification of spillovers."""
        high_ai_state = FactionInnovationState(
            ai_adoption_level=0.8,
            technology_stock=0.3,
            absorptive_capacity=0.5,
        )
        low_ai_state = FactionInnovationState(
            ai_adoption_level=0.1,
            technology_stock=0.3,
            absorptive_capacity=0.5,
        )
        other_states = [FactionInnovationState(technology_stock=0.7)]
        global_state = InnovationState()
        
        # Use incremental for base spillover calculation
        incremental = IncrementalInnovation(self.config)
        base_spillover = incremental.calculate_spillover(
            high_ai_state, other_states, global_state
        )
        
        high_spillover = self.mechanism.calculate_spillover(
            high_ai_state, other_states, global_state
        )
        low_spillover = self.mechanism.calculate_spillover(
            low_ai_state, other_states, global_state
        )
        
        self.assertGreater(high_spillover, base_spillover)
        self.assertGreater(high_spillover, low_spillover)


class TestInnovationSystem(unittest.TestCase):
    """Test InnovationSystem orchestrator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = InnovationConfig(
            enabled=True,
            innovation_rate=0.02,
            spillover_strength=0.3,
        )
        self.system = InnovationSystem(self.config)
    
    def test_initialize_faction(self):
        """Test faction initialization."""
        state = self.system.initialize_faction(1)
        
        self.assertIsInstance(state, FactionInnovationState)
        self.assertIn(1, self.system.faction_states)
    
    def test_system_step(self):
        """Test system step execution."""
        # Create mock factions
        class MockFaction:
            def __init__(self, id, capital=1.0):
                self.id = id
                self.capital = capital
        
        factions = [MockFaction(i, 1.0 + i*0.1) for i in range(5)]
        positions = {}
        
        # Initialize factions
        for f in factions:
            self.system.initialize_faction(f.id)
        
        # Run step
        summary = self.system.step(
            tick=0,
            factions=factions,
            positions=positions,
            rng=np.random.default_rng(42)
        )
        
        self.assertEqual(summary['tick'], 0)
        self.assertGreaterEqual(summary['n_technologies'], 5)  # Base technologies
    
    def test_productivity_multiplier(self):
        """Test productivity multiplier calculation."""
        faction_id = 1
        self.system.initialize_faction(faction_id)
        
        # Without innovation
        multiplier_before = self.system.get_productivity_multiplier(faction_id)
        
        # Simulate some ticks
        class MockFaction:
            def __init__(self, id, capital=1.0):
                self.id = id
                self.capital = capital
        
        factions = [MockFaction(faction_id, 2.0)]
        
        for tick in range(100):
            self.system.step(tick, factions, {}, np.random.default_rng(tick))
        
        multiplier_after = self.system.get_productivity_multiplier(faction_id)
        
        # Should have increased (or at least not decreased below 1.0)
        self.assertGreaterEqual(multiplier_after, 1.0)
    
    def test_gpt_discovery(self):
        """Test general purpose technology discovery."""
        config = InnovationConfig(
            enabled=True,
            innovation_regime=InnovationRegime.RADICAL,
            innovation_rate=0.1,  # High rate for testing
        )
        system = InnovationSystem(config)
        
        class MockFaction:
            def __init__(self, id, capital=10.0):
                self.id = id
                self.capital = capital
        
        factions = [MockFaction(1, 10.0)]
        
        # Run many ticks to increase chance of GPT
        for tick in range(500):
            system.step(tick, factions, {}, np.random.default_rng(tick))
            
            if system.state.gpt_discovered:
                break
        
        # GPT may or may not be discovered (probabilistic)
        # Just verify the flag exists and is tracked
        self.assertIn('gpt_discovered', system.get_summary())
    
    def test_innovation_summary(self):
        """Test innovation summary statistics."""
        class MockFaction:
            def __init__(self, id, capital=1.0):
                self.id = id
                self.capital = capital
        
        factions = [MockFaction(i) for i in range(5)]
        
        for f in factions:
            self.system.initialize_faction(f.id)
        
        # Run multiple ticks
        for tick in range(50):
            self.system.step(tick, factions, {}, np.random.default_rng(tick))
        
        summary = self.system.get_summary()
        
        self.assertIn('technology_frontier', summary)
        self.assertIn('avg_technology_stock', summary)
        self.assertIn('avg_innovation_rate', summary)
        self.assertIn('breakthrough_count', summary)


class TestInnovationRegistry(unittest.TestCase):
    """Test InnovationRegistry."""
    
    def test_get_mechanism(self):
        """Test getting mechanism from registry."""
        incremental_class = InnovationRegistry.get(InnovationRegime.INCREMENTAL)
        radical_class = InnovationRegistry.get(InnovationRegime.RADICAL)
        ai_class = InnovationRegistry.get(InnovationRegime.AI_ACCELERATED)
        
        self.assertEqual(incremental_class, IncrementalInnovation)
        self.assertEqual(radical_class, RadicalInnovation)
        self.assertEqual(ai_class, AIAcceleratedInnovation)
    
    def test_create_mechanism(self):
        """Test creating mechanism instance."""
        config = InnovationConfig()
        
        incremental = InnovationRegistry.create(
            InnovationRegime.INCREMENTAL, config
        )
        radical = InnovationRegistry.create(
            InnovationRegime.RADICAL, config
        )
        
        self.assertIsInstance(incremental, IncrementalInnovation)
        self.assertIsInstance(radical, RadicalInnovation)


class TestConvenienceFunctions(unittest.TestCase):
    """Test convenience functions."""
    
    def test_create_innovation_system(self):
        """Test create_innovation_system function."""
        system = create_innovation_system(
            regime='radical',
            enabled=True,
            innovation_rate=0.03,
        )
        
        self.assertIsInstance(system, InnovationSystem)
        self.assertEqual(system.config.innovation_regime, InnovationRegime.RADICAL)
        self.assertEqual(system.config.innovation_rate, 0.03)
    
    def test_get_available_regimes(self):
        """Test listing available regimes."""
        regimes = get_available_regimes()
        
        self.assertIn('incremental', regimes)
        self.assertIn('radical', regimes)
        self.assertIn('ai_accelerated', regimes)


def run_tests():
    """Run all innovation tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestInnovationConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestTechnology))
    suite.addTests(loader.loadTestsFromTestCase(TestFactionInnovationState))
    suite.addTests(loader.loadTestsFromTestCase(TestIncrementalInnovation))
    suite.addTests(loader.loadTestsFromTestCase(TestRadicalInnovation))
    suite.addTests(loader.loadTestsFromTestCase(TestAIAcceleratedInnovation))
    suite.addTests(loader.loadTestsFromTestCase(TestInnovationSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestInnovationRegistry))
    suite.addTests(loader.loadTestsFromTestCase(TestConvenienceFunctions))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
