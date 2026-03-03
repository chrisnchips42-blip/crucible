"""
CRUCIBLE Market Mechanisms Extension Tests

Tests for market_mechanisms.py extension.
"""

import unittest
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from crucible.extensions.market_mechanisms import (
    MarketConfig,
    MarketState,
    MarketType,
    AuctionType,
    MarketRegistry,
    MarketSystem,
    PerfectCompetition,
    OligopolyMarket,
    MonopolyMarket,
    AuctionMarket,
    NetworkMarket,
    RegulatedMarket,
    create_market_system,
    get_available_markets,
)


class TestMarketConfig(unittest.TestCase):
    """Test MarketConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = MarketConfig()
        
        self.assertEqual(config.market_type, MarketType.PERFECT_COMPETITION)
        self.assertFalse(config.enabled)
        self.assertEqual(config.price_elasticity, 0.5)
        self.assertEqual(config.tax_rate, 0.0)
        self.assertEqual(config.min_price, 0.0)
        self.assertEqual(config.max_price, 10.0)
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = MarketConfig(
            market_type=MarketType.OLIGOPOLY,
            enabled=True,
            tax_rate=0.15,
            price_elasticity=0.8,
        )
        
        self.assertEqual(config.market_type, MarketType.OLIGOPOLY)
        self.assertTrue(config.enabled)
        self.assertEqual(config.tax_rate, 0.15)
        self.assertEqual(config.price_elasticity, 0.8)
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = MarketConfig(
            market_type=MarketType.MONOPOLY,
            enabled=True,
            tax_rate=0.1,
        )
        
        config_dict = config.to_dict()
        
        self.assertEqual(config_dict['market_type'], 'monopoly')
        self.assertTrue(config_dict['enabled'])
        self.assertEqual(config_dict['tax_rate'], 0.1)


class TestMarketState(unittest.TestCase):
    """Test MarketState dataclass."""
    
    def test_initial_state(self):
        """Test initial market state."""
        state = MarketState()
        
        self.assertEqual(len(state.prices), 0)
        self.assertEqual(len(state.price_history), 0)
        self.assertEqual(state.hhi, 0.0)
        self.assertFalse(state.market_clearing)
    
    def test_record_history(self):
        """Test history recording."""
        state = MarketState()
        state.prices = {1: 1.0, 2: 2.0}
        state.quantities = {1: 10.0, 2: 20.0}
        
        state.record_history()
        
        self.assertEqual(len(state.price_history), 1)
        self.assertEqual(len(state.volume_history), 1)
        self.assertEqual(state.volume_history[0], 30.0)


class TestPerfectCompetition(unittest.TestCase):
    """Test PerfectCompetition market mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.PERFECT_COMPETITION,
            enabled=True,
            custom_params={'marginal_cost': 1.0}
        )
        self.market = PerfectCompetition(self.config)
    
    def test_price_equals_marginal_cost(self):
        """Test price equals marginal cost in equilibrium."""
        price = self.market.calculate_price(
            demand=100,
            supply=100,
            current_price=1.0
        )
        
        self.assertAlmostEqual(price, 1.0, places=1)
    
    def test_price_adjustment(self):
        """Test price adjusts with excess demand."""
        # High excess demand should raise price
        price_high_demand = self.market.calculate_price(
            demand=200,
            supply=100,
            current_price=1.0
        )
        
        # Low excess demand should lower price
        price_low_demand = self.market.calculate_price(
            demand=50,
            supply=100,
            current_price=1.0
        )
        
        self.assertGreater(price_high_demand, price_low_demand)
    
    def test_quantity_traded(self):
        """Test quantity is minimum of demand and supply."""
        quantity = self.market.calculate_quantity(
            demand=80,
            supply=100,
            price=1.0
        )
        
        self.assertEqual(quantity, 80)


class TestOligopolyMarket(unittest.TestCase):
    """Test OligopolyMarket mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.OLIGOPOLY,
            enabled=True,
            custom_params={
                'competition_type': 'cournot',
                'n_firms': 3,
                'marginal_cost': 1.0,
            }
        )
        self.market = OligopolyMarket(self.config)
    
    def test_cournot_price(self):
        """Test Cournot equilibrium price."""
        price = self.market.calculate_price(
            demand=100,
            supply=100,
            current_price=2.0,
            n_firms=3
        )
        
        # Cournot: P = (a + n*mc) / (n + 1) = (10 + 3*1) / 4 = 3.25
        self.assertGreater(price, 1.0)  # Above marginal cost
        self.assertLess(price, 10.0)  # Below monopoly price
    
    def test_hhi_calculation(self):
        """Test HHI calculation."""
        # Equal market shares
        hhi_equal = self.market.calculate_hhi([0.25, 0.25, 0.25, 0.25])
        self.assertAlmostEqual(hhi_equal, 0.25, places=2)
        
        # Concentrated market
        hhi_concentrated = self.market.calculate_hhi([0.7, 0.1, 0.1, 0.1])
        self.assertGreater(hhi_concentrated, hhi_equal)


class TestMonopolyMarket(unittest.TestCase):
    """Test MonopolyMarket mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.MONOPOLY,
            enabled=True,
            custom_params={
                'marginal_cost': 1.0,
                'elasticity': -2.0,
            }
        )
        self.market = MonopolyMarket(self.config)
    
    def test_monopoly_pricing(self):
        """Test monopoly markup pricing."""
        price = self.market.calculate_price(
            demand=100,
            supply=100,
            current_price=1.5
        )
        
        # Monopoly: P = MC * (1 + 1/|elasticity|) = 1 * 1.5 = 1.5
        self.assertGreater(price, 1.0)  # Above marginal cost
    
    def test_quantity_restriction(self):
        """Test monopolist restricts output."""
        quantity = self.market.calculate_quantity(
            demand=100,
            supply=100,
            price=1.5
        )
        
        self.assertLess(quantity, 100)  # Restricted output


class TestAuctionMarket(unittest.TestCase):
    """Test AuctionMarket mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.AUCTION,
            enabled=True,
            auction_type=AuctionType.SECOND_PRICE_SEALED,
            custom_params={'reserve_price': 0.5}
        )
        self.market = AuctionMarket(self.config)
    
    def test_second_price_auction(self):
        """Test Vickrey auction pricing."""
        bids = [1.0, 2.0, 3.0, 4.0]
        price = self.market.calculate_price(
            demand=100,
            supply=100,
            current_price=1.0,
            bids=bids
        )
        
        # Second-highest bid
        self.assertEqual(price, 3.0)
    
    def test_first_price_auction(self):
        """Test first-price auction pricing."""
        self.config.auction_type = AuctionType.FIRST_PRICE_SEALED
        market = AuctionMarket(self.config)
        
        bids = [1.0, 2.0, 3.0, 4.0]
        price = market.calculate_price(
            demand=100,
            supply=100,
            current_price=1.0,
            bids=bids
        )
        
        # Highest bid
        self.assertEqual(price, 4.0)


class TestNetworkMarket(unittest.TestCase):
    """Test NetworkMarket mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.NETWORK,
            enabled=True,
            network_effect_strength=0.2,
            custom_params={'base_value': 1.0}
        )
        self.market = NetworkMarket(self.config)
    
    def test_network_value(self):
        """Test network value calculation."""
        value_10 = self.market.calculate_network_value(10)
        value_100 = self.market.calculate_network_value(100)
        
        # Value should increase super-linearly
        self.assertGreater(value_100, value_10 * 10)
    
    def test_network_price_effect(self):
        """Test network effects on price."""
        price_10_users = self.market.calculate_price(
            demand=100,
            supply=100,
            current_price=1.0,
            n_users=10
        )
        
        price_100_users = self.market.calculate_price(
            demand=100,
            supply=100,
            current_price=1.0,
            n_users=100
        )
        
        self.assertGreater(price_100_users, price_10_users)


class TestRegulatedMarket(unittest.TestCase):
    """Test RegulatedMarket mechanism."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.REGULATED,
            enabled=True,
            tax_rate=0.1,
            custom_params={
                'price_ceiling': 5.0,
                'price_floor': 0.5,
            }
        )
        self.market = RegulatedMarket(self.config)
    
    def test_price_ceiling(self):
        """Test price ceiling enforcement."""
        price = self.market.calculate_price(
            demand=200,  # High demand would push price up
            supply=100,
            current_price=4.0
        )
        
        self.assertLessEqual(price, 5.0)
    
    def test_price_floor(self):
        """Test price floor enforcement."""
        price = self.market.calculate_price(
            demand=50,  # Low demand would push price down
            supply=100,
            current_price=1.0
        )
        
        self.assertGreaterEqual(price, 0.5)
    
    def test_tax_revenue(self):
        """Test tax revenue calculation."""
        revenue = self.market.calculate_tax_revenue(
            price=10.0,
            quantity=100.0,
            tax_rate=0.1
        )
        
        self.assertEqual(revenue, 100.0)


class TestMarketRegistry(unittest.TestCase):
    """Test MarketRegistry."""
    
    def test_list_available(self):
        """Test listing available market types."""
        markets = get_available_markets()
        
        self.assertIn('perfect_competition', markets)
        self.assertIn('oligopoly', markets)
        self.assertIn('monopoly', markets)
        self.assertIn('auction', markets)
        self.assertIn('network', markets)
        self.assertIn('regulated', markets)
    
    def test_create_market(self):
        """Test creating market from registry."""
        config = MarketConfig(market_type=MarketType.OLIGOPOLY)
        market = MarketRegistry.create(MarketType.OLIGOPOLY, config)
        
        self.assertIsInstance(market, OligopolyMarket)


class TestMarketSystem(unittest.TestCase):
    """Test MarketSystem orchestrator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = MarketConfig(
            market_type=MarketType.PERFECT_COMPETITION,
            enabled=True,
        )
        self.market_system = MarketSystem(self.config)
    
    def test_market_step(self):
        """Test market step execution."""
        # Create mock factions and positions
        class MockFaction:
            def __init__(self, id, capital):
                self.id = id
                self.capital = capital
                self.is_extinct = False
        
        class MockPosition:
            def __init__(self, id, capacity=1.0):
                self.id = id
                self.capacity = capacity
                self.occupants = []
        
        factions = [MockFaction(i, 1.0 + i*0.1) for i in range(5)]
        positions = {i: MockPosition(i) for i in range(3)}
        
        # Run market step
        summary = self.market_system.step(
            tick=0,
            factions=factions,
            positions=positions,
            rng=np.random.default_rng(42)
        )
        
        self.assertEqual(summary['tick'], 0)
        self.assertEqual(summary['market_type'], 'perfect_competition')
        self.assertEqual(summary['n_positions'], 3)
        self.assertGreater(summary['avg_price'], 0)
    
    def test_hhi_calculation(self):
        """Test HHI calculation in market system."""
        class MockFaction:
            def __init__(self, id, capital):
                self.id = id
                self.capital = capital
                self.is_extinct = False
        
        # Equal capital - low HHI
        factions_equal = [MockFaction(i, 1.0) for i in range(4)]
        hhi_equal = self.market_system._calculate_hhi(factions_equal)
        
        # Unequal capital - high HHI
        factions_unequal = [
            MockFaction(0, 7.0),
            MockFaction(1, 1.0),
            MockFaction(2, 1.0),
            MockFaction(3, 1.0),
        ]
        hhi_unequal = self.market_system._calculate_hhi(factions_unequal)
        
        self.assertGreater(hhi_unequal, hhi_equal)


class TestConvenienceFunctions(unittest.TestCase):
    """Test convenience functions."""
    
    def test_create_market_system(self):
        """Test create_market_system function."""
        market = create_market_system(
            market_type='oligopoly',
            enabled=True,
            tax_rate=0.15
        )
        
        self.assertIsInstance(market, MarketSystem)
        self.assertEqual(market.config.market_type, MarketType.OLIGOPOLY)
        self.assertEqual(market.config.tax_rate, 0.15)


def run_tests():
    """Run all market mechanism tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestMarketConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestMarketState))
    suite.addTests(loader.loadTestsFromTestCase(TestPerfectCompetition))
    suite.addTests(loader.loadTestsFromTestCase(TestOligopolyMarket))
    suite.addTests(loader.loadTestsFromTestCase(TestMonopolyMarket))
    suite.addTests(loader.loadTestsFromTestCase(TestAuctionMarket))
    suite.addTests(loader.loadTestsFromTestCase(TestNetworkMarket))
    suite.addTests(loader.loadTestsFromTestCase(TestRegulatedMarket))
    suite.addTests(loader.loadTestsFromTestCase(TestMarketRegistry))
    suite.addTests(loader.loadTestsFromTestCase(TestMarketSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestConvenienceFunctions))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
