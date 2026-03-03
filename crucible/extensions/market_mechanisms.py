"""
CRUCIBLE Market Mechanisms Extension

Provides flexible, plugin-based market dynamics for CRUCIBLE simulations.
Supports multiple market types with dynamic switching and composition.

Market Types:
- PerfectCompetition: Price = marginal cost, many buyers/sellers
- Oligopoly: Few dominant players, strategic pricing (Cournot/Bertrand)
- Monopoly: Single seller controls price
- AuctionMarket: Positions allocated via auction mechanisms
- NetworkMarket: Network effects on value (Metcalfe's law)
- RegulatedMarket: External price controls, taxes, subsidies

Usage:
    from crucible.extensions.market_mechanisms import (
        MarketConfig,
        MarketSystem,
        PerfectCompetition,
        OligopolyMarket,
    )
    
    config = MarketConfig(
        market_type='oligopoly',
        price_elasticity=0.5,
        tax_rate=0.1,
    )
    
    market_system = MarketSystem(config)
    
    # In simulation loop
    for tick in range(n_ticks):
        market_system.step(tick, factions, positions)
        # Market prices now affect faction behavior
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, Type
from enum import Enum
import numpy as np
from pathlib import Path


class MarketType(Enum):
    """Canonical market structures."""
    PERFECT_COMPETITION = "perfect_competition"
    OLIGOPOLY = "oligopoly"
    MONOPOLY = "monopoly"
    AUCTION = "auction"
    NETWORK = "network"
    REGULATED = "regulated"
    CUSTOM = "custom"


class AuctionType(Enum):
    """Auction mechanisms for position allocation."""
    FIRST_PRICE_SEALED = "first_price_sealed"
    SECOND_PRICE_SEALED = "second_price_sealed"  # Vickrey
    ENGLISH = "english"  # Open ascending
    DUTCH = "dutch"  # Open descending
    DOUBLE = "double"  # Two-sided


@dataclass
class MarketConfig:
    """
    Configuration for market mechanisms.
    
    Attributes:
        market_type: Type of market structure
        enabled: Whether market mechanisms are active
        price_elasticity: Sensitivity of demand to price changes
        supply_elasticity: Sensitivity of supply to price changes
        tax_rate: Fraction of transactions taxed
        subsidy_rate: Fraction of transactions subsidized
        transaction_costs: Fixed cost per transaction
        price_adjustment_speed: How quickly prices adjust to disequilibrium
        min_price: Minimum allowable price
        max_price: Maximum allowable price
        auction_type: Auction mechanism (for auction markets)
        network_effect_strength: Strength of network externalities
        concentration_threshold: HHI threshold for oligopoly classification
        custom_params: Additional parameters for custom markets
    """
    market_type: MarketType = MarketType.PERFECT_COMPETITION
    enabled: bool = False
    price_elasticity: float = 0.5
    supply_elasticity: float = 0.3
    tax_rate: float = 0.0
    subsidy_rate: float = 0.0
    transaction_costs: float = 0.01
    price_adjustment_speed: float = 0.1
    min_price: float = 0.0
    max_price: float = 10.0
    auction_type: AuctionType = AuctionType.SECOND_PRICE_SEALED
    network_effect_strength: float = 0.2
    concentration_threshold: float = 0.25  # HHI threshold
    custom_params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'market_type': self.market_type.value,
            'enabled': self.enabled,
            'price_elasticity': self.price_elasticity,
            'supply_elasticity': self.supply_elasticity,
            'tax_rate': self.tax_rate,
            'subsidy_rate': self.subsidy_rate,
            'transaction_costs': self.transaction_costs,
            'price_adjustment_speed': self.price_adjustment_speed,
            'min_price': self.min_price,
            'max_price': self.max_price,
            'auction_type': self.auction_type.value,
            'network_effect_strength': self.network_effect_strength,
            'concentration_threshold': self.concentration_threshold,
            **self.custom_params
        }


@dataclass
class MarketState:
    """
    Current state of the market.
    
    Attributes:
        prices: Current prices for positions/resources
        quantities: Quantities traded
        demand: Current demand levels
        supply: Current supply levels
        excess_demand: Demand - Supply
        price_history: Historical prices
        volume_history: Historical trading volumes
        hhi: Herfindahl-Hirschman Index (market concentration)
        market_clearing: Whether market cleared this tick
        welfare: Total surplus (consumer + producer)
    """
    prices: Dict[int, float] = field(default_factory=dict)
    quantities: Dict[int, float] = field(default_factory=dict)
    demand: Dict[int, float] = field(default_factory=dict)
    supply: Dict[int, float] = field(default_factory=dict)
    excess_demand: Dict[int, float] = field(default_factory=dict)
    price_history: List[Dict[int, float]] = field(default_factory=list)
    volume_history: List[float] = field(default_factory=list)
    hhi: float = 0.0
    market_clearing: bool = False
    welfare: float = 0.0
    tax_revenue: float = 0.0
    subsidy_cost: float = 0.0
    
    def record_history(self) -> None:
        """Record current state to history."""
        self.price_history.append(self.prices.copy())
        total_volume = sum(self.quantities.values())
        self.volume_history.append(total_volume)


class MarketMechanism(ABC):
    """
    Abstract base class for market mechanisms.
    
    Subclasses implement specific market structures.
    """
    
    def __init__(self, config: MarketConfig):
        self.config = config
        self.name = self.__class__.__name__
    
    @abstractmethod
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        **kwargs
    ) -> float:
        """
        Calculate equilibrium or transaction price.
        
        Args:
            demand: Current demand
            supply: Current supply
            current_price: Previous price
            **kwargs: Market-specific parameters
            
        Returns:
            New price
        """
        pass
    
    @abstractmethod
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """
        Calculate quantity traded.
        
        Args:
            demand: Current demand
            supply: Current supply
            price: Current price
            **kwargs: Market-specific parameters
            
        Returns:
            Quantity traded
        """
        pass
    
    @abstractmethod
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        **kwargs
    ) -> Dict[int, int]:
        """
        Allocate positions to factions based on market mechanism.
        
        Args:
            factions: List of factions
            positions: Dictionary of positions
            bids: Faction bids for positions
            **kwargs: Market-specific parameters
            
        Returns:
            Mapping of position_id to faction_id
        """
        pass
    
    def calculate_tax(self, price: float, quantity: float) -> float:
        """Calculate tax on transaction."""
        return price * quantity * self.config.tax_rate
    
    def calculate_subsidy(self, price: float, quantity: float) -> float:
        """Calculate subsidy on transaction."""
        return price * quantity * self.config.subsidy_rate
    
    def apply_transaction_costs(self, price: float) -> float:
        """Apply transaction costs to price."""
        return price * (1 + self.config.transaction_costs)


class PerfectCompetition(MarketMechanism):
    """
    Perfect competition market.
    
    Characteristics:
    - Many buyers and sellers
    - Price = marginal cost
    - No market power
    - Free entry/exit
    - Perfect information
    """
    
    def __init__(self, config: MarketConfig):
        super().__init__(config)
        self.marginal_cost = config.custom_params.get('marginal_cost', 1.0)
    
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        marginal_cost: Optional[float] = None,
        **kwargs
    ) -> float:
        """Price equals marginal cost in perfect competition."""
        mc = marginal_cost if marginal_cost is not None else self.marginal_cost
        
        # Small adjustments based on excess demand
        excess_demand = demand - supply
        adjustment = self.config.price_adjustment_speed * excess_demand
        
        new_price = mc + adjustment
        return np.clip(new_price, self.config.min_price, self.config.max_price)
    
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """Quantity is minimum of demand and supply."""
        return min(demand, supply)
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        **kwargs
    ) -> Dict[int, int]:
        """Allocate to highest bidders (efficient allocation)."""
        allocation = {}
        
        # Sort bids by value
        sorted_bids = sorted(bids.items(), key=lambda x: x[1], reverse=True)
        
        for pos_id, bid_value in sorted_bids:
            if pos_id in positions and positions[pos_id].occupants == []:
                # Find faction with this bid
                for faction in factions:
                    if faction.id in [b[0] for b in bids.values()]:
                        allocation[pos_id] = faction.id
                        break
        
        return allocation


class OligopolyMarket(MarketMechanism):
    """
    Oligopoly market with strategic pricing.
    
    Supports:
    - Cournot competition (quantity competition)
    - Bertrand competition (price competition)
    - Stackelberg leadership
    """
    
    def __init__(self, config: MarketConfig):
        super().__init__(config)
        self.competition_type = config.custom_params.get('competition_type', 'cournot')
        self.n_firms = config.custom_params.get('n_firms', 3)
        self.inverse_demand_slope = config.custom_params.get('demand_slope', 0.1)
        self.marginal_cost = config.custom_params.get('marginal_cost', 1.0)
    
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        n_firms: Optional[int] = None,
        **kwargs
    ) -> float:
        """Calculate oligopoly price based on competition type."""
        n = n_firms if n_firms else self.n_firms
        mc = self.marginal_cost
        a = 10.0  # Intercept of inverse demand
        b = self.inverse_demand_slope
        
        if self.competition_type == 'cournot':
            # Cournot equilibrium: P = (a + n*mc) / (n + 1)
            price = (a + n * mc) / (n + 1)
        elif self.competition_type == 'bertrand':
            # Bertrand equilibrium: P = mc (with homogeneous goods)
            price = mc * (1 + 1/n)  # Slight markup for differentiation
        elif self.competition_type == 'stackelberg':
            # Stackelberg with leader
            price = (a + mc) / 2  # Leader sets quantity first
        else:
            price = current_price
        
        # Adjust for excess demand
        excess_demand = demand - supply
        adjustment = self.config.price_adjustment_speed * excess_demand / n
        
        return np.clip(price + adjustment, self.config.min_price, self.config.max_price)
    
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """Calculate Cournot quantity."""
        return min(demand, supply) / self.n_firms
    
    def calculate_hhi(self, market_shares: List[float]) -> float:
        """
        Calculate Herfindahl-Hirschman Index.
        
        HHI = sum of squared market shares
        Range: 0 (perfect competition) to 1 (monopoly)
        """
        return sum(s**2 for s in market_shares)
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        **kwargs
    ) -> Dict[int, int]:
        """Allocate based on strategic bidding."""
        allocation = {}
        
        # Top firms (by capital) get priority
        sorted_factions = sorted(factions, key=lambda f: f.capital, reverse=True)
        
        for faction in sorted_factions[:self.n_firms]:
            for pos_id, pos in positions.items():
                if pos.occupants == []:
                    allocation[pos_id] = faction.id
                    break
        
        return allocation


class MonopolyMarket(MarketMechanism):
    """
    Monopoly market structure.
    
    Single seller maximizes profit where MR = MC.
    """
    
    def __init__(self, config: MarketConfig):
        super().__init__(config)
        self.marginal_cost = config.custom_params.get('marginal_cost', 1.0)
        self.demand_elasticity = config.custom_params.get('elasticity', -2.0)
    
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        **kwargs
    ) -> float:
        """
        Monopoly pricing: P = MC * (1 + 1/|elasticity|)
        
        Lerner markup rule.
        """
        mc = self.marginal_cost
        elasticity = abs(self.demand_elasticity)
        
        # Optimal monopoly price
        price = mc * (1 + 1/elasticity)
        
        return np.clip(price, self.config.min_price, self.config.max_price)
    
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """Monopolist chooses quantity to maximize profit."""
        return min(demand, supply) * 0.7  # Restrict output to raise price
    
    def calculate_deadweight_loss(
        self,
        competitive_quantity: float,
        monopoly_quantity: float,
        price: float,
        mc: float
    ) -> float:
        """Calculate deadweight loss from monopoly."""
        return 0.5 * (competitive_quantity - monopoly_quantity) * (price - mc)
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        **kwargs
    ) -> Dict[int, int]:
        """Monopolist controls all positions."""
        allocation = {}
        
        # Find dominant faction (highest capital)
        if factions:
            monopolist = max(factions, key=lambda f: f.capital)
            for pos_id, pos in positions.items():
                if pos.occupants == []:
                    allocation[pos_id] = monopolist.id
        
        return allocation


class AuctionMarket(MarketMechanism):
    """
    Auction-based allocation mechanism.
    
    Supports multiple auction types:
    - First-price sealed-bid
    - Second-price sealed-bid (Vickrey)
    - English (ascending)
    - Dutch (descending)
    - Double (two-sided)
    """
    
    def __init__(self, config: MarketConfig):
        super().__init__(config)
        self.auction_type = config.auction_type
        self.reserve_price = config.custom_params.get('reserve_price', 0.5)
    
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        bids: Optional[List[float]] = None,
        **kwargs
    ) -> float:
        """Calculate clearing price from auction."""
        if not bids:
            return current_price
        
        if self.auction_type == AuctionType.FIRST_PRICE_SEALED:
            return max(bids)
        elif self.auction_type == AuctionType.SECOND_PRICE_SEALED:
            sorted_bids = sorted(bids, reverse=True)
            return sorted_bids[1] if len(sorted_bids) > 1 else sorted_bids[0]
        elif self.auction_type == AuctionType.ENGLISH:
            return max(bids)
        elif self.auction_type == AuctionType.DUTCH:
            return self.reserve_price
        elif self.auction_type == AuctionType.DOUBLE:
            return np.median(bids)
        
        return current_price
    
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """Quantity determined by auction rules."""
        return min(demand, supply)
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        **kwargs
    ) -> Dict[int, int]:
        """Allocate positions to winning bidders."""
        allocation = {}
        
        # Sort positions by bid value
        sorted_bids = sorted(bids.items(), key=lambda x: x[1], reverse=True)
        
        for (faction_id, pos_id), bid_value in sorted_bids:
            if pos_id in positions and positions[pos_id].occupants == []:
                if bid_value >= self.reserve_price:
                    allocation[pos_id] = faction_id
        
        return allocation
    
    def run_english_auction(
        self,
        bidders: List[Any],
        increment: float = 0.1,
        max_rounds: int = 100
    ) -> Tuple[int, float]:
        """
        Simulate English auction.
        
        Returns:
            (winner_id, final_price)
        """
        if not bidders:
            return (-1, self.reserve_price)
        
        current_price = self.reserve_price
        active_bidders = bidders.copy()
        
        for round_num in range(max_rounds):
            if len(active_bidders) <= 1:
                break
            
            # Each bidder decides whether to continue
            new_active = []
            for bidder in active_bidders:
                # Simple bidding strategy: continue if value > price
                value = bidder.capital  # Proxy for value
                if value > current_price + increment:
                    new_active.append(bidder)
            
            if len(new_active) == len(active_bidders):
                current_price += increment
                active_bidders = new_active
            else:
                active_bidders = new_active
        
        winner = active_bidders[0] if active_bidders else None
        return (winner.id if winner else -1, current_price)


class NetworkMarket(MarketMechanism):
    """
    Market with network externalities.
    
    Value increases with number of users (Metcalfe's law).
    """
    
    def __init__(self, config: MarketConfig):
        super().__init__(config)
        self.network_strength = config.network_effect_strength
        self.base_value = config.custom_params.get('base_value', 1.0)
    
    def calculate_network_value(
        self,
        n_users: int,
        base_value: Optional[float] = None
    ) -> float:
        """
        Calculate network value using Metcalfe's law.
        
        Value ~ n^2 (approximately)
        """
        base = base_value if base_value else self.base_value
        return base * (n_users ** (1 + self.network_strength))
    
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        n_users: int = 1,
        **kwargs
    ) -> float:
        """Price reflects network value."""
        network_value = self.calculate_network_value(n_users)
        
        # Base price adjusted for network effects
        base_price = current_price * (1 + self.network_strength * np.log(n_users + 1))
        
        return np.clip(base_price, self.config.min_price, self.config.max_price)
    
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """Network effects increase demand."""
        network_demand_boost = 1 + self.network_strength
        return min(demand * network_demand_boost, supply)
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        **kwargs
    ) -> Dict[int, int]:
        """Allocate considering network effects."""
        allocation = {}
        
        # Factions with more connections get priority
        sorted_factions = sorted(
            factions,
            key=lambda f: getattr(f, 'network_size', f.capital),
            reverse=True
        )
        
        for faction in sorted_factions:
            for pos_id, pos in positions.items():
                if pos.occupants == []:
                    allocation[pos_id] = faction.id
                    break
        
        return allocation


class RegulatedMarket(MarketMechanism):
    """
    Market with external regulation.
    
    Features:
    - Price ceilings/floors
    - Taxes and subsidies
    - Quotas
    - Licensing requirements
    """
    
    def __init__(self, config: MarketConfig):
        super().__init__(config)
        self.price_ceiling = config.custom_params.get('price_ceiling', None)
        self.price_floor = config.custom_params.get('price_floor', None)
        self.quota = config.custom_params.get('quota', None)
        self.license_required = config.custom_params.get('license_required', False)
    
    def calculate_price(
        self,
        demand: float,
        supply: float,
        current_price: float,
        **kwargs
    ) -> float:
        """Calculate price with regulatory constraints."""
        # Base price from supply/demand
        excess_demand = demand - supply
        adjustment = self.config.price_adjustment_speed * excess_demand
        base_price = current_price + adjustment
        
        # Apply price controls
        price = base_price
        
        if self.price_ceiling is not None:
            price = min(price, self.price_ceiling)
        
        if self.price_floor is not None:
            price = max(price, self.price_floor)
        
        return np.clip(price, self.config.min_price, self.config.max_price)
    
    def calculate_quantity(
        self,
        demand: float,
        supply: float,
        price: float,
        **kwargs
    ) -> float:
        """Calculate quantity with quota constraints."""
        quantity = min(demand, supply)
        
        if self.quota is not None:
            quantity = min(quantity, self.quota)
        
        return quantity
    
    def calculate_tax_revenue(
        self,
        price: float,
        quantity: float,
        tax_rate: Optional[float] = None
    ) -> float:
        """Calculate tax revenue."""
        rate = tax_rate if tax_rate else self.config.tax_rate
        return price * quantity * rate
    
    def check_license(
        self,
        faction: Any,
        license_requirements: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Check if faction meets licensing requirements."""
        if not self.license_required:
            return True
        
        # Default: capital threshold
        min_capital = 1.0
        if license_requirements:
            min_capital = license_requirements.get('min_capital', min_capital)
        
        return faction.capital >= min_capital
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Dict[int, float],
        license_requirements: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[int, int]:
        """Allocate with regulatory constraints."""
        allocation = {}
        
        for faction in factions:
            # Check licensing
            if self.license_required and not self.check_license(faction, license_requirements):
                continue
            
            for pos_id, pos in positions.items():
                if pos.occupants == []:
                    allocation[pos_id] = faction.id
                    break
        
        return allocation


class MarketRegistry:
    """
    Registry for market mechanism plugins.
    
    Allows dynamic registration and retrieval of market types.
    """
    
    _registry: Dict[MarketType, Type[MarketMechanism]] = {
        MarketType.PERFECT_COMPETITION: PerfectCompetition,
        MarketType.OLIGOPOLY: OligopolyMarket,
        MarketType.MONOPOLY: MonopolyMarket,
        MarketType.AUCTION: AuctionMarket,
        MarketType.NETWORK: NetworkMarket,
        MarketType.REGULATED: RegulatedMarket,
    }
    
    @classmethod
    def register(cls, market_type: MarketType, mechanism_class: Type[MarketMechanism]) -> None:
        """Register a new market mechanism."""
        cls._registry[market_type] = mechanism_class
    
    @classmethod
    def get(cls, market_type: MarketType) -> Type[MarketMechanism]:
        """Get market mechanism class."""
        if market_type not in cls._registry:
            raise ValueError(f"Unknown market type: {market_type}")
        return cls._registry[market_type]
    
    @classmethod
    def create(cls, market_type: MarketType, config: MarketConfig) -> MarketMechanism:
        """Create market mechanism instance."""
        mechanism_class = cls.get(market_type)
        return mechanism_class(config)
    
    @classmethod
    def list_available(cls) -> List[str]:
        """List available market types."""
        return [m.value for m in cls._registry.keys()]


class MarketSystem:
    """
    Main market system orchestrator.
    
    Manages market state, applies mechanisms, and integrates with simulation.
    """
    
    def __init__(self, config: MarketConfig):
        self.config = config
        self.state = MarketState()
        self.mechanism = MarketRegistry.create(config.market_type, config)
        self.tick = 0
    
    def step(
        self,
        tick: int,
        factions: List[Any],
        positions: Dict[int, Any],
        rng: Optional[np.random.Generator] = None
    ) -> Dict[str, Any]:
        """
        Execute one market tick.
        
        Args:
            tick: Current simulation tick
            factions: List of factions
            positions: Dictionary of positions
            rng: Random number generator
            
        Returns:
            Market state summary
        """
        self.tick = tick
        
        # Calculate demand and supply
        demand, supply = self._calculate_market_forces(factions, positions)
        
        # Update state
        for pos_id in positions:
            if pos_id not in self.state.prices:
                self.state.prices[pos_id] = 1.0  # Initial price
            if pos_id not in self.state.demand:
                self.state.demand[pos_id] = demand.get(pos_id, 1.0)
            if pos_id not in self.state.supply:
                self.state.supply[pos_id] = supply.get(pos_id, 1.0)
            
            # Calculate new price
            current_price = self.state.prices[pos_id]
            new_price = self.mechanism.calculate_price(
                demand=demand.get(pos_id, 1.0),
                supply=supply.get(pos_id, 1.0),
                current_price=current_price
            )
            self.state.prices[pos_id] = new_price
            
            # Calculate quantity
            quantity = self.mechanism.calculate_quantity(
                demand=demand.get(pos_id, 1.0),
                supply=supply.get(pos_id, 1.0),
                price=new_price
            )
            self.state.quantities[pos_id] = quantity
            self.state.excess_demand[pos_id] = demand.get(pos_id, 1.0) - supply.get(pos_id, 1.0)
        
        # Calculate market concentration
        self.state.hhi = self._calculate_hhi(factions)
        
        # Record history
        self.state.record_history()
        
        # Calculate welfare
        self.state.welfare = self._calculate_welfare()
        
        return self.get_summary()
    
    def _calculate_market_forces(
        self,
        factions: List[Any],
        positions: Dict[int, Any]
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """Calculate aggregate demand and supply."""
        demand = {}
        supply = {}
        
        for pos_id, pos in positions.items():
            # Demand based on faction interest
            pos_demand = sum(f.capital for f in factions if not getattr(f, 'is_extinct', False))
            pos_demand /= len(factions) if factions else 1
            
            # Supply based on position capacity
            pos_supply = getattr(pos, 'capacity', 1.0) * (1 + len(pos.occupants))
            
            demand[pos_id] = pos_demand
            supply[pos_id] = pos_supply
        
        return demand, supply
    
    def _calculate_hhi(self, factions: List[Any]) -> float:
        """Calculate Herfindahl-Hirschman Index."""
        if not factions:
            return 0.0
        
        active = [f for f in factions if not getattr(f, 'is_extinct', False)]
        if not active:
            return 0.0
        
        total_capital = sum(f.capital for f in active)
        if total_capital == 0:
            return 0.0
        
        market_shares = [(f.capital / total_capital) ** 2 for f in active]
        return sum(market_shares)
    
    def _calculate_welfare(self) -> float:
        """Calculate total surplus (simplified)."""
        total_value = sum(self.state.quantities.values())
        total_cost = sum(p * q for p, q in zip(
            self.state.prices.values(),
            self.state.quantities.values()
        ))
        return total_value - total_cost
    
    def allocate_positions(
        self,
        factions: List[Any],
        positions: Dict[int, Any],
        bids: Optional[Dict[int, float]] = None
    ) -> Dict[int, int]:
        """Allocate positions using market mechanism."""
        if bids is None:
            # Create default bids based on capital
            bids = {}
            for faction in factions:
                if not getattr(faction, 'is_extinct', False):
                    for pos_id in positions:
                        bids[(faction.id, pos_id)] = faction.capital
        
        return self.mechanism.allocate_positions(factions, positions, bids)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get market state summary."""
        return {
            'tick': self.tick,
            'market_type': self.config.market_type.value,
            'n_positions': len(self.state.prices),
            'avg_price': np.mean(list(self.state.prices.values())) if self.state.prices else 0,
            'total_volume': sum(self.state.quantities.values()),
            'hhi': self.state.hhi,
            'welfare': self.state.welfare,
            'tax_revenue': self.state.tax_revenue,
            'subsidy_cost': self.state.subsidy_cost,
            'market_clearing': self.state.market_clearing,
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_market_system(
    market_type: str = "perfect_competition",
    enabled: bool = True,
    **kwargs
) -> MarketSystem:
    """
    Create a market system with specified configuration.
    
    Args:
        market_type: Type of market ('perfect_competition', 'oligopoly', etc.)
        enabled: Whether market mechanisms are active
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured MarketSystem
    """
    config = MarketConfig(
        market_type=MarketType(market_type),
        enabled=enabled,
        **kwargs
    )
    return MarketSystem(config)


def get_available_markets() -> List[str]:
    """List available market types."""
    return MarketRegistry.list_available()
