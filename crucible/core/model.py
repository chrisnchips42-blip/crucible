"""
CRUCIBLE Model Orchestrator - Improved
With explicit state management, event bus integration, and dependency injection.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Any
from pathlib import Path
import hashlib
import json
from datetime import datetime
import threading

from ..config.config import Config
from ..config.config_new import ImmutableConfig
from .entities import Position, Faction
from .mechanics import Contest, Contagion, ModelProtocol
from ..theories import TheoryManager, create_theory_manager, get_theory
from .events import EventBus, get_event_bus, EventType, Event


class Model:
    """
    Central orchestrator for CRUCIBLE simulation.
    
    Improvements:
    - Explicit system_legitimacy attribute (no dynamic attributes)
    - Event bus integration for decoupled state changes
    - Thread-safe operations
    - Dependency injection for components
    - Support for ImmutableConfig
    """

    def __init__(self, 
                 cfg: Any,  # Config or ImmutableConfig
                 seed: Optional[int] = None,
                 theory_manager: Optional[TheoryManager] = None,
                 event_bus: Optional[EventBus] = None):
        # Handle both Config and ImmutableConfig
        if isinstance(cfg, ImmutableConfig):
            from ..config.config import Config as MutableConfig
            self.cfg = MutableConfig.from_immutable(cfg)
        else:
            self.cfg = cfg
        
        self.seed = seed if seed is not None else self.cfg.RANDOM_SEED
        self.rng = np.random.default_rng(self.seed)

        # Core structures
        self.graph: nx.Graph = None
        self.positions: Dict[int, Position] = {}
        self.factions: Dict[int, Faction] = {}

        # Mechanics with explicit dependency injection
        self.contest = Contest(self.cfg, self.rng)
        self.contagion = Contagion(self.cfg, self.rng)

        # Theory system - prefer explicit instance over singleton
        if theory_manager is not None:
            self.theory_manager = theory_manager
        else:
            self.theory_manager = create_theory_manager()
        self.theory = get_theory(self.cfg.THEORY)

        # Simulation state
        self.tick = 0
        self.is_running = False
        self.is_done = False

        # Explicit system legitimacy attribute (no dynamic attributes)
        self._system_legitimacy = self.cfg.SYSTEM_LEGITIMACY
        self._legitimacy_lock = threading.Lock()

        # Event bus integration
        self.event_bus = event_bus or get_event_bus()

        # Logging
        self.event_log: List[dict] = []
        self.snapshot_log: List[dict] = []
        self.hash_chain: List[str] = []
        self._last_hash = "genesis"

        # Metrics
        self.metrics: Dict[str, List[float]] = {
            'mean_fit': [],
            'mean_capital': [],
            'n_extinct': [],
            'n_active': [],
            'gini': [],
            'agenda_std': [],
            'monoculture_fraction': [],
        }

        # Resource-specific metrics
        if self.cfg.RESOURCE_MODEL_ENABLED:
            self.metrics['resource_stock_mean'] = []
            self.metrics['resource_stock_std'] = []
            self.metrics['n_depleted_positions'] = []
            self.metrics['specialization_match_mean'] = []

        # Thread safety
        self._lock = threading.RLock()

        # Build the simulation
        self._initialize()

    @property
    def system_legitimacy(self) -> float:
        """Get system legitimacy (explicit attribute)."""
        with self._legitimacy_lock:
            return self._system_legitimacy
    
    @system_legitimacy.setter
    def system_legitimacy(self, value: float) -> None:
        """Set system legitimacy with event emission."""
        with self._legitimacy_lock:
            old_value = self._system_legitimacy
            self._system_legitimacy = np.clip(value, 0, 1)
            
            # Emit event if changed
            if abs(old_value - self._system_legitimacy) > 1e-10:
                from .events import LegitimacyChangedEvent
                self.event_bus.publish(LegitimacyChangedEvent(
                    event_type=EventType.LEGITIMACY_CHANGED,
                    tick=self.tick,
                    source="model",
                    old_value=old_value,
                    new_value=self._system_legitimacy,
                    cause="contest"
                ))

    def _initialize(self) -> None:
        """Initialize the simulation from configuration."""
        self._build_graph()
        self._initialize_positions()
        self._initialize_factions()
        self._log_event('init', {
            'seed': self.seed,
            'n_positions': len(self.positions),
            'n_factions': len(self.factions),
        })
        
        # Setup event callbacks for entities
        self._setup_event_callbacks()

    def _setup_event_callbacks(self) -> None:
        """Setup event callbacks for all entities."""
        for position in self.positions.values():
            position.set_event_callback(self._on_entity_event)
        for faction in self.factions.values():
            faction.set_event_callback(self._on_entity_event)

    def _on_entity_event(self, event: Event) -> None:
        """Handle events from entities."""
        self.event_bus.publish(event)

    def _build_graph(self) -> None:
        """Build the network graph based on configuration."""
        cfg = self.cfg

        if cfg.GRAPH_TYPE == "barabasi_albert":
            self.graph = nx.barabasi_albert_graph(cfg.N_POSITIONS, cfg.GRAPH_M, seed=self.seed)
        elif cfg.GRAPH_TYPE == "watts_strogatz":
            k = cfg.GRAPH_K if cfg.GRAPH_K % 2 == 0 else cfg.GRAPH_K + 1
            self.graph = nx.watts_strogatz_graph(cfg.N_POSITIONS, k, cfg.GRAPH_P, seed=self.seed)
        elif cfg.GRAPH_TYPE == "erdos_renyi":
            self.graph = nx.erdos_renyi_graph(cfg.N_POSITIONS, cfg.GRAPH_P_ERDOS, seed=self.seed)
        else:
            self.graph = nx.barabasi_albert_graph(cfg.N_POSITIONS, cfg.GRAPH_M, seed=self.seed)

        mapping = {old: new for new, old in enumerate(sorted(self.graph.nodes()))}
        self.graph = nx.relabel_nodes(self.graph, mapping)

    def _initialize_positions(self) -> None:
        """Initialize positions with requirements."""
        cfg = self.cfg
        sectors = self._get_sector_distribution()

        for node_id in self.graph.nodes():
            if cfg.REQ_INITIAL_DIST == "uniform":
                req = self.rng.uniform(0, cfg.P_MAX)
            elif cfg.REQ_INITIAL_DIST == "normal":
                req = self.rng.normal(cfg.AGENDA_DIST_MEAN, cfg.AGENDA_DIST_STD)
                req = np.clip(req, 0, cfg.P_MAX)
            elif cfg.REQ_INITIAL_DIST == "beta":
                req = self.rng.beta(2, 5) * cfg.P_MAX
            elif cfg.REQ_INITIAL_DIST == "clustered":
                center = self.rng.choice([0.3, 0.7])
                req = self.rng.normal(center, 0.1)
                req = np.clip(req, 0, cfg.P_MAX)
            elif cfg.REQ_INITIAL_DIST == "custom" and cfg.REQ_CUSTOM_VALUES:
                req = self.rng.choice(cfg.REQ_CUSTOM_VALUES)
            else:
                req = self.rng.uniform(0, cfg.P_MAX)

            sector = sectors[node_id] if sectors else "general"
            influence_weight = cfg.SECTOR_INFLUENCE_WEIGHTS.get(sector, 1.0)
            sector_volatility = cfg.SECTOR_VOLATILITY.get(sector, 0.1)
            sector_capital_importance = cfg.SECTOR_CAPITAL_IMPORTANCE.get(sector, 0.5)

            if cfg.RESOURCE_MODEL_ENABLED:
                resource_type = self.rng.uniform(0, 1)
                resource_stock = cfg.RESOURCE_INITIAL_STOCK

                self.positions[node_id] = Position(
                    id=node_id,
                    requirement=req,
                    requirement_target=req,
                    capacity=cfg.CAPACITY,
                    resistance=cfg.RESISTANCE,
                    recovery_time=cfg.T_RECOVERY,
                    resource_type=resource_type,
                    resource_stock=resource_stock,
                    sector=sector,
                    influence_weight=influence_weight,
                    sector_volatility=sector_volatility,
                    sector_capital_importance=sector_capital_importance,
                )
            else:
                self.positions[node_id] = Position(
                    id=node_id,
                    requirement=req,
                    requirement_target=req,
                    capacity=cfg.CAPACITY,
                    resistance=cfg.RESISTANCE,
                    recovery_time=cfg.T_RECOVERY,
                    sector=sector,
                    influence_weight=influence_weight,
                    sector_volatility=sector_volatility,
                    sector_capital_importance=sector_capital_importance,
                )

    def _get_sector_distribution(self) -> Dict[int, str]:
        """Get sector assignment for each position."""
        cfg = self.cfg
        if not cfg.POSITION_SECTORS_ENABLED:
            return {}

        sectors = list(cfg.SECTOR_INFLUENCE_WEIGHTS.keys())
        n_positions = cfg.N_POSITIONS

        if cfg.SECTOR_DISTRIBUTION == "uniform":
            sector_list = [sectors[i % len(sectors)] for i in range(n_positions)]
            self.rng.shuffle(sector_list)
        elif cfg.SECTOR_DISTRIBUTION == "realistic":
            weights = {
                'general': 0.3, 'finance': 0.1, 'tech': 0.15, 'media': 0.1,
                'manufacturing': 0.15, 'academia': 0.05, 'government': 0.05,
                'healthcare': 0.05, 'energy': 0.05,
            }
            sector_list = self.rng.choice(
                list(weights.keys()), size=n_positions, p=list(weights.values())
            ).tolist()
        else:
            sector_list = [self.rng.choice(sectors) for _ in range(n_positions)]

        return {i: sector_list[i] for i in range(n_positions)}

    def _initialize_factions(self) -> None:
        """Initialize factions based on configuration."""
        cfg = self.cfg

        if cfg.INIT_MODE == "fair":
            self._init_fair()
        elif cfg.INIT_MODE == "adversarial":
            self._init_adversarial()
        elif cfg.INIT_MODE == "clustered":
            self._init_clustered()
        elif cfg.INIT_MODE == "from_file":
            self._init_from_file()
        else:
            self._init_fair()

        if self.theory:
            for faction in self.factions.values():
                self.theory.initialize_faction(faction, self, self.rng)

        position_ids = list(self.positions.keys())
        for faction in self.factions.values():
            pos_id = self.rng.choice(position_ids)
            faction.position_id = pos_id
            self.positions[pos_id].add_occupant(faction.id, self.tick)

    def _init_fair(self) -> None:
        """Fair initialization: uniform capital and random agendas."""
        cfg = self.cfg
        theory_list = self._get_theory_distribution()
        current_names = list(cfg.CULTURAL_CURRENTS.keys()) if cfg.CULTURAL_CURRENTS_ENABLED else []

        for i in range(cfg.N_FACTIONS):
            agenda = self.rng.normal(cfg.AGENDA_DIST_MEAN, cfg.AGENDA_DIST_STD)
            agenda = np.clip(agenda, 0, 1)
            initial_capital = max(0, 1.0 - cfg.ENTRY_COST)
            theory = theory_list[i] if theory_list else cfg.THEORY

            current_sensitivities = {}
            if cfg.CULTURAL_CURRENTS_ENABLED:
                min_sens, max_sens = cfg.AGENT_CURRENT_SENSITIVITY_RANGE
                for current in current_names:
                    current_sensitivities[current] = self.rng.uniform(min_sens, max_sens)

            sector = self.rng.choice(list(cfg.SECTOR_INFLUENCE_WEIGHTS.keys())) if cfg.POSITION_SECTORS_ENABLED else None

            self.factions[i] = Faction(
                id=i,
                agenda=agenda,
                capital=initial_capital,
                entry_tick=0,
                theory=theory,
                current_sensitivities=current_sensitivities,
                sector=sector,
            )

    def _get_theory_distribution(self) -> List[str]:
        """Get theory assignment for each faction."""
        cfg = self.cfg
        if not cfg.HETEROGENEOUS_THEORIES:
            return []

        theories = list(cfg.AGENT_THEORY_WEIGHTS.keys())
        weights = list(cfg.AGENT_THEORY_WEIGHTS.values())
        n_factions = cfg.N_FACTIONS

        if cfg.THEORY_DISTRIBUTION == "uniform":
            theory_list = [theories[i % len(theories)] for i in range(n_factions)]
            self.rng.shuffle(theory_list)
        elif cfg.THEORY_DISTRIBUTION == "weighted":
            theory_list = self.rng.choice(theories, size=n_factions, p=weights).tolist()
        elif cfg.THEORY_DISTRIBUTION == "clustered":
            n_per_theory = [int(w * n_factions) for w in weights]
            n_per_theory[-1] = n_factions - sum(n_per_theory[:-1])
            theory_list = []
            for theory, count in zip(theories, n_per_theory):
                theory_list.extend([theory] * count)
            self.rng.shuffle(theory_list)
        else:
            theory_list = [self.rng.choice(theories) for _ in range(n_factions)]

        return theory_list

    def _init_adversarial(self) -> None:
        """Adversarial initialization: incumbent bloc with capital advantage."""
        n_incumbents = self.cfg.INCUMBENT_SIZE
        n_challengers = self.cfg.N_FACTIONS - n_incumbents

        total_capital = self.cfg.N_FACTIONS
        incumbent_capital = total_capital * self.cfg.INCUMBENT_SHARE / n_incumbents
        challenger_capital = total_capital * (1 - self.cfg.INCUMBENT_SHARE) / n_challengers

        for i in range(n_incumbents):
            self.factions[i] = Faction(
                id=i,
                agenda=self.cfg.INCUMBENT_AGENDA,
                capital=incumbent_capital,
                entry_tick=0,
            )

        for i in range(n_incumbents, self.cfg.N_FACTIONS):
            agenda = self.rng.normal(self.cfg.AGENDA_DIST_MEAN, self.cfg.AGENDA_DIST_STD)
            agenda = np.clip(agenda, 0, 1)
            adjusted_capital = max(0, challenger_capital - self.cfg.ENTRY_COST)

            self.factions[i] = Faction(
                id=i,
                agenda=agenda,
                capital=adjusted_capital,
                entry_tick=0,
            )

    def _init_clustered(self) -> None:
        """Clustered initialization: factions start near requirement clusters."""
        clusters = [0.25, 0.5, 0.75]

        for i in range(self.cfg.N_FACTIONS):
            center = self.rng.choice(clusters)
            agenda = self.rng.normal(center, 0.05)
            agenda = np.clip(agenda, 0, 1)
            initial_capital = max(0, 1.0 - self.cfg.ENTRY_COST)

            self.factions[i] = Faction(
                id=i,
                agenda=agenda,
                capital=initial_capital,
                entry_tick=0,
            )

    def _init_from_file(self) -> None:
        """Initialize from file (placeholder)."""
        self._init_fair()

    def step(self) -> dict:
        """Execute one simulation tick."""
        with self._lock:
            if not self.is_running or self.is_done:
                return {}

            self.tick += 1

            # Apply cultural currents
            if self.cfg.CULTURAL_CURRENTS_ENABLED:
                self._apply_cultural_currents()

            faction_ids = list(self.factions.keys())
            self.rng.shuffle(faction_ids)
            events_this_tick = []

            for fid in faction_ids:
                faction = self.factions[fid]
                if faction.is_extinct:
                    continue

                # Theory hook: before faction step
                if self.theory:
                    self.theory.on_faction_step(faction, self, self.rng)

                # Faction step
                old_pos = faction.position_id

                skip_standard_economic = False
                if self.theory:
                    skip_standard_economic = self.theory.on_economic_update(faction, self, self.rng) is True

                if not skip_standard_economic:
                    faction.step(self.cfg, self, self.rng, self.tick)

                if faction.is_extinct:
                    events_this_tick.append({'type': 'extinct', 'faction_id': fid})
                    continue

                # Movement
                theory_movement = None
                if self.theory:
                    theory_movement = self.theory.on_movement(faction, self, self.rng)

                target_pos = theory_movement if theory_movement is not None else faction.choose_target(self.cfg, self, self.rng)

                if target_pos != old_pos:
                    if old_pos is not None:
                        self.positions[old_pos].remove_occupant(fid, self.tick)
                    if target_pos is not None:
                        faction.position_id = target_pos
                        self.positions[target_pos].add_occupant(fid, self.tick)

                # Contest resolution
                if faction.position_id is not None:
                    position = self.positions[faction.position_id]
                    defender = self.contest.select_defender(position, self)

                    if defender and defender.id != fid:
                        if self.rng.random() < self.cfg.CONTEST_FREQUENCY:
                            self._resolve_contest(faction, defender, position, events_this_tick)

            # Update positions
            for pos in self.positions.values():
                pos.step(self.cfg, self.rng, self.tick)

            # Log events
            for event in events_this_tick:
                self._log_event('tick', event)

            # Record snapshot
            if self.tick % self.cfg.RECORD_INTERVAL == 0:
                self._record_snapshot()

            # Check early stop
            if self.cfg.EARLY_STOP:
                self._check_early_stop()

            return {'tick': self.tick, 'n_events': len(events_this_tick)}

    def _resolve_contest(self, challenger, defender, position, events_this_tick):
        """Resolve a contest between factions."""
        challenger_fit = 1.0 - abs(challenger.agenda - position.requirement)
        challenger_fit = max(0, challenger_fit)
        base_bid = challenger.bid_score(self.cfg, challenger_fit)
        theory_bonus = challenger.get_theory_bonus(position, self.cfg)
        base_bid *= theory_bonus

        if self.theory:
            challenger_bid = self.theory.on_bid_calculation(
                faction=challenger, fit=challenger_fit, base_bid=base_bid,
                model=self, rng=self.rng
            )
        else:
            challenger_bid = base_bid

        defender_fit = 1.0 - abs(defender.agenda - position.requirement)
        defender_fit = max(0, defender_fit)
        defender_base_bid = defender.bid_score(self.cfg, defender_fit)
        defender_bonus = defender.get_theory_bonus(position, self.cfg)
        defender_base_bid *= defender_bonus

        if self.theory:
            defender_bid = self.theory.on_bid_calculation(
                faction=defender, fit=defender_fit, base_bid=defender_base_bid,
                model=self, rng=self.rng
            )
        else:
            defender_bid = defender_base_bid

        was_challenger = challenger_bid > defender_bid
        winner, loser = (challenger, defender) if was_challenger else (defender, challenger)

        # Use contest.resolve which handles capital modification via events
        result = self.contest.resolve(challenger, defender, position, self)

        events_this_tick.append({
            'type': 'contest',
            'challenger_id': challenger.id,
            'defender_id': defender.id,
            'winner_id': result.winner_id,
            'position_id': position.id,
        })

        if self.theory:
            self.theory.on_contest_result(winner, loser, position, result, self, self.rng)

        # Apply contagion
        if self.theory:
            contagion_result = self.theory.on_contagion(winner, loser, self, self.rng)
            if contagion_result is True:
                self.contagion.apply(winner, loser, tick=self.tick)
            elif contagion_result is None and self.cfg.CONTAGION_TRIGGER == "loss_only":
                self.contagion.apply(winner, loser, tick=self.tick)
        elif self.cfg.CONTAGION_TRIGGER == "loss_only":
            self.contagion.apply(winner, loser, tick=self.tick)

    def _apply_cultural_currents(self) -> None:
        """Apply cultural currents to all factions."""
        for faction in self.factions.values():
            if not faction.is_extinct:
                faction.apply_cultural_currents(self.cfg, self.rng, self.tick)

    def _record_snapshot(self) -> None:
        """Record a snapshot of current state."""
        active_factions = [f for f in self.factions.values() if not f.is_extinct]
        if not active_factions:
            return

        capitals = np.array([f.capital for f in active_factions])
        agendas = np.array([f.agenda for f in active_factions])

        fits = []
        for f in active_factions:
            if f.position_id is not None:
                pos = self.positions[f.position_id]
                fit = 1.0 - abs(f.agenda - pos.requirement)
                fits.append(max(0, fit))
        mean_fit = np.mean(fits) if fits else 0.0

        gini = self._calculate_gini(capitals)
        mono_frac = self._calculate_monoculture_fraction(agendas)

        self.metrics['mean_fit'].append(mean_fit)
        self.metrics['mean_capital'].append(np.mean(capitals))
        self.metrics['n_extinct'].append(sum(1 for f in self.factions.values() if f.is_extinct))
        self.metrics['n_active'].append(len(active_factions))
        self.metrics['gini'].append(gini)
        self.metrics['agenda_std'].append(np.std(agendas))
        self.metrics['monoculture_fraction'].append(mono_frac)

        if self.cfg.RESOURCE_MODEL_ENABLED:
            resource_stocks = [p.resource_stock for p in self.positions.values()]
            n_depleted = sum(1 for p in self.positions.values()
                           if p.resource_stock < self.cfg.RESOURCE_INITIAL_STOCK *
                           self.cfg.RESOURCE_DEPLETION_THRESHOLD)
            spec_matches = []
            for f in active_factions:
                if f.position_id is not None:
                    pos = self.positions[f.position_id]
                    spec_matches.append(pos.get_specialization_match(f.agenda))

            self.metrics['resource_stock_mean'].append(np.mean(resource_stocks))
            self.metrics['resource_stock_std'].append(np.std(resource_stocks))
            self.metrics['n_depleted_positions'].append(n_depleted)
            self.metrics['specialization_match_mean'].append(np.mean(spec_matches) if spec_matches else 0.0)

    def _calculate_gini(self, values: np.ndarray) -> float:
        """Calculate Gini coefficient."""
        if len(values) == 0 or np.sum(values) == 0:
            return 0.0
        sorted_values = np.sort(values)
        n = len(values)
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * sorted_values) - (n + 1) * np.sum(sorted_values)) / (n * np.sum(values))

    def _calculate_monoculture_fraction(self, agendas: np.ndarray) -> float:
        """Calculate largest agenda cluster fraction."""
        if len(agendas) == 0:
            return 0.0
        n = len(agendas)
        threshold = 0.1
        max_cluster = 0
        for i in range(n):
            cluster_size = np.sum(np.abs(agendas - agendas[i]) < threshold)
            max_cluster = max(max_cluster, cluster_size)
        return max_cluster / n

    def _check_early_stop(self) -> None:
        """Check early stop conditions."""
        active = [f for f in self.factions.values() if not f.is_extinct]
        if len(active) <= 1:
            self.is_done = True
            return

        agendas = np.array([f.agenda for f in active])
        if np.std(agendas) < 0.01:
            self.is_done = True
            return

        if self.cfg.MONOCULTURE_THRESHOLD:
            mono_frac = self._calculate_monoculture_fraction(agendas)
            if mono_frac >= self.cfg.MONOCULTURE_THRESHOLD:
                self.is_done = True

    def _log_event(self, event_type: str, data: dict) -> None:
        """Log an event with hash chain."""
        event = {
            'tick': self.tick,
            'type': event_type,
            'data': data,
        }
        self.event_log.append(event)

        event_hash = hashlib.sha256(
            json.dumps(event, sort_keys=True).encode()
        ).hexdigest()

        chain_input = f"{self._last_hash}:{event_hash}"
        self._last_hash = hashlib.sha256(chain_input.encode()).hexdigest()
        self.hash_chain.append(self._last_hash)

    def run(self, n_ticks: Optional[int] = None) -> dict:
        """Run the simulation for specified ticks."""
        self.is_running = True
        self.is_done = False
        ticks = n_ticks or self.cfg.N_TICKS

        # Emit simulation started event
        self.event_bus.publish(Event(
            event_type=EventType.SIMULATION_STARTED,
            tick=0,
            source="model",
            data={'n_ticks': ticks, 'seed': self.seed}
        ))

        while self.tick < ticks and not self.is_done:
            self.step()

        self.is_running = False

        # Emit simulation ended event
        self.event_bus.publish(Event(
            event_type=EventType.SIMULATION_ENDED,
            tick=self.tick,
            source="model",
            data={'final_tick': self.tick, 'reason': 'done' if self.is_done else 'complete'}
        ))

        return self.get_summary()

    def get_summary(self) -> dict:
        """Get simulation summary."""
        active_factions = [f for f in self.factions.values() if not f.is_extinct]
        agendas = np.array([f.agenda for f in active_factions]) if active_factions else np.array([])
        
        # Determine outcome classification
        n_active = len(active_factions)
        if n_active == 0:
            outcome = 'extinction'
        elif n_active == 1:
            outcome = 'monoculture'
        elif len(agendas) > 0:
            mono_frac = self._calculate_monoculture_fraction(agendas)
            agenda_std = np.std(agendas)
            if mono_frac >= 0.95:
                outcome = 'monoculture'
            elif agenda_std < 0.1:
                outcome = 'convergence'
            else:
                outcome = 'healthy'
        else:
            outcome = 'extinction'
        
        return {
            'seed': self.seed,
            'final_tick': self.tick,
            'n_positions': len(self.positions),
            'n_factions': len(self.factions),
            'n_active': n_active,
            'n_extinct': sum(1 for f in self.factions.values() if f.is_extinct),
            'system_legitimacy': self.system_legitimacy,
            'metrics': {k: v[-1] if v else None for k, v in self.metrics.items()},
            'outcome': outcome,
            'agenda_std': float(np.std(agendas)) if len(agendas) > 0 else 0.0,
            'mean_fit': float(np.mean([f.capital for f in active_factions])) if active_factions else 0.0,
        }

    def get_faction_data(self) -> list:
        """Get faction data as list of dicts."""
        data = []
        for f in self.factions.values():
            data.append({
                'faction_id': f.id,
                'agenda': f.agenda,
                'capital': f.capital,
                'position_id': f.position_id,
                'is_extinct': f.is_extinct,
                'is_exited': f.is_exited,
                'total_wins': f.total_wins,
                'total_losses': f.total_losses,
                'social_capital': f.social_capital,
                'theory': f.theory,
            })
        return data

    def get_position_data(self) -> list:
        """Get position data as list of dicts."""
        data = []
        for p in self.positions.values():
            data.append({
                'position_id': p.id,
                'requirement': p.requirement,
                'requirement_target': p.requirement_target,
                'capacity': p.capacity,
                'failure_threshold': p.failure_threshold,
                'is_failed': p.is_failed,
                'current_congestion': p.current_congestion,
                'resource_stock': p.resource_stock,
                'resource_type': p.resource_type,
                'sector': p.sector,
                'occupant_count': p.occupant_count,
                'influence_weight': p.influence_weight,
            })
        return data
