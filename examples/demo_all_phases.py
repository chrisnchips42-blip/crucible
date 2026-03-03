#!/usr/bin/env python3
"""
CRUCIBLE Phase Execution Demo

Demonstrates all implemented features from the phase execution plan:
- Phase 1: Enhanced calibration with multiple optimizers
- Phase 2: Strategic learning with multiple RL algorithms
- Phase 3: Behavioral paradigms (rational, prospect theory, etc.)
- Phase 4: Multi-dimensional agendas and dynamic networks

Usage:
    python demo_all_phases.py

Author: CRUCIBLE Development Team
Date: 2026-03-02
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from crucible.config.config_new import ImmutableConfig
from crucible.core.model import Model


def demo_phase1_calibration():
    """Demonstrate Phase 1: Enhanced Calibration."""
    print("\n" + "="*60)
    print("PHASE 1: Enhanced Calibration & Validation")
    print("="*60)

    try:
        from crucible.extensions.calibration_v2 import (
            CalibrationEngine, CalibrationConfig, CalibrationTarget,
            OptimizerType, quick_calibrate
        )
        from crucible.extensions.data_ingestion import DataIngester, load_us_wealth_inequality

        print("\n1.1 Loading empirical dataset (US Wealth Gini)...")
        dataset = load_us_wealth_inequality()
        print(f"    Loaded {len(dataset.values)} data points")
        print(f"    Quality score: {dataset.quality_score:.2f}")
        print(f"    Source: {dataset.metadata.source}")

        print("\n1.2 Setting up calibration engine...")
        cfg = ImmutableConfig(N_TICKS=200, N_FACTIONS=30, N_POSITIONS=15)
        engine = CalibrationEngine(cfg)

        # Add target
        engine.add_target(
            name='capital_gini',
            values=dataset.values,
            metric_weight=1.0,
            data_source=dataset.metadata.source,
        )

        print(f"    Target: {dataset.name}")
        print(f"    Metric weights: {engine.calib_config.metric_weights}")

        print("\n1.3 Running quick calibration (Differential Evolution)...")
        # Quick calibration with fewer iterations for demo
        engine.calib_config.max_iterations = 3
        engine.calib_config.population_size = 4
        engine.calib_config.fixed_params['N_TICKS'] = 50  # Faster runs

        results = engine.calibrate(
            n_trials=1,
            optimizer=OptimizerType.DIFFERENTIAL_EVOLUTION,
            use_validation=False,  # Skip validation for speed
            verbose=False
        )

        print(f"    Best score: {results['best_score']:.4f}")
        if results['best_params']:
            print(f"    Best parameters:")
            for param, value in list(results['best_params'].items())[:3]:
                print(f"      {param}: {value:.3f}")

        if results['confidence_intervals']:
            print(f"    95% Confidence intervals:")
            for param, (lower, upper) in list(results['confidence_intervals'].items())[:2]:
                print(f"      {param}: [{lower:.3f}, {upper:.3f}]")

        print("\n✓ Phase 1 demo complete!")
        return True

    except ImportError as e:
        print(f"⚠ Skipping Phase 1 demo (missing dependency): {e}")
        return False
    except Exception as e:
        print(f"⚠ Phase 1 demo error: {e}")
        return False


def demo_phase2_strategic_learning():
    """Demonstrate Phase 2: Strategic Learning Enhancements."""
    print("\n" + "="*60)
    print("PHASE 2: Strategic Learning Enhancements")
    print("="*60)

    try:
        from crucible.extensions.strategic_learning_v2 import (
            StrategicFaction, StrategicConfig, LearningAlgorithm,
            create_strategic_faction
        )

        print("\n2.1 Creating strategic factions with different algorithms...")

        # Create factions with different learning algorithms
        algorithms = [
            LearningAlgorithm.Q_LEARNING,
            LearningAlgorithm.SARSA,
            LearningAlgorithm.HEURISTIC,
        ]

        factions = []
        for i, algo in enumerate(algorithms):
            config = StrategicConfig(
                algorithm=algo,
                learning_rate=0.1,
                exploration_rate=0.2,
                seed=42+i,
            )
            faction = StrategicFaction(
                id=i,
                agenda=0.5 + 0.1*i,
                capital=1.0,
                strategic_config=config,
            )
            factions.append(faction)
            print(f"    Created {algo.value} agent (agenda={faction.agenda:.2f})")

        print("\n2.2 Testing state discretization...")
        # Mock position for testing
        class MockPosition:
            requirement = 0.5
            occupant_count = 2

        for faction in factions:
            state = faction._discretize_state(None, MockPosition())
            print(f"    {faction.algorithm.value}: state = {state}")

        print("\n2.3 Testing action selection...")
        class MockModel:
            positions = {0: MockPosition()}

        for faction in factions:
            faction.position_id = 0
            action = faction.choose_action(MockModel())
            print(f"    {faction.algorithm.value}: chose '{action}'")

        print("\n2.4 Testing learning update...")
        for faction in factions:
            next_state = faction._discretize_state(None, MockPosition())
            faction.update_learning(reward=0.5, next_state=next_state, model=MockModel())
            print(f"    {faction.algorithm.value}: updated (ε={faction._epsilon:.3f})")

        print("\n✓ Phase 2 demo complete!")
        return True

    except ImportError as e:
        print(f"⚠ Skipping Phase 2 demo (missing dependency): {e}")
        return False
    except Exception as e:
        print(f"⚠ Phase 2 demo error: {e}")
        return False


def demo_phase3_behavioral_paradigms():
    """Demonstrate Phase 3: Behavioral Paradigms."""
    print("\n" + "="*60)
    print("PHASE 3: Behavioral Paradigms")
    print("="*60)

    try:
        from crucible.extensions.behavioral_paradigms import (
            BehavioralParadigm, ParadigmRegistry, ParadigmParams,
            RationalChoiceAgent, ProspectTheoryAgent, ImitativeAgent,
            HeuristicAgent, InstitutionalAgent, BoundedRationalAgent,
            create_heterogeneous_population
        )

        print("\n3.1 Creating agents with different behavioral paradigms...")

        paradigms = [
            (BehavioralParadigm.RATIONAL_CHOICE, RationalChoiceAgent),
            (BehavioralParadigm.PROSPECT_THEORY, ProspectTheoryAgent),
            (BehavioralParadigm.HEURISTIC, HeuristicAgent),
            (BehavioralParadigm.INSTITUTIONAL, InstitutionalAgent),
            (BehavioralParadigm.BOUNDED_RATIONAL, BoundedRationalAgent),
        ]

        agents = []
        for paradigm, agent_class in paradigms:
            agent = agent_class(
                id=len(agents),
                agenda=0.5,
                capital=1.0,
            )
            agents.append(agent)
            print(f"    Created {paradigm.value} agent")

        print("\n3.2 Testing utility evaluation...")
        for agent in agents:
            utility = agent.evaluate_utility(
                position_value=1.0,
                fit=0.8,
                congestion=2,
                expected_reward=0.5
            )
            print(f"    {agent.__class__.__name__}: utility = {utility:.3f}")

        print("\n3.3 Testing prospect theory value function...")
        pt_agent = agents[1]  # Prospect theory agent
        gain_value = pt_agent._value_function(0.5)
        loss_value = pt_agent._value_function(-0.5)
        print(f"    Value of +0.5 gain: {gain_value:.3f}")
        print(f"    Value of -0.5 loss: {loss_value:.3f}")
        print(f"    Loss aversion ratio: {abs(loss_value/gain_value):.2f}x")

        print("\n3.4 Creating heterogeneous population...")
        distribution = {
            BehavioralParadigm.RATIONAL_CHOICE: 0.3,
            BehavioralParadigm.PROSPECT_THEORY: 0.25,
            BehavioralParadigm.HEURISTIC: 0.25,
            BehavioralParadigm.INSTITUTIONAL: 0.2,
        }
        pop = create_heterogeneous_population(
            paradigm_distribution=distribution,
            n_agents=20,
        )
        print(f"    Created {len(pop)} agents")

        # Count by paradigm
        paradigm_counts = {}
        for agent in pop:
            paradigm_name = agent.__class__.__name__.replace('Agent', '')
            paradigm_counts[paradigm_name] = paradigm_counts.get(paradigm_name, 0) + 1

        print(f"    Distribution: {paradigm_counts}")

        print("\n✓ Phase 3 demo complete!")
        return True

    except ImportError as e:
        print(f"⚠ Skipping Phase 3 demo (missing dependency): {e}")
        return False
    except Exception as e:
        print(f"⚠ Phase 3 demo error: {e}")
        return False


def demo_phase4_multidimensional():
    """Demonstrate Phase 4: Multi-dimensional Agendas."""
    print("\n" + "="*60)
    print("PHASE 4: Multi-dimensional & Endogenous Features")
    print("="*60)

    try:
        from crucible.extensions.multidimensional import (
            MultiDimensionalModel, MultiDimensionalConfig,
            create_correlated_agendas, analyze_dimension_importance
        )

        print("\n4.1 Creating 2D agenda space model...")
        model = MultiDimensionalModel(
            n_positions=20,
            n_factions=40,
            n_dimensions=2,
            seed=42,
        )
        print(f"    Positions: {model.n_positions}")
        print(f"    Factions: {model.n_factions}")
        print(f"    Dimensions: {model.n_dims}")

        print("\n4.2 Running simulation (100 ticks)...")
        summary = model.run(n_ticks=100)
        print(f"    Final active factions: {summary['final_active']}")
        print(f"    Final mean fit: {summary['final_mean_fit']:.3f}")
        print(f"    Final diversity: {summary['final_diversity']:.3f}")

        print("\n4.3 Testing correlated agendas...")
        correlated = create_correlated_agendas(
            n_factions=10,
            n_dims=3,
            correlation=0.7,
            seed=42
        )
        print(f"    Created {correlated.shape} correlated agenda matrix")
        print(f"    Sample agenda: {correlated[0]}")

        print("\n✓ Phase 4 demo complete!")
        return True

    except ImportError as e:
        print(f"⚠ Skipping Phase 4 demo (missing dependency): {e}")
        return False
    except Exception as e:
        print(f"⚠ Phase 4 demo error: {e}")
        return False


def demo_phase4_dynamic_network():
    """Demonstrate Dynamic Network Evolution."""
    print("\n" + "="*60)
    print("PHASE 4 (cont.): Dynamic Network Evolution")
    print("="*60)

    try:
        from crucible.extensions.dynamic_network import (
            DynamicNetwork, DynamicNetworkConfig, DemocracyLayer,
            create_dynamic_network
        )
        import networkx as nx

        print("\n4.4 Creating dynamic network...")
        base_graph = nx.barabasi_albert_graph(20, 2, seed=42)
        config = DynamicNetworkConfig(
            edge_creation_prob=0.05,
            homophily_strength=0.5,
            capture_threshold=1.5,
        )
        network = create_dynamic_network(base_graph, config)

        print(f"    Initial edges: {network.graph.number_of_edges()}")
        print(f"    Initial density: {nx.density(network.graph):.3f}")

        print("\n4.5 Simulating network evolution...")
        # Mock factions for testing
        class MockFaction:
            def __init__(self, id, agenda, capital, position_id):
                self.id = id
                self.agenda = agenda
                self.capital = capital
                self.position_id = position_id
                self.is_extinct = False

        factions = {
            i: MockFaction(i, 0.5, 1.0 + 0.1*i, i % 20)
            for i in range(30)
        }

        rng = np.random.default_rng(42)

        for tick in range(50):
            changes = network.step(factions, rng)

        print(f"    Final edges: {network.graph.number_of_edges()}")
        print(f"    Final density: {nx.density(network.graph):.3f}")
        print(f"    Capture events: {len(network.capture_events)}")

        metrics = network.get_network_metrics()
        print(f"\n    Network metrics:")
        print(f"      Clustering coefficient: {metrics['clustering']:.3f}")
        print(f"      Average degree: {metrics['avg_degree']:.2f}")
        print(f"      Institutional ALPHA: {metrics['institutional_ALPHA']:.2f}")

        print("\n4.6 Testing democracy layer...")
        democracy = DemocracyLayer(network)

        # Create a proposal
        proposer = MockFaction(0, 0.5, 2.0, 0)
        proposal_id = democracy.propose_change(
            proposer,
            change_type='ALPHA',
            proposed_value=0.6,
            cost=0.1
        )
        print(f"    Created proposal #{proposal_id}: ALPHA → 0.6")

        # Vote on proposal
        for i, faction in enumerate(factions.values()):
            vote = i % 2 == 0  # Alternate votes
            democracy.vote(faction, proposal_id, vote)

        # Resolve
        resolved = democracy.resolve_proposals(rng)
        for prop in resolved:
            print(f"    Proposal {prop['id']}: {prop['status']} "
                  f"({prop['votes_for']} for, {prop['votes_against']} against)")

        print("\n✓ Dynamic network demo complete!")
        return True

    except ImportError as e:
        print(f"⚠ Skipping dynamic network demo (missing dependency): {e}")
        return False
    except Exception as e:
        print(f"⚠ Dynamic network demo error: {e}")
        return False


def main():
    """Run all phase demonstrations."""
    print("\n" + "="*60)
    print("CRUCIBLE PHASE EXECUTION DEMO")
    print("Testing all implemented features")
    print("="*60)

    results = {
        'Phase 1 (Calibration)': demo_phase1_calibration(),
        'Phase 2 (Strategic Learning)': demo_phase2_strategic_learning(),
        'Phase 3 (Behavioral Paradigms)': demo_phase3_behavioral_paradigms(),
        'Phase 4 (Multi-dimensional)': demo_phase4_multidimensional(),
        'Phase 4 (Dynamic Network)': demo_phase4_dynamic_network(),
    }

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    for phase, success in results.items():
        status = "✓ PASS" if success else "⚠ SKIP/FAIL"
        print(f"  {phase}: {status}")

    n_passed = sum(results.values())
    n_total = len(results)
    print(f"\n{n_passed}/{n_total} demos completed successfully")

    print("\n" + "="*60)
    print("For full documentation, see:")
    print("  - PHASE_EXECUTION_PLAN.md")
    print("  - crucible/extensions/calibration_v2.py")
    print("  - crucible/extensions/strategic_learning_v2.py")
    print("  - crucible/extensions/behavioral_paradigms.py")
    print("  - crucible/extensions/data_ingestion.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
