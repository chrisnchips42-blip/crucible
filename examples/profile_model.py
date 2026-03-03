#!/usr/bin/env python3
"""
CRUCIBLE Performance Profiler

Profiles the model with specified parameters to identify bottlenecks.
Usage: python profile_model.py
"""

import cProfile
import pstats
import io
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from crucible import ImmutableConfig, Model


def run_simulation():
    """Run simulation with profiling parameters."""
    cfg = ImmutableConfig(
        N_POSITIONS=25,
        N_FACTIONS=60,
        N_TICKS=10000,
        RECORD_INTERVAL=10,
        ALPHA=0.5,
        MU=0.3,
        NOISE=0.1,
        RANDOM_SEED=42,
        EARLY_STOP=False,  # Disable to ensure full run
        RESOURCE_MODEL_ENABLED=True,
    )
    
    model = Model(cfg, seed=42)
    summary = model.run()
    return summary


def profile_simulation():
    """Profile the simulation and print results."""
    print("=" * 70)
    print("CRUCIBLE Performance Profiler")
    print("=" * 70)
    print("\nParameters:")
    print("  N_POSITIONS=25, N_FACTIONS=60, N_TICKS=10000")
    print("\nRunning profiler...\n")
    
    # Profile the simulation
    profiler = cProfile.Profile()
    profiler.enable()
    
    summary = run_simulation()
    
    profiler.disable()
    
    # Print summary
    print("\n" + "=" * 70)
    print("Simulation Complete")
    print("=" * 70)
    print(f"  Final outcome: {summary.get('outcome', 'unknown')}")
    print(f"  Final active factions: {summary.get('final_active', 0)}")
    print(f"  Mean fit: {summary.get('final_mean_fit', 0):.4f}")
    
    # Print profiling stats
    print("\n" + "=" * 70)
    print("Performance Profile (Top 30 functions by cumulative time)")
    print("=" * 70)
    
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats('cumulative')
    stats.print_stats(30)
    
    print(stream.getvalue())
    
    # Also sort by time spent in function itself (not including subcalls)
    print("\n" + "=" * 70)
    print("Top 30 functions by internal time (excluding subcalls)")
    print("=" * 70)
    
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats('time')
    stats.print_stats(30)
    
    print(stream.getvalue())
    
    # Save full profile to file
    profile_file = "data/profile_stats.txt"
    Path("data").mkdir(exist_ok=True)
    
    with open(profile_file, 'w') as f:
        stats = pstats.Stats(profiler, stream=f)
        stats.sort_stats('cumulative')
        f.write("CRUCIBLE Performance Profile\n")
        f.write("=" * 70 + "\n\n")
        stats.print_stats()
    
    print(f"\nFull profile saved to: {profile_file}")
    
    return profiler


if __name__ == "__main__":
    profile_simulation()
