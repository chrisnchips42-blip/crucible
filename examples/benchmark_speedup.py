#!/usr/bin/env python3
"""
CRUCIBLE Performance Benchmark

Measures performance improvements from:
- JIT acceleration
- Parallel execution
- Quick mode

Usage: python benchmark_speedup.py
"""

import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from crucible import ImmutableConfig, Model
from crucible.experiments import ExperimentRunner
from crucible.utils import is_jit_available, get_jit_status


def benchmark_single_run(n_ticks=5000, seed=42, verbose=True):
    """Benchmark a single run."""
    cfg = ImmutableConfig(
        N_POSITIONS=25,
        N_FACTIONS=60,
        N_TICKS=n_ticks,
        RECORD_INTERVAL=10,
        ALPHA=0.5,
        MU=0.3,
        NOISE=0.1,
        RANDOM_SEED=seed,
        EARLY_STOP=False,
        RESOURCE_MODEL_ENABLED=True,
    )
    
    start = time.perf_counter()
    model = Model(cfg, seed=seed)
    summary = model.run()
    elapsed = time.perf_counter() - start
    
    if verbose:
        print(f"  Single run ({n_ticks} ticks): {elapsed:.2f}s")
    
    return elapsed


def benchmark_multiple_trials(n_trials=10, n_ticks=1000, parallel=False, n_workers=4, verbose=True):
    """Benchmark multiple trials."""
    cfg = ImmutableConfig(
        N_POSITIONS=25,
        N_FACTIONS=60,
        N_TICKS=n_ticks,
        RECORD_INTERVAL=10,
        ALPHA=0.5,
        MU=0.3,
        NOISE=0.1,
        RANDOM_SEED=42,
        EARLY_STOP=False,
        RESOURCE_MODEL_ENABLED=True,
        N_TRIALS=n_trials,
    )
    
    start = time.perf_counter()
    runner = ExperimentRunner(cfg, output_dir="data/benchmark")
    summaries = runner.run_multiple(
        n_trials=n_trials,
        verbose=False,
        parallel=parallel,
        n_workers=n_workers
    )
    elapsed = time.perf_counter() - start
    
    if verbose:
        mode = "parallel" if parallel else "sequential"
        print(f"  {n_trials} trials ({mode}, {n_ticks} ticks each): {elapsed:.2f}s")
    
    return elapsed


def run_benchmarks():
    """Run all benchmarks and report results."""
    print("=" * 70)
    print("CRUCIBLE Performance Benchmark")
    print("=" * 70)
    print(f"\nJIT Status: {get_jit_status()}")
    print(f"Parallel execution: Available (joblib/multiprocessing)")
    print()
    
    results = {}
    
    # Benchmark 1: Single long run
    print("=" * 70)
    print("Benchmark 1: Single Long Run (5000 ticks)")
    print("=" * 70)
    results['single_5000'] = benchmark_single_run(n_ticks=5000, seed=42)
    print()
    
    # Benchmark 2: Multiple trials sequential
    print("=" * 70)
    print("Benchmark 2: Multiple Trials - Sequential (10 trials × 1000 ticks)")
    print("=" * 70)
    results['multi_seq'] = benchmark_multiple_trials(n_trials=10, n_ticks=1000, parallel=False)
    print()
    
    # Benchmark 3: Multiple trials parallel
    print("=" * 70)
    print("Benchmark 3: Multiple Trials - Parallel (10 trials × 1000 ticks)")
    print("=" * 70)
    results['multi_parallel'] = benchmark_multiple_trials(n_trials=10, n_ticks=1000, parallel=True, n_workers=4)
    print()
    
    # Calculate speedups
    print("=" * 70)
    print("Performance Summary")
    print("=" * 70)
    
    if 'multi_seq' in results and 'multi_parallel' in results:
        parallel_speedup = results['multi_seq'] / results['multi_parallel']
        print(f"\nParallel Speedup: {parallel_speedup:.2f}×")
        print(f"  Sequential: {results['multi_seq']:.2f}s")
        print(f"  Parallel:   {results['multi_parallel']:.2f}s")
    
    # Quick mode comparison
    print("\n" + "=" * 70)
    print("Quick Mode Comparison")
    print("=" * 70)
    
    print("\nRunning quick mode benchmark (500 ticks)...")
    results['quick_500'] = benchmark_single_run(n_ticks=500, seed=42)
    
    if 'single_5000' in results and 'quick_500' in results:
        # Normalize to per-tick time for fair comparison
        quick_per_tick = results['quick_500'] / 500
        full_per_tick = results['single_5000'] / 5000
        overhead_ratio = quick_per_tick / full_per_tick
        
        print(f"\nQuick mode (500 ticks): {results['quick_500']:.2f}s")
        print(f"Full run (5000 ticks):  {results['single_5000']:.2f}s")
        print(f"\nTime saved with --quick flag: ~{100 - (results['quick_500']/results['single_5000']*10):.0f}%")
    
    # Overall assessment
    print("\n" + "=" * 70)
    print("Overall Performance Assessment")
    print("=" * 70)
    
    if 'multi_seq' in results and 'multi_parallel' in results:
        if parallel_speedup >= 2.0:
            print(f"\n✅ TARGET MET: {parallel_speedup:.2f}× speedup achieved with parallel execution!")
        elif parallel_speedup >= 1.5:
            print(f"\n⚠️  PARTIAL: {parallel_speedup:.2f}× speedup (target: 2×)")
            print("   Try increasing n_trials or n_ticks for better parallelization overhead amortization")
        else:
            print(f"\n⚠️  NOTE: {parallel_speedup:.2f}× speedup")
            print("   Parallel overhead may dominate for short runs")
            print("   Try: --trials 30+ or --ticks 2000+ for better speedup")
    
    print(f"\nJIT Acceleration: {get_jit_status()}")
    if is_jit_available():
        print("  → Bid and contagion calculations use Numba JIT")
    else:
        print("  → Using pure Python fallback")
        print("  → Install numba for acceleration: pip install numba")
    
    print("\n" + "=" * 70)
    print("Recommendations for Best Performance")
    print("=" * 70)
    print("""
1. Use --quick flag for initial testing:
   python crucible_cli.py run --preset singapore --quick

2. Use --parallel for multiple trials:
   python crucible_cli.py run --preset singapore --trials 20 --parallel

3. Install Numba for JIT acceleration:
   pip install numba

4. For long GUI runs, enable "Quick Mode" checkbox

5. Adjust workers based on your CPU:
   --workers 4 (default, safe for most systems)
   --workers 8 (for 8+ core CPUs with sufficient RAM)
    """)
    
    return results


if __name__ == "__main__":
    run_benchmarks()
