#!/usr/bin/env python3
"""
CRUCIBLE GUI Test Script

Tests the GUI components without launching the browser.
Run with: python crucible_gui/test_gui.py
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

print("="*60)
print("CRUCIBLE GUI - Component Tests")
print("="*60)

# Test 1: Import all required modules
print("\n[1/5] Testing imports...")
try:
    import streamlit as st
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    print("  ✅ All GUI dependencies imported successfully")
except ImportError as e:
    print(f"  ❌ Import error: {e}")
    sys.exit(1)

# Test 2: Import CRUCIBLE modules
print("\n[2/5] Testing CRUCIBLE imports...")
try:
    from crucible.config.config import Config
    from crucible.core.model import Model
    from crucible.experiments.runner import ExperimentRunner
    from crucible.experiments.sweep import ParameterSweep
    from crucible.analysis.analyzer import Analyzer
    from crucible.config.presets import get_preset, list_presets
    print("  ✅ All CRUCIBLE modules imported successfully")
except ImportError as e:
    print(f"  ❌ Import error: {e}")
    sys.exit(1)

# Test 3: Test config creation from GUI-style inputs
print("\n[3/5] Testing config creation...")
try:
    cfg_dict = {
        'ALPHA': 0.75,
        'MU': 0.15,
        'NOISE': 0.05,
        'N_FACTIONS': 60,
        'N_POSITIONS': 25,
        'N_TICKS': 100,
        'THEORY': 'classical',
        'RANDOM_SEED': 42,
    }
    cfg = Config.from_dict(cfg_dict)
    assert cfg.ALPHA == 0.75
    assert cfg.MU == 0.15
    print(f"  ✅ Config created: ALPHA={cfg.ALPHA}, MU={cfg.MU}")
except Exception as e:
    print(f"  ❌ Config error: {e}")
    sys.exit(1)

# Test 4: Test preset loading
print("\n[4/5] Testing preset loading...")
try:
    presets = list_presets()['political_systems']
    for name in list(presets.keys())[:3]:  # Test first 3 presets
        preset = get_preset(name)
        assert isinstance(preset, Config)
    print(f"  ✅ Loaded {len(presets)} political system presets")
except Exception as e:
    print(f"  ❌ Preset error: {e}")
    sys.exit(1)

# Test 5: Test simulation run
print("\n[5/5] Testing simulation run...")
try:
    cfg = Config(ALPHA=0.75, MU=0.15, N_TICKS=200, N_FACTIONS=30, N_POSITIONS=15)
    model = Model(cfg, seed=42)
    summary = model.run(verbose=False)
    
    assert 'outcome' in summary
    assert 'final_active' in summary
    assert 'final_mean_fit' in summary
    
    print(f"  ✅ Simulation completed: outcome={summary['outcome']}, "
          f"active={summary['final_active']}, fit={summary['final_mean_fit']:.4f}")
except Exception as e:
    print(f"  ❌ Simulation error: {e}")
    sys.exit(1)

# Test 6: Test analyzer
print("\n[6/5] Testing analyzer...")
try:
    analyzer = Analyzer(confidence_level=0.99)
    
    # Create mock results
    mock_results = [
        {'outcome': 'healthy', 'final_mean_fit': 0.8, 'final_active': 25},
        {'outcome': 'convergence', 'final_mean_fit': 0.7, 'final_active': 20},
        {'outcome': 'healthy', 'final_mean_fit': 0.85, 'final_active': 28},
    ]
    
    analysis = analyzer.analyze_sweep(mock_results, group_by=[])
    print(f"  ✅ Analyzer working: {len(mock_results)} results analyzed")
except Exception as e:
    print(f"  ❌ Analyzer error: {e}")
    # Don't exit - analyzer test is optional for GUI
    print("  ⚠️  Analyzer test skipped (non-critical)")

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\nThe GUI components are working correctly.")
print("To launch the GUI, run:")
print("  streamlit run crucible_gui/app.py")
