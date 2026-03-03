#!/usr/bin/env python3
"""
CRUCIBLE: Quick Calibration Examples

Run quick calibration examples against real-world data:
1. U.S. Congressional incumbent re-election rates
2. Corporate executive turnover
3. Academic citation Gini coefficients

Usage:
    python quick_calibration.py                    # Run all examples
    python quick_calibration.py --example congress # Run specific example
    python quick_calibration.py --quick            # Quick test (fewer iterations)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from crucible import Config, Model
from crucible.analysis.calibration import EmpiricalCalibrator


def run_congress_calibration(quick=False):
    """
    Calibrate against U.S. Congressional data.
    
    Target data:
    - Incumbent re-election rate: ~93% (Clerk.House.gov)
    - Polarization index: ~0.82 (DW-NOMINATE)
    """
    print("\n" + "="*60)
    print("Example 1: U.S. Congressional Calibration")
    print("="*60)
    
    # Empirical targets
    target_data = {
        'incumbent_reelection_rate': np.array([0.93]),
        'polarization_index': np.array([0.82]),
    }
    
    def congress_model(params):
        cfg = Config(
            ALPHA=params.get('ALPHA', 0.5),
            MU=params.get('MU', 0.1),
            INCUMBENT_SHARE=params.get('INCUMBENT_SHARE', 0.5),
            N_FACTIONS=100,  # Scaled down for speed
            N_TICKS=1000 if quick else 2000,
            EARLY_STOP=False,
        )
        return Model(cfg)
    
    calibrator = EmpiricalCalibrator(congress_model, target_data)
    
    n_iter = 50 if quick else 100
    result = calibrator.calibrate(
        param_names=['ALPHA', 'MU', 'INCUMBENT_SHARE'],
        n_iterations=n_iter,
    )
    
    print("\n=== Results ===")
    print(f"ALPHA (merit weight): {result.optimal_params['ALPHA']:.3f}")
    print(f"MU (party discipline): {result.optimal_params['MU']:.3f}")
    print(f"INCUMBENT_SHARE (fundraising advantage): {result.optimal_params['INCUMBENT_SHARE']:.3f}")
    print(f"Fit score: {result.fit_score:.3f}")
    
    print("\n=== Interpretation ===")
    alpha = result.optimal_params['ALPHA']
    mu = result.optimal_params['MU']
    inc = result.optimal_params['INCUMBENT_SHARE']
    
    print(f"• Campaign finance accounts for {(1-alpha)*100:.0f}% of electoral success")
    print(f"• Merit/competence accounts for {alpha*100:.0f}% of success")
    print(f"• Party discipline is {'strong' if mu > 0.5 else 'moderate'} ({mu*100:.0f}% imitation)")
    print(f"• Incumbents hold {inc*100:.0f}% of campaign resources")
    
    return result


def run_corporate_calibration(quick=False):
    """
    Calibrate against corporate executive turnover data.
    
    Target data:
    - CEO turnover rate: ~10% annually (BLS JOLTS)
    - Average tenure: ~7.5 years (HBR)
    """
    print("\n" + "="*60)
    print("Example 2: Corporate Executive Turnover Calibration")
    print("="*60)
    
    target_data = {
        'turnover_rate': np.array([0.10]),
        'avg_tenure': np.array([7.5]),
    }
    
    def corporate_model(params):
        cfg = Config(
            ALPHA=params.get('ALPHA', 0.6),
            MU=params.get('MU', 0.2),
            NOISE=params.get('NOISE', 0.1),
            REQ_DRIFT_VAR=params.get('DRIFT', 0.002),
            N_FACTIONS=200,
            N_TICKS=1000 if quick else 2000,
        )
        return Model(cfg)
    
    calibrator = EmpiricalCalibrator(corporate_model, target_data)
    
    n_iter = 50 if quick else 100
    result = calibrator.calibrate(
        param_names=['ALPHA', 'MU', 'NOISE', 'REQ_DRIFT_VAR'],
        n_iterations=n_iter,
    )
    
    print("\n=== Results ===")
    for param, value in result.optimal_params.items():
        print(f"{param}: {value:.4f}")
    print(f"Fit score: {result.fit_score:.3f}")
    
    return result


def run_academic_calibration(quick=False):
    """
    Calibrate against academic citation data.
    
    Target data:
    - Citation Gini: ~0.85 (highly skewed)
    - Top-10 department market share: ~45%
    """
    print("\n" + "="*60)
    print("Example 3: Academic Citation Dynamics Calibration")
    print("="*60)
    
    target_data = {
        'citation_gini': np.array([0.85]),
        'top_10_share': np.array([0.45]),
    }
    
    def academic_model(params):
        cfg = Config(
            ALPHA=params.get('ALPHA', 0.7),
            MU=params.get('MU', 0.3),
            N_FACTIONS=100,
            N_TICKS=1000 if quick else 2000,
        )
        return Model(cfg)
    
    calibrator = EmpiricalCalibrator(academic_model, target_data)
    
    n_iter = 50 if quick else 100
    result = calibrator.calibrate(
        param_names=['ALPHA', 'MU'],
        n_iterations=n_iter,
    )
    
    print("\n=== Results ===")
    for param, value in result.optimal_params.items():
        print(f"{param}: {value:.3f}")
    print(f"Fit score: {result.fit_score:.3f}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Quick calibration examples')
    parser.add_argument('--example', '-e', 
                        choices=['congress', 'corporate', 'academic', 'all'],
                        default='all',
                        help='Which example to run')
    parser.add_argument('--quick', '-q', action='store_true',
                        help='Quick mode (fewer iterations)')
    
    args = parser.parse_args()
    
    print("=== CRUCIBLE Quick Calibration ===")
    print("Calibrating model parameters against real-world data...\n")
    
    if args.example in ['congress', 'all']:
        run_congress_calibration(quick=args.quick)
    
    if args.example in ['corporate', 'all']:
        run_corporate_calibration(quick=args.quick)
    
    if args.example in ['academic', 'all']:
        run_academic_calibration(quick=args.quick)
    
    print("\n=== Complete ===")
    print("See EMPIRICAL_CALIBRATION_GUIDE.md for detailed documentation.")


if __name__ == '__main__':
    main()
