"""CRUCIBLE Analysis Package"""

from .analyzer import Analyzer, StatisticalTestResult, analyze_experiment, load_sweep_results
from .advanced import AdvancedAnalyzer, BayesianResult, PowerAnalysisResult, SequentialTestResult
from .visualization import Visualization, create_visualization
from .bayesian import BayesianModel, OutcomeModel, EffectSizeModel, HierarchicalCalibrationModel
from .bayesian import create_bayesian_model, compare_models
from .report import LaTeXReportGenerator, create_report_generator

__all__ = [
    # Basic analysis
    'Analyzer', 'StatisticalTestResult', 'analyze_experiment', 'load_sweep_results',
    # Statistical analysis
    'AdvancedAnalyzer', 'BayesianResult', 'PowerAnalysisResult', 'SequentialTestResult',
    # Visualization
    'Visualization', 'create_visualization',
    # Bayesian
    'BayesianModel', 'OutcomeModel', 'EffectSizeModel', 'HierarchicalCalibrationModel',
    'create_bayesian_model', 'compare_models',
    # Reports
    'LaTeXReportGenerator', 'create_report_generator',
]
