"""
CRUCIBLE Visualization Module

Plotting, animation, and dashboard generation for simulation results.
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


class Visualization:
    """
    Visualization tools for CRUCIBLE results.
    
    Generates:
    - Phase diagrams
    - Time series plots
    - Network visualizations
    - Agenda space plots
    - Distribution comparisons
    """
    
    def __init__(self, output_dir: str = "data/viz", style: str = 'default'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.style = style
        
        # Try to import matplotlib
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
            self.plt = plt
            self.available = True
        except ImportError:
            self.available = False
            self.plt = None
    
    def phase_diagram(self, data: Dict, x_param: str, y_param: str,
                      outcome_field: str = 'outcome',
                      title: str = "Phase Diagram",
                      filename: str = "phase_diagram.png") -> str:
        """
        Generate phase diagram from sweep results.
        
        Args:
            data: Phase diagram data from Analyzer
            x_param: X-axis parameter name
            y_param: Y-axis parameter name
            outcome_field: Field to visualize
            title: Plot title
            filename: Output filename
        
        Returns:
            Path to saved figure
        """
        if not self.available:
            return self._text_phase_diagram(data, x_param, y_param, filename.replace('.png', '.txt'))
        
        fig, ax = self.plt.subplots(figsize=(10, 8))
        
        x_values = data.get('x_values', [])
        y_values = data.get('y_values', [])
        outcome_matrix = data.get('outcome_matrix', [])
        
        if not x_values or not y_values or not outcome_matrix:
            return ""
        
        # Create color map for outcomes
        outcome_colors = {
            'healthy': '#2ecc71',
            'convergence': '#3498db',
            'monoculture': '#e74c3c',
            'extinction': '#34495e',
            'unknown': '#95a5a6',
        }
        
        # Create numeric matrix for plotting
        outcome_to_num = {o: i for i, o in enumerate(outcome_colors.keys())}
        num_matrix = np.zeros((len(y_values), len(x_values)))
        
        for i, row in enumerate(outcome_matrix):
            for j, outcome in enumerate(row):
                num_matrix[i, j] = outcome_to_num.get(outcome, len(outcome_colors) - 1)
        
        # Plot heatmap
        im = ax.imshow(num_matrix, aspect='auto', origin='lower',
                       extent=[min(x_values), max(x_values), min(y_values), max(y_values)],
                       cmap='tab10')
        
        ax.set_xlabel(x_param)
        ax.set_ylabel(y_param)
        ax.set_title(title)
        
        # Colorbar with outcome labels
        cbar = self.plt.colorbar(im, ax=ax, ticks=np.arange(len(outcome_colors)))
        cbar.ax.set_yticklabels(list(outcome_colors.keys()))
        
        # Save
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches='tight')
        self.plt.close(fig)
        
        return str(path)
    
    def _text_phase_diagram(self, data: Dict, x_param: str, y_param: str,
                            filename: str) -> str:
        """Generate ASCII phase diagram when matplotlib unavailable."""
        x_values = data.get('x_values', [])
        y_values = data.get('y_values', [])
        outcome_matrix = data.get('outcome_matrix', [])
        
        if not x_values or not y_values or not outcome_matrix:
            return ""
        
        # Outcome symbols
        symbols = {
            'healthy': 'H',
            'convergence': 'C',
            'monoculture': 'M',
            'extinction': 'X',
            'unknown': '?',
        }
        
        lines = []
        lines.append(f"Phase Diagram: {y_param} vs {x_param}")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"Legend: H=healthy, C=convergence, M=monoculture, X=extinction")
        lines.append("")
        
        # Y-axis label
        lines.append(f"{y_param}")
        
        # Matrix (reversed for correct orientation)
        for i, (y, row) in reversed(list(enumerate(zip(y_values, outcome_matrix)))):
            row_str = f"{y:6.2f} | " + " ".join(symbols.get(o, '?') for o in row)
            lines.append(row_str)
        
        # X-axis
        lines.append("")
        lines.append(" " * 8 + "+" + "-" * (len(x_values) * 2))
        lines.append(" " * 8 + " ".join(f"{x:.2f}"[:4] for x in x_values))
        lines.append("")
        lines.append(f"{' ' * 8}{x_param} -->")
        
        text = "\n".join(lines)
        
        path = self.output_dir / filename
        with open(path, 'w') as f:
            f.write(text)
        
        return str(path)
    
    def time_series(self, metrics: Dict[str, List[float]],
                    title: str = "Simulation Metrics",
                    filename: str = "time_series.png") -> str:
        """
        Plot time series of metrics.
        """
        if not self.available:
            return self._text_time_series(metrics, filename.replace('.png', '.txt'))
        
        fig, axes = self.plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        metric_configs = [
            ('mean_fit', 'Mean Fit', 'green'),
            ('n_active', 'Active Factions', 'blue'),
            ('gini', 'Gini Coefficient', 'red'),
            ('agenda_std', 'Agenda Std Dev', 'purple'),
        ]
        
        for ax, (metric, label, color) in zip(axes, metric_configs):
            if metric in metrics and metrics[metric]:
                values = metrics[metric]
                ticks = list(range(len(values)))
                ax.plot(ticks, values, color=color, linewidth=1)
                ax.set_xlabel('Tick')
                ax.set_ylabel(label)
                ax.set_title(f'{label} Over Time')
                ax.grid(True, alpha=0.3)
        
        self.plt.suptitle(title)
        self.plt.tight_layout()
        
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches='tight')
        self.plt.close(fig)
        
        return str(path)
    
    def _text_time_series(self, metrics: Dict[str, List[float]],
                          filename: str) -> str:
        """Generate ASCII time series."""
        lines = []
        lines.append("Time Series Metrics")
        lines.append("=" * 60)
        
        for metric, values in metrics.items():
            if not values:
                continue
            
            lines.append(f"\n{metric}:")
            
            # Simple sparkline
            min_v, max_v = min(values), max(values)
            range_v = max_v - min_v if max_v > min_v else 1
            
            # Sample every Nth value
            step = max(1, len(values) // 50)
            sampled = values[::step]
            
            sparkline = ""
            for v in sampled:
                normalized = (v - min_v) / range_v
                bar_len = int(normalized * 10)
                sparkline += "█" * bar_len + " "
            
            lines.append(f"  Range: [{min_v:.3f}, {max_v:.3f}]")
            lines.append(f"  {sparkline}")
        
        text = "\n".join(lines)
        
        path = self.output_dir / filename
        with open(path, 'w') as f:
            f.write(text)
        
        return str(path)
    
    def outcome_distribution(self, outcomes: List[str],
                             title: str = "Outcome Distribution",
                             filename: str = "outcomes.png") -> str:
        """
        Plot outcome distribution bar chart.
        """
        if not self.available:
            return self._text_outcome_distribution(outcomes, filename.replace('.png', '.txt'))
        
        # Count outcomes
        outcome_counts = {}
        for o in outcomes:
            outcome_counts[o] = outcome_counts.get(o, 0) + 1
        
        fig, ax = self.plt.subplots(figsize=(8, 6))
        
        colors = {
            'healthy': '#2ecc71',
            'convergence': '#3498db',
            'monoculture': '#e74c3c',
            'extinction': '#34495e',
            'unknown': '#95a5a6',
        }
        
        labels = list(outcome_counts.keys())
        values = [outcome_counts[l] for l in labels]
        bar_colors = [colors.get(l, '#95a5a6') for l in labels]
        
        ax.bar(labels, values, color=bar_colors)
        ax.set_ylabel('Count')
        ax.set_title(title)
        
        # Add value labels
        for i, v in enumerate(values):
            ax.text(i, v + 0.1, str(v), ha='center')
        
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches='tight')
        self.plt.close(fig)
        
        return str(path)
    
    def _text_outcome_distribution(self, outcomes: List[str],
                                   filename: str) -> str:
        """Generate ASCII outcome distribution."""
        outcome_counts = {}
        for o in outcomes:
            outcome_counts[o] = outcome_counts.get(o, 0) + 1
        
        total = len(outcomes)
        
        lines = []
        lines.append("Outcome Distribution")
        lines.append("=" * 60)
        lines.append("")
        
        for outcome, count in sorted(outcome_counts.items(), key=lambda x: -x[1]):
            pct = count / total * 100
            bar_len = int(pct / 2)
            bar = "█" * bar_len
            lines.append(f"{outcome:15} | {bar:25} | {count:4} ({pct:5.1f}%)")
        
        lines.append("")
        lines.append(f"Total: {total} runs")
        
        text = "\n".join(lines)
        
        path = self.output_dir / filename
        with open(path, 'w') as f:
            f.write(text)
        
        return str(path)
    
    def comparison_plot(self, data1: Dict, data2: Dict,
                        metric: str, label1: str, label2: str,
                        title: str = "Comparison",
                        filename: str = "comparison.png") -> str:
        """
        Compare metric between two conditions.
        """
        if not self.available:
            return ""
        
        fig, ax = self.plt.subplots(figsize=(10, 6))
        
        values1 = data1.get(metric, [])
        values2 = data2.get(metric, [])
        
        if values1:
            ax.plot(values1, label=label1, color='blue', alpha=0.7)
        if values2:
            ax.plot(values2, label=label2, color='red', alpha=0.7)
        
        ax.set_xlabel('Tick')
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches='tight')
        self.plt.close(fig)
        
        return str(path)
    
    def generate_html_dashboard(self, results: Dict,
                                filename: str = "dashboard.html") -> str:
        """
        Generate HTML dashboard with embedded visualizations.
        """
        # Generate all visualizations
        viz_paths = {}
        
        if 'metrics' in results:
            viz_paths['time_series'] = self.time_series(
                results['metrics'], 
                filename="dashboard_timeseries.png"
            )
        
        if 'outcomes' in results:
            viz_paths['outcomes'] = self.outcome_distribution(
                results['outcomes'],
                filename="dashboard_outcomes.png"
            )
        
        if 'phase_diagram' in results:
            viz_paths['phase'] = self.phase_diagram(
                results['phase_diagram'],
                x_param=results.get('x_param', 'MU'),
                y_param=results.get('y_param', 'ALPHA'),
                filename="dashboard_phase.png"
            )
        
        # Generate HTML
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>CRUCIBLE Experiment Dashboard</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .viz-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 20px; margin: 20px 0; }}
        .viz-item {{ text-align: center; }}
        .viz-item img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }}
        .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .stat-card {{ background: #ecf0f1; padding: 20px; border-radius: 8px; text-align: center; }}
        .stat-value {{ font-size: 2em; color: #2c3e50; font-weight: bold; }}
        .stat-label {{ color: #7f8c8d; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #3498db; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .timestamp {{ color: #95a5a6; font-size: 0.9em; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 CRUCIBLE Experiment Dashboard</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>Summary Statistics</h2>
        <div class="stats">
            <div class="stat-card">
                <div class="stat-value">{results.get('n_runs', 'N/A')}</div>
                <div class="stat-label">Total Runs</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{results.get('outcome_summary', {}).get('healthy', 'N/A')}</div>
                <div class="stat-label">Healthy Outcomes</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{results.get('outcome_summary', {}).get('monoculture', 'N/A')}</div>
                <div class="stat-label">Monoculture Outcomes</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{results.get('mean_fit', 'N/A')}</div>
                <div class="stat-label">Mean Fit</div>
            </div>
        </div>
        
        <h2>Visualizations</h2>
        <div class="viz-grid">
"""
        
        for viz_name, viz_path in viz_paths.items():
            if viz_path:
                html += f"""
            <div class="viz-item">
                <h3>{viz_name.replace('_', ' ').title()}</h3>
                <img src="{Path(viz_path).name}" alt="{viz_name}">
            </div>
"""
        
        html += """
        </div>
        
        <h2>Detailed Results</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
                <th>Std Dev</th>
                <th>99% CI</th>
            </tr>
"""
        
        if 'metric_stats' in results:
            for metric, stats in results['metric_stats'].items():
                ci = f"[{stats.get('ci_lower', 'N/A'):.4f}, {stats.get('ci_upper', 'N/A'):.4f}]" if isinstance(stats.get('ci_lower'), (int, float)) else 'N/A'
                html += f"""
            <tr>
                <td>{metric}</td>
                <td>{stats.get('mean', 'N/A'):.4f if isinstance(stats.get('mean'), (int, float)) else stats.get('mean', 'N/A')}</td>
                <td>{stats.get('std', 'N/A'):.4f if isinstance(stats.get('std'), (int, float)) else stats.get('std', 'N/A')}</td>
                <td>{ci}</td>
            </tr>
"""
        
        html += """
        </table>
    </div>
</body>
</html>
"""
        
        path = self.output_dir / filename
        with open(path, 'w') as f:
            f.write(html)
        
        return str(path)


def create_visualization(output_dir: str = "data/viz") -> Visualization:
    """Factory function to create Visualization instance."""
    return Visualization(output_dir=output_dir)
