"""
CRUCIBLE Professional Export Module

Export simulation results to professional formats:
- JSON (full data)
- CSV (tabular data)
- Parquet (efficient columnar storage)
- LaTeX tables (publication-ready)
- HTML reports (dashboards)
"""

import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np


class ExportManager:
    """
    Professional export manager for CRUCIBLE results.
    
    Supports multiple output formats for different user needs:
    - Finance/Corporate: JSON, CSV (Excel-compatible)
    - Research: Parquet, LaTeX tables
    - Media/Journalism: HTML dashboards, summary reports
    - Game Design: JSON configs
    """
    
    def __init__(self, output_dir: str = "data/exports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_all(
        self,
        results: Dict[str, Any],
        config: Dict[str, Any],
        snapshots: List[Dict],
        factions: List[Dict],
        prefix: str = "export"
    ) -> Dict[str, Path]:
        """
        Export all data in all formats.
        
        Args:
            results: Summary results dict
            config: Configuration dict
            snapshots: Time-series snapshots
            factions: Final faction states
            prefix: Filename prefix
            
        Returns:
            Dict mapping format to output path
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{prefix}_{timestamp}"
        
        outputs = {}
        
        # Export JSON (full data)
        outputs['json'] = self.export_json(
            results, config, snapshots, factions,
            self.output_dir / f"{base_name}.json"
        )
        
        # Export CSV (tabular)
        outputs['csv_summary'] = self.export_csv_summary(
            results, snapshots,
            self.output_dir / f"{base_name}_summary.csv"
        )
        outputs['csv_factions'] = self.export_csv_factions(
            factions,
            self.output_dir / f"{base_name}_factions.csv"
        )
        
        # Export Parquet (if pandas available)
        try:
            outputs['parquet'] = self.export_parquet(
                snapshots, factions,
                self.output_dir / f"{base_name}"
            )
        except ImportError:
            pass  # pandas not available
        
        # Export LaTeX tables
        outputs['latex'] = self.export_latex_tables(
            results, config,
            self.output_dir / f"{base_name}_tables.tex"
        )
        
        # Export HTML report
        outputs['html'] = self.export_html_report(
            results, config, snapshots,
            self.output_dir / f"{base_name}_report.html"
        )
        
        return outputs
    
    def export_json(
        self,
        results: Dict,
        config: Dict,
        snapshots: List[Dict],
        factions: List[Dict],
        path: Path
    ) -> Path:
        """Export full data as JSON."""
        data = {
            'metadata': {
                'exported_at': datetime.now().isoformat(),
                'format_version': '1.0',
            },
            'config': config,
            'results': results,
            'snapshots': snapshots,
            'factions': factions,
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        return path
    
    def export_csv_summary(
        self,
        results: Dict,
        snapshots: List[Dict],
        path: Path
    ) -> Path:
        """Export time-series as CSV."""
        if not snapshots:
            return path
        
        # Write summary metrics
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            header = ['tick', 'mean_fit', 'mean_capital', 'n_active', 
                     'n_extinct', 'gini', 'agenda_std', 'monoculture_fraction']
            writer.writerow(header)
            
            # Data rows
            for snap in snapshots:
                row = [
                    snap.get('tick', 0),
                    snap.get('mean_fit', 0),
                    snap.get('mean_capital', 0),
                    snap.get('n_active', 0),
                    snap.get('n_extinct', 0),
                    snap.get('gini', 0),
                    snap.get('agenda_std', 0),
                    snap.get('monoculture_fraction', 0),
                ]
                writer.writerow(row)
        
        return path
    
    def export_csv_factions(
        self,
        factions: List[Dict],
        path: Path
    ) -> Path:
        """Export faction data as CSV."""
        if not factions:
            return path
        
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            header = ['id', 'agenda', 'capital', 'position_id', 
                     'is_extinct', 'total_wins', 'total_losses',
                     'social_capital', 'theory', 'sector']
            writer.writerow(header)
            
            # Data rows
            for fac in factions:
                row = [
                    fac.get('id', 0),
                    fac.get('agenda', 0),
                    fac.get('capital', 0),
                    fac.get('position_id', None),
                    fac.get('is_extinct', False),
                    fac.get('total_wins', 0),
                    fac.get('total_losses', 0),
                    fac.get('social_capital', 0),
                    fac.get('theory', 'classical'),
                    fac.get('sector', None),
                ]
                writer.writerow(row)
        
        return path
    
    def export_parquet(
        self,
        snapshots: List[Dict],
        factions: List[Dict],
        base_path: Path
    ) -> Path:
        """Export to Parquet format (requires pandas)."""
        import pandas as pd
        
        # Snapshots parquet
        df_snapshots = pd.DataFrame(snapshots)
        snapshot_path = base_path.with_name(base_path.name + "_snapshots.parquet")
        df_snapshots.to_parquet(snapshot_path, index=False)
        
        # Factions parquet
        df_factions = pd.DataFrame(factions)
        faction_path = base_path.with_name(base_path.name + "_factions.parquet")
        df_factions.to_parquet(faction_path, index=False)
        
        return base_path
    
    def export_latex_tables(
        self,
        results: Dict,
        config: Dict,
        path: Path
    ) -> Path:
        """Export publication-ready LaTeX tables."""
        lines = [
            "% CRUCIBLE Simulation Results",
            f"% Exported: {datetime.now().isoformat()}",
            "",
            "% Table 1: Configuration Parameters",
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{Simulation Configuration}",
            r"\begin{tabular}{@{}ll@{}}",
            r"\toprule",
            r"\textbf{Parameter} & \textbf{Value} \\",
            r"\midrule",
        ]
        
        # Key parameters
        key_params = ['ALPHA', 'MU', 'NOISE', 'N_FACTIONS', 'N_POSITIONS', 
                     'N_TICKS', 'THEORY']
        for param in key_params:
            value = config.get(param, 'N/A')
            lines.append(f"{param} & {value} \\\\")
        
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            "% Table 2: Results Summary",
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{Simulation Results}",
            r"\begin{tabular}{@{}ll@{}}",
            r"\toprule",
            r"\textbf{Metric} & \textbf{Value} \\",
            r"\midrule",
        ])
        
        # Results
        result_metrics = ['outcome', 'final_mean_fit', 'final_gini', 
                         'final_n_active', 'final_n_extinct']
        for metric in result_metrics:
            value = results.get(metric, 'N/A')
            if isinstance(value, float):
                value = f"{value:.4f}"
            lines.append(f"{metric} & {value} \\\\")
        
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])
        
        with open(path, 'w') as f:
            f.write('\n'.join(lines))
        
        return path
    
    def export_html_report(
        self,
        results: Dict,
        config: Dict,
        snapshots: List[Dict],
        path: Path
    ) -> Path:
        """Export HTML dashboard report."""
        # Extract key metrics
        outcome = results.get('outcome', 'Unknown')
        final_fit = results.get('final_mean_fit', 0)
        final_gini = results.get('final_gini', 0)
        n_active = results.get('final_n_active', 0)
        
        # Color coding based on outcome
        outcome_color = {
            'healthy': '#28a745',
            'convergence': '#ffc107',
            'monoculture': '#fd7e14',
            'extinction': '#dc3545',
        }.get(outcome, '#6c757d')
        
        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>CRUCIBLE Simulation Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; }}
        .header {{ background: #f8f9fa; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .metric {{ display: inline-block; margin: 10px 20px 10px 0; padding: 15px 25px; background: #fff; border: 1px solid #dee2e6; border-radius: 8px; }}
        .metric-label {{ font-size: 12px; color: #6c757d; text-transform: uppercase; }}
        .metric-value {{ font-size: 24px; font-weight: bold; margin-top: 5px; }}
        .outcome {{ background: {outcome_color} !important; color: white; }}
        .outcome .metric-label {{ color: rgba(255,255,255,0.8); }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #dee2e6; padding: 12px; text-align: left; }}
        th {{ background: #f8f9fa; }}
        .section {{ margin: 30px 0; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>CRUCIBLE Simulation Report</h1>
        <p>Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
    
    <div class="section">
        <h2>Key Metrics</h2>
        <div class="metric outcome">
            <div class="metric-label">Outcome</div>
            <div class="metric-value">{outcome}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Mean Fit</div>
            <div class="metric-value">{final_fit:.3f}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Gini Coefficient</div>
            <div class="metric-value">{final_gini:.3f}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Active Factions</div>
            <div class="metric-value">{n_active}</div>
        </div>
    </div>
    
    <div class="section">
        <h2>Configuration</h2>
        <table>
            <tr><th>Parameter</th><th>Value</th></tr>
            <tr><td>ALPHA (Merit Weight)</td><td>{config.get('ALPHA', 'N/A')}</td></tr>
            <tr><td>MU (Contagion)</td><td>{config.get('MU', 'N/A')}</td></tr>
            <tr><td>NOISE</td><td>{config.get('NOISE', 'N/A')}</td></tr>
            <tr><td>Theory</td><td>{config.get('THEORY', 'N/A')}</td></tr>
            <tr><td>Heterogeneous Theories</td><td>{config.get('HETEROGENEOUS_THEORIES', False)}</td></tr>
            <tr><td>Sectors Enabled</td><td>{config.get('POSITION_SECTORS_ENABLED', False)}</td></tr>
            <tr><td>Cultural Currents</td><td>{config.get('CULTURAL_CURRENTS_ENABLED', False)}</td></tr>
        </table>
    </div>
    
    <div class="section">
        <h2>Time Series Data</h2>
        <p><em>{len(snapshots)} snapshots recorded</em></p>
        <table>
            <tr>
                <th>Tick</th>
                <th>Mean Fit</th>
                <th>Mean Capital</th>
                <th>Active</th>
                <th>Gini</th>
            </tr>
"""
        
        # Add sample of snapshots (first 10 and last 10)
        sample_snapshots = snapshots[:10] + snapshots[-10:] if len(snapshots) > 20 else snapshots
        for snap in sample_snapshots:
            html += f"""
            <tr>
                <td>{snap.get('tick', 0)}</td>
                <td>{snap.get('mean_fit', 0):.3f}</td>
                <td>{snap.get('mean_capital', 0):.3f}</td>
                <td>{snap.get('n_active', 0)}</td>
                <td>{snap.get('gini', 0):.3f}</td>
            </tr>
"""
        
        html += """
        </table>
    </div>
</body>
</html>
"""
        
        with open(path, 'w') as f:
            f.write(html)
        
        return path


def create_export_manager(output_dir: str = "data/exports") -> ExportManager:
    """Create an export manager instance."""
    return ExportManager(output_dir)
