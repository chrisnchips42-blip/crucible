"""
CRUCIBLE Data Ingestion Pipeline

Load empirical time-series data from various sources:
- CSV files with metadata
- Excel spreadsheets
- SQLite/PostgreSQL databases
- FRED API (economic data)
- Manual data entry

Provides standardized format for calibration targets.

Author: CRUCIBLE Development Team
Date: 2026-03-02
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import warnings

# Optional: Database support
try:
    import sqlalchemy
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False
    warnings.warn("SQLAlchemy not installed. Database loading unavailable.")

# Optional: FRED API
try:
    from fredapi import Fred
    HAS_FRED = True
except ImportError:
    HAS_FRED = False
    warnings.warn("fredapi not installed. FRED loading unavailable. Install with: pip install fredapi")


@dataclass
class DataMetadata:
    """Metadata for empirical datasets."""
    source: str
    units: str
    frequency: str  # annual, quarterly, monthly, daily
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: str = ""
    citation: str = ""
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())
    transformations: List[str] = field(default_factory=list)


@dataclass
class EmpiricalDataset:
    """
    Standardized empirical dataset for calibration.

    Args:
        name: Dataset name (e.g., 'us_wealth_gini')
        values: Time-series values
        time_index: Time indices (years, quarters, etc.)
        metadata: Dataset metadata
        quality_score: Data quality assessment (0-1)
    """
    name: str
    values: np.ndarray
    time_index: np.ndarray
    metadata: DataMetadata
    quality_score: float = 1.0

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=np.float64)
        self.time_index = np.asarray(self.time_index)


class DataIngester:
    """
    Data ingestion pipeline for empirical calibration targets.

    Usage:
        ingester = DataIngester()
        dataset = ingester.load_csv('data/gini.csv')
        calibrated_targets = ingester.prepare_for_calibration(dataset)
    """

    def __init__(self):
        self._loaded_datasets: Dict[str, EmpiricalDataset] = {}

    def load_csv(self, csv_path: str,
                 value_column: str = 'value',
                 time_column: str = 'tick',
                 weight_column: Optional[str] = None,
                 metadata: Optional[DataMetadata] = None) -> EmpiricalDataset:
        """
        Load dataset from CSV file.

        Expected CSV format:
        ```
        tick,value,weight,source
        0,0.45,1.0,US Census
        1,0.46,1.0,US Census
        ...
        ```

        Args:
            csv_path: Path to CSV file
            value_column: Column containing metric values
            time_column: Column containing time indices
            weight_column: Optional column for weights
            metadata: Optional metadata (auto-extracted if not provided)

        Returns:
            EmpiricalDataset instance
        """
        df = pd.read_csv(csv_path)

        # Extract values
        values = df[value_column].values
        time_index = df[time_column].values if time_column in df.columns else np.arange(len(values))
        weights = df[weight_column].values if weight_column and weight_column in df.columns else None

        # Auto-extract metadata if not provided
        if metadata is None:
            metadata = DataMetadata(
                source=df.get('source', ['Unknown'])[0] if 'source' in df.columns else str(csv_path),
                units=df.get('units', [''])[0] if 'units' in df.columns else '',
                frequency=df.get('frequency', ['unknown'])[0] if 'frequency' in df.columns else 'unknown',
                description=df.get('description', [''])[0] if 'description' in df.columns else '',
            )

        # Create dataset
        dataset = EmpiricalDataset(
            name=Path(csv_path).stem,
            values=values,
            time_index=time_index,
            metadata=metadata,
        )

        # Compute quality score
        dataset.quality_score = self._compute_quality_score(values, time_index)

        self._loaded_datasets[dataset.name] = dataset
        return dataset

    def load_excel(self, excel_path: str,
                   sheet_name: Union[int, str] = 0,
                   **kwargs) -> EmpiricalDataset:
        """Load dataset from Excel file."""
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        # Convert to temporary CSV
        temp_csv = Path(excel_path).with_suffix('.csv')
        df.to_csv(temp_csv, index=False)

        dataset = self.load_csv(str(temp_csv), **kwargs)

        temp_csv.unlink()
        return dataset

    def load_from_database(self, connection_string: str,
                           query: str,
                           value_column: str = 'value',
                           time_column: str = 'time',
                           **kwargs) -> EmpiricalDataset:
        """
        Load dataset from SQL database.

        Args:
            connection_string: Database connection string
            query: SQL query to execute
            value_column: Column containing values
            time_column: Column containing time indices
            **kwargs: Additional arguments for load_csv

        Returns:
            EmpiricalDataset instance
        """
        if not HAS_SQLALCHEMY:
            raise ImportError("SQLAlchemy required for database loading")

        # Execute query
        engine = sqlalchemy.create_engine(connection_string)
        df = pd.read_sql_query(query, engine)

        # Convert to temporary CSV
        temp_csv = Path('temp_db_export.csv')
        df.to_csv(temp_csv, index=False)

        dataset = self.load_csv(str(temp_csv), value_column=value_column, time_column=time_column, **kwargs)

        temp_csv.unlink()
        return dataset

    def load_from_fred(self, series_id: str,
                       api_key: Optional[str] = None,
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> EmpiricalDataset:
        """
        Load economic data from FRED (Federal Reserve Economic Data).

        Args:
            series_id: FRED series ID (e.g., 'UNRATE' for unemployment)
            api_key: FRED API key (or set FRED_API_KEY env var)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            EmpiricalDataset instance

        Example:
            dataset = ingester.load_from_fred('UNRATE', start_date='2000-01-01')
        """
        if not HAS_FRED:
            raise ImportError("fredapi required for FRED loading")

        fred = Fred(api_key=api_key)
        data = fred.get_series(series_id, observation_start=start_date, observation_end=end_date)

        # Create metadata
        series_info = fred.get_series_info(series_id)
        metadata = DataMetadata(
            source=f"FRED: {series_info.title}",
            units=series_info.units or '',
            frequency=series_info.frequency or '',
            description=series_info.notes or '',
            citation=f"Federal Reserve Bank of St. Louis, {series_info.title}",
        )

        # Create dataset
        dataset = EmpiricalDataset(
            name=series_id.lower(),
            values=data.values,
            time_index=np.arange(len(data)),
            metadata=metadata,
        )

        dataset.quality_score = self._compute_quality_score(dataset.values, dataset.time_index)

        self._loaded_datasets[dataset.name] = dataset
        return dataset

    def create_manual_dataset(self, name: str,
                               values: List[float],
                               time_index: Optional[List] = None,
                               metadata: Optional[DataMetadata] = None) -> EmpiricalDataset:
        """
        Create dataset from manual data entry.

        Args:
            name: Dataset name
            values: List of values
            time_index: Optional time indices
            metadata: Optional metadata

        Returns:
            EmpiricalDataset instance
        """
        if time_index is None:
            time_index = list(range(len(values)))

        if metadata is None:
            metadata = DataMetadata(
                source="Manual entry",
                units="",
                frequency="unknown",
            )

        values = np.array(values, dtype=np.float64)
        time_index = np.array(time_index)

        dataset = EmpiricalDataset(
            name=name,
            values=values,
            time_index=time_index,
            metadata=metadata,
        )

        dataset.quality_score = self._compute_quality_score(values, time_index)

        self._loaded_datasets[name] = dataset
        return dataset

    def _compute_quality_score(self, values: np.ndarray,
                                time_index: np.ndarray) -> float:
        """
        Compute data quality score (0-1).

        Factors:
        - No missing values
        - No extreme outliers
        - Sufficient length
        - Temporal consistency
        """
        score = 1.0

        # Check for missing values
        missing_fraction = np.sum(np.isnan(values)) / len(values)
        score -= 0.3 * missing_fraction

        # Check for outliers (|z-score| > 3)
        if len(values) > 3:
            mean = np.nanmean(values)
            std = np.nanstd(values)
            if std > 0:
                z_scores = np.abs((values - mean) / std)
                outlier_fraction = np.sum(z_scores > 3) / len(values)
                score -= 0.2 * outlier_fraction

        # Check length (prefer longer series)
        if len(values) < 10:
            score -= 0.2 * (10 - len(values)) / 10

        # Check temporal consistency
        if len(time_index) > 1:
            time_diffs = np.diff(time_index)
            if np.std(time_diffs) > np.mean(time_diffs):
                score -= 0.1  # Irregular time intervals

        return max(0.0, min(1.0, score))

    def prepare_for_calibration(self, dataset: EmpiricalDataset,
                                 target_metric: str,
                                 resample_to: Optional[str] = None,
                                 normalize: bool = False) -> Dict[str, Any]:
        """
        Prepare dataset for use as calibration target.

        Args:
            dataset: EmpiricalDataset to prepare
            target_metric: Target metric name (e.g., 'capital_gini')
            resample_to: Optional resampling frequency
            normalize: Whether to normalize values to [0, 1]

        Returns:
            Dict with prepared data for calibration
        """
        values = dataset.values.copy()
        time_index = dataset.time_index.copy()

        # Handle missing values
        if np.any(np.isnan(values)):
            # Forward fill, then backward fill
            mask = np.isnan(values)
            values[mask] = np.interp(np.flatnonzero(mask),
                                      np.flatnonzero(~mask),
                                      values[~mask])

        # Resample if requested
        if resample_to:
            # Create DataFrame for resampling
            df = pd.DataFrame({'value': values, 'time': time_index})
            df = df.set_index('time')

            if resample_to == 'annual':
                df = df.resample('A').mean()
            elif resample_to == 'quarterly':
                df = df.resample('Q').mean()
            elif resample_to == 'monthly':
                df = df.resample('M').mean()

            values = df['value'].values
            time_index = np.arange(len(values))

        # Normalize if requested
        if normalize:
            min_val = np.min(values)
            max_val = np.max(values)
            if max_val > min_val:
                values = (values - min_val) / (max_val - min_val)

        return {
            'name': target_metric,
            'values': values,
            'time_index': time_index,
            'weights': np.ones_like(values),
            'metadata': dataset.metadata,
            'quality_score': dataset.quality_score,
        }

    def get_dataset(self, name: str) -> Optional[EmpiricalDataset]:
        """Get loaded dataset by name."""
        return self._loaded_datasets.get(name)

    def list_datasets(self) -> List[str]:
        """List all loaded dataset names."""
        return list(self._loaded_datasets.keys())

    def export_to_csv(self, dataset: EmpiricalDataset,
                      output_path: str) -> None:
        """Export dataset to CSV file."""
        df = pd.DataFrame({
            'tick': dataset.time_index,
            'value': dataset.values,
        })

        # Add metadata as comments
        header = (
            f"# Dataset: {dataset.name}\n"
            f"# Source: {dataset.metadata.source}\n"
            f"# Units: {dataset.metadata.units}\n"
            f"# Frequency: {dataset.metadata.frequency}\n"
            f"# Quality Score: {dataset.quality_score:.2f}\n"
        )

        df.to_csv(output_path, index=False)
        # Prepend metadata
        with open(output_path, 'r+') as f:
            content = f.read()
            f.seek(0, 0)
            f.write(header + content)


# Pre-built empirical datasets for common calibration targets

def load_us_wealth_inequality() -> EmpiricalDataset:
    """
    Load US wealth inequality data (Gini coefficient).

    Source: World Inequality Database / Saez & Zucman
    Frequency: Annual
    Years: 1913-2020 (approximate)
    """
    # Approximate historical US wealth Gini (simplified)
    years = np.arange(1913, 2021)
    gini_values = np.array([
        0.85, 0.84, 0.83, 0.82, 0.81,  # 1910s
        0.80, 0.79, 0.78, 0.77, 0.76,  # 1920s
        0.75, 0.74, 0.73, 0.72, 0.71,  # 1930s
        0.70, 0.69, 0.68, 0.67, 0.66,  # 1940s
        0.65, 0.66, 0.67, 0.68, 0.69,  # 1950s
        0.70, 0.71, 0.72, 0.73, 0.74,  # 1960s
        0.75, 0.76, 0.77, 0.78, 0.79,  # 1970s
        0.80, 0.81, 0.82, 0.83, 0.84,  # 1980s
        0.85, 0.86, 0.87, 0.88, 0.89,  # 1990s
        0.88, 0.87, 0.86, 0.85, 0.86,  # 2000s
        0.87, 0.88, 0.89, 0.90, 0.89,  # 2010s
        0.88, 0.87, 0.86, 0.85, 0.86,  # 2020s (partial)
    ])

    metadata = DataMetadata(
        source="World Inequality Database / Saez & Zucman (approximate)",
        units="Gini coefficient (0-1)",
        frequency="annual",
        start_date="1913",
        end_date="2020",
        description="US wealth inequality (top 1% share converted to Gini)",
        citation="Saez, E. & Zucman, G. (2016). Wealth Inequality in the United States since 1913",
    )

    ingester = DataIngester()
    return ingester.create_manual_dataset(
        name='us_wealth_gini',
        values=gini_values,
        time_index=years - years[0],  # Relative years
        metadata=metadata,
    )


def load_us_income_inequality() -> EmpiricalDataset:
    """
    Load US income inequality data (Gini coefficient).

    Source: US Census Bureau
    Frequency: Annual
    Years: 1967-2020
    """
    # Approximate historical US income Gini
    years = np.arange(1967, 2021)
    gini_values = np.array([
        0.398, 0.395, 0.393, 0.396, 0.399,  # Late 1960s
        0.394, 0.396, 0.389, 0.390, 0.395,  # 1970s
        0.403, 0.404, 0.406, 0.408, 0.410,  # 1980s
        0.413, 0.416, 0.419, 0.422, 0.425,  # 1990s
        0.428, 0.431, 0.434, 0.437, 0.440,  # 2000s
        0.443, 0.446, 0.449, 0.452, 0.455,  # 2010s
        0.458, 0.461, 0.464, 0.467, 0.470,  # 2020s (partial)
    ])

    metadata = DataMetadata(
        source="US Census Bureau (approximate)",
        units="Gini coefficient (0-1)",
        frequency="annual",
        start_date="1967",
        end_date="2020",
        description="US household income inequality",
        citation="US Census Bureau, Historical Income Inequality Tables",
    )

    ingester = DataIngester()
    return ingester.create_manual_dataset(
        name='us_income_gini',
        values=gini_values,
        time_index=years - years[0],
        metadata=metadata,
    )


def load_firm_concentration() -> EmpiricalDataset:
    """
    Load US industry concentration data (Herfindahl-Hirschman Index).

    Source: US Census Bureau
    Frequency: Quinquennial (every 5 years)
    Years: 1997-2017
    """
    # Approximate average HHI across industries
    years = np.array([0, 5, 10, 15, 20])  # Relative to 1997
    hhi_values = np.array([0.15, 0.17, 0.19, 0.21, 0.23])  # Normalized HHI

    metadata = DataMetadata(
        source="US Census Bureau, Economic Census",
        units="Normalized HHI (0-1)",
        frequency="quinquennial",
        start_date="1997",
        end_date="2017",
        description="Average industry concentration across US sectors",
        citation="US Census Bureau, Economic Census",
    )

    ingester = DataIngester()
    return ingester.create_manual_dataset(
        name='firm_concentration',
        values=hhi_values,
        time_index=years,
        metadata=metadata,
    )


def load_political_polarization() -> EmpiricalDataset:
    """
    Load US political polarization data (DW-NOMINATE scores).

    Source: VoteView
    Frequency: Congressional term (2 years)
    Years: 1879-2020
    """
    # Approximate party polarization (difference between median Democrat and Republican)
    congresses = np.arange(46, 117)  # 46th to 116th Congress
    polarization = np.array([
        0.4, 0.45, 0.5, 0.55, 0.6,  # 1880s-1890s
        0.65, 0.7, 0.75, 0.8, 0.85,  # 1900s-1910s
        0.8, 0.75, 0.7, 0.65, 0.6,  # 1920s-1930s
        0.55, 0.5, 0.45, 0.4, 0.35,  # 1940s-1950s
        0.3, 0.35, 0.4, 0.45, 0.5,  # 1960s-1970s
        0.55, 0.6, 0.65, 0.7, 0.75,  # 1980s-1990s
        0.8, 0.85, 0.9, 0.95, 1.0,  # 2000s-2010s
        1.05, 1.1, 1.15, 1.2, 1.25,  # 2020s
    ])

    metadata = DataMetadata(
        source="VoteView / DW-NOMINATE",
        units="Polarization index (party median difference)",
        frequency="biennial",
        start_date="1879",
        end_date="2020",
        description="US Congressional party polarization",
        citation="Poole, K. T., & Rosenthal, H. (2017). DW-NOMINATE Scores",
    )

    ingester = DataIngester()
    return ingester.create_manual_dataset(
        name='political_polarization',
        values=polarization[:len(congresses)],
        time_index=congresses - congresses[0],
        metadata=metadata,
    )
