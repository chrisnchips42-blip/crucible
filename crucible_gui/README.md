# CRUCIBLE GUI - Web Interface

A modern, intuitive web-based GUI for the CRUCIBLE simulation framework.

## Quick Start

### 1. Install Dependencies

```bash
# First, install core CRUCIBLE dependencies
pip install -r ../requirements.txt

# Then install GUI dependencies
pip install -r requirements_gui.txt
```

### 2. Launch the GUI

```bash
# From the crucible_gui directory
streamlit run app.py

# Or from the project root
streamlit run crucible_gui/app.py
```

The GUI will open automatically in your default web browser at `http://localhost:8501`.

## Features

### ⚙️ Configuration Tab
- **Interactive Controls**: Sliders for continuous values, dropdowns for choices, number inputs for integers
- **Political System Presets**: One-click loading of predefined configurations (Singapore, Nordic, Libertarian, etc.)
- **Organized Sections**: Parameters grouped logically (Network, Factions, Economics, Contests, Contagion, Theory)
- **Tooltips**: Help text explaining each parameter

### ▶️ Run Simulation Tab
- **Single Click Execution**: Run simulations with progress indicator
- **Live Results**: See outcomes immediately after completion
- **Interactive Plots**: Time series visualization with Plotly (zoom, hover, pan)
- **Export Options**: Download configuration (YAML), summary (JSON), and snapshots (CSV)
- **Reproducibility**: Display seed and exact configuration used

### 📈 Results Tab
- **Detailed Metrics**: View all simulation metrics
- **Time Series Analysis**: Plot metrics evolution over time
- **Outcome Classification**: Color-coded results (🟢 Healthy, 🟡 Convergence, 🟠 Monoculture, 🔴 Extinction)

### 🔬 Batch Sweep Tab
- **Parameter Sweeps**: Explore parameter space systematically
- **Customizable Ranges**: Set min, max, and step for any parameter
- **Multiple Trials**: Run statistical trials per configuration
- **Visual Analysis**: Automatic plots showing parameter effects
- **Outcome Heatmaps**: See how outcomes change with parameters

## Layout

```
┌─────────────────────────────────────────────────────────────┐
│  🔬 CRUCIBLE                                                 │
│  Competitive Resource Utilization Convergence...             │
├──────────┬──────────────────────────────────────────────────┤
│          │  [Tab Navigation]                                │
│ Sidebar  │  ⚙️ Config  ▶️ Run  📈 Results  🔬 Sweep        │
│          │                                                  │
│ - Preset │  [Configuration Sections]                        │
│   Select │  🌐 Network & Positions ▼                        │
│          │  👥 Factions & Population ▼                      │
│ - Quick  │  💰 Economics ▼                                  │
│   Actions│  ⚔️ Contests ▼                                   │
│          │  🦠 Contagion & Perception ▼                     │
│ - About  │  ⏱️ Simulation Controls ▼                        │
│          │  🎭 Theory System ▼                              │
│ - Status │                                                  │
│          │  [Run Button]                                    │
│          │                                                  │
│          │  [Results Display]                               │
└──────────┴──────────────────────────────────────────────────┘
```

## Parameter Guide

### Key Parameters

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| **ALPHA** | 0-1 | 0.5 | Merit vs capital weighting (0=capital dominates, 1=pure merit) |
| **MU** | 0-1 | 0.0 | Contagion probability (imitation likelihood) |
| **NOISE** | 0-0.5 | 0.0 | Perceptual uncertainty |
| **N_FACTIONS** | 10-500 | 60 | Number of competing factions |
| **N_POSITIONS** | 5-200 | 25 | Number of positions on network |
| **N_TICKS** | 100-100000 | 10000 | Simulation duration |

### Political System Presets

| Preset | Description | Key Features |
|--------|-------------|--------------|
| **Singapore** | Hybrid meritocracy | High ALPHA (0.8), low MU (0.15), stable |
| **Pure Merit** | Baseline | ALPHA=1.0, MU=0.0 |
| **Nordic** | Social democracy | Balanced (0.6), efficient, safety net |
| **Libertarian** | Laissez-faire | Low ALPHA (0.2), minimal state |
| **Authoritarian** | Totalitarian | High MU (0.8), controlled |
| **Technocracy** | Expert rule | Very high ALPHA (0.95) |
| **Plutocracy** | Rule by wealth | Very low ALPHA (0.05) |
| **Meritocratic Democracy** | Recommended | High ALPHA (0.75), low MU (0.15) |

## Usage Examples

### Run a Single Simulation

1. Go to **⚙️ Configuration** tab
2. Select a preset or adjust parameters manually
3. Go to **▶️ Run Simulation** tab
4. Click "🚀 Run Simulation"
5. View results and export data

### Run a Parameter Sweep

1. Go to **🔬 Batch Sweep** tab
2. Select parameter to sweep (e.g., ALPHA)
3. Set range (e.g., 0.0 to 1.0, step 0.1)
4. Set number of trials (e.g., 5)
5. Click "🚀 Run Parameter Sweep"
6. Analyze results with automatic plots

### Export Configuration

1. After running, go to **▶️ Run Simulation** tab
2. Scroll to "💾 Export Results"
3. Download:
   - Config (YAML) for reproducibility
   - Summary (JSON) for analysis
   - Snapshots (CSV) for time series

## Troubleshooting

### GUI Won't Start

```bash
# Check if Streamlit is installed
pip show streamlit

# Reinstall if needed
pip install --upgrade streamlit

# Try running with explicit port
streamlit run app.py --server.port 8501
```

### Simulation Runs Slowly

- Reduce `N_TICKS` for faster runs
- Reduce `N_FACTIONS` and `N_POSITIONS`
- For sweeps, use fewer trials or coarser steps

### Plots Not Showing

- Ensure plotly is installed: `pip install plotly`
- Try refreshing the browser
- Check browser console for errors

## Technical Details

### Architecture

```
crucible_gui/
├── app.py              # Main Streamlit application
└── requirements_gui.txt # GUI dependencies

crucible/               # Core simulation (imported)
├── config/
├── core/
├── experiments/
└── analysis/
```

### Data Flow

1. **Configuration**: User sets parameters via Streamlit widgets → Session state
2. **Execution**: Config built from session state → Model created → Simulation run
3. **Results**: Model outputs → Stored in session state → Displayed with Plotly
4. **Export**: Results serialized → Downloaded as files

### Reproducibility

- Same seed + same config = identical results
- Export config YAML to share exact setup
- Random seed displayed in results section

## Advanced Usage

### Custom Themes

Edit `~/.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"
```

### Running on Remote Server

```bash
# Run with external access
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

### Embedding in Jupyter

```python
import streamlit as st
from streamlit.testing.v1 import AppTest

# Test the app
at = AppTest.from_file("app.py")
at.run()
```

## Contributing

To add new features:

1. Add new parameters to `crucible/config/config.py`
2. Add corresponding widget in `app.py` Configuration tab
3. Ensure export includes new parameters
4. Update documentation

## License

Same as CRUCIBLE core (MIT License)
