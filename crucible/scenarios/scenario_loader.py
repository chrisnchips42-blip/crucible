"""
CRUCIBLE Scenario Loader

Loads preset geopolitical scenarios from YAML configuration and
creates ready-to-run CRUCIBLE Model instances.
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np

try:
    import yaml
except ImportError:
    raise ImportError("PyYAML is required for scenario loading. "
                      "Install with: pip install pyyaml")

# Use absolute imports to avoid relative import issues
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from crucible.data.faction_loader import FactionTemplateLoader, FactionTemplate
from crucible.config import ImmutableConfig


@dataclass
class ScenarioConfig:
    """
    Configuration for a geopolitical scenario.
    
    Attributes:
        name: Scenario name
        description: Human-readable description
        version: Scenario version string
        faction_names: List of faction template names to include
        n_ticks: Number of simulation ticks
        special_config: Override parameters for the simulation
        shocks: List of scheduled events
        victory_conditions: Conditions for scenario analysis
        analysis_notes: Notes for interpretation
    """
    name: str
    description: str
    version: str
    faction_names: List[str]
    n_ticks: int
    special_config: Dict[str, Any] = field(default_factory=dict)
    shocks: List[Dict[str, Any]] = field(default_factory=list)
    victory_conditions: List[Dict[str, Any]] = field(default_factory=list)
    analysis_notes: List[str] = field(default_factory=list)


class ScenarioLoader:
    """
    Loads and manages geopolitical scenarios from YAML presets.
    
    This class provides methods to:
    - List available scenarios
    - Load scenario configurations
    - Create configured CRUCIBLE Model instances
    - Get scenario metadata
    
    Example:
        >>> loader = ScenarioLoader()
        >>> loader.list_scenarios()
        ['cold_war_2', 'taiwan_strait', ...]
        >>> model = loader.load('cold_war_2')
        >>> results = model.run()
    """
    
    DEFAULT_PRESETS_DIR = Path(__file__).parent / "presets"
    
    def __init__(self, presets_dir: Optional[Path] = None,
                 faction_loader: Optional[FactionTemplateLoader] = None):
        """
        Initialize the ScenarioLoader.
        
        Args:
            presets_dir: Path to scenario presets directory.
                        If None, uses default path in crucible/scenarios/presets/.
            faction_loader: Optional FactionTemplateLoader instance.
                           If None, creates a new one.
        """
        self.presets_dir = presets_dir or self.DEFAULT_PRESETS_DIR
        self.faction_loader = faction_loader or FactionTemplateLoader()
        self._scenarios: Dict[str, ScenarioConfig] = {}
        self._raw_configs: Dict[str, Dict[str, Any]] = {}
        self._load_all_scenarios()
    
    def _load_all_scenarios(self) -> None:
        """Load all scenario YAML files from presets directory."""
        if not self.presets_dir.exists():
            raise FileNotFoundError(
                f"Scenario presets directory not found: {self.presets_dir}"
            )
        
        yaml_files = list(self.presets_dir.glob("*.yaml")) + \
                     list(self.presets_dir.glob("*.yml"))
        
        for yaml_path in yaml_files:
            scenario_name = yaml_path.stem
            self._load_scenario_file(yaml_path, scenario_name)
    
    def _load_scenario_file(self, yaml_path: Path, name: str) -> None:
        """Load a single scenario YAML file."""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        if not data or 'scenario' not in data:
            raise ValueError(
                f"Invalid scenario format in {yaml_path}. Expected 'scenario' key."
            )
        
        scenario_data = data['scenario']
        self._raw_configs[name] = scenario_data
        
        self._scenarios[name] = ScenarioConfig(
            name=scenario_data.get('name', name),
            description=scenario_data.get('description', ''),
            version=scenario_data.get('version', '1.0'),
            faction_names=scenario_data.get('factions', []),
            n_ticks=scenario_data.get('n_ticks', 1000),
            special_config=scenario_data.get('special_config', {}),
            shocks=scenario_data.get('shocks', []),
            victory_conditions=scenario_data.get('victory_conditions', []),
            analysis_notes=scenario_data.get('analysis_notes', [])
        )
    
    def list_scenarios(self) -> List[Dict[str, str]]:
        """
        Return list of all available scenarios with descriptions.
        
        Returns:
            List of dictionaries with 'name' and 'description' keys
            
        Example:
            >>> loader.list_scenarios()
            [
                {'name': 'cold_war_2', 'description': 'US-led democratic bloc...'},
                {'name': 'taiwan_strait', 'description': 'Regional escalation...'},
            ]
        """
        return [
            {'name': name, 'description': config.description.strip()}
            for name, config in self._scenarios.items()
        ]
    
    def get_scenario_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get full metadata for a specific scenario.
        
        Args:
            name: Scenario name (e.g., 'cold_war_2')
            
        Returns:
            Dictionary with full scenario metadata or None if not found
            
        Example:
            >>> info = loader.get_scenario_info('cold_war_2')
            >>> info['n_ticks']
            5000
            >>> info['factions']
            ['united_states', 'european_union', ...]
        """
        if name not in self._scenarios:
            return None
        
        config = self._scenarios[name]
        raw = self._raw_configs.get(name, {})
        
        return {
            'name': config.name,
            'description': config.description.strip(),
            'version': config.version,
            'factions': config.faction_names,
            'n_ticks': config.n_ticks,
            'special_config': config.special_config,
            'shocks': config.shocks,
            'victory_conditions': config.victory_conditions,
            'analysis_notes': config.analysis_notes,
            'raw_config': raw
        }
    
    def load(self, scenario_name: str, seed: int = 42) -> Any:
        """
        Load a scenario and return a configured Model ready to run.
        
        Args:
            scenario_name: Name of the scenario to load
            seed: Random seed for the simulation
            
        Returns:
            CRUCIBLE Model instance configured for the scenario
            
        Raises:
            ValueError: If scenario not found
            
        Example:
            >>> loader = ScenarioLoader()
            >>> model = loader.load('cold_war_2', seed=42)
            >>> results = model.run()
        """
        if scenario_name not in self._scenarios:
            available = list(self._scenarios.keys())
            raise ValueError(
                f"Scenario '{scenario_name}' not found. "
                f"Available scenarios: {available}"
            )
        
        config = self._scenarios[scenario_name]
        
        # Get faction templates
        faction_templates = self.faction_loader.get_scenario_factions(
            config.faction_names
        )
        
        # Build configuration
        base_config = {
            'N_TICKS': config.n_ticks,
            'RANDOM_SEED': seed,
        }
        
        # Apply special config overrides
        base_config.update(config.special_config)
        
        # Create ImmutableConfig
        immut_cfg = ImmutableConfig(**base_config)

        # Import Model here to avoid circular imports (use absolute import)
        from crucible.core.model import Model

        # Create model with faction configurations
        model = Model(immut_cfg, seed=seed)
        
        # Initialize factions from templates
        self._initialize_factions_from_templates(
            model, faction_templates, seed
        )
        
        return model
    
    def _initialize_factions_from_templates(
        self, model: Any, templates: List[FactionTemplate], seed: int
    ) -> None:
        """
        Initialize model factions from templates.

        Args:
            model: CRUCIBLE Model instance
            templates: List of FactionTemplate objects
            seed: Random seed
        """
        rng = np.random.default_rng(seed)

        # Clear existing factions AND position occupants
        model.factions.clear()
        for position in model.positions.values():
            position._occupants = []  # Clear occupants list

        # Create factions from templates
        for i, template in enumerate(templates):
            faction_config = template.to_faction_config(scale_capital=True)

            # Create faction using model's internal method (use absolute import)
            from crucible.core.entities import Faction

            faction = Faction(
                id=i,
                agenda=faction_config['agenda'],
                capital=faction_config['capital'],
            )
            
            # Store metadata
            faction.metadata = faction_config.get('metadata', {})
            
            # Place on random position
            position_id = rng.choice(list(model.positions.keys()))
            faction.position_id = position_id
            model.positions[position_id].add_occupant(i)
            
            model.factions[i] = faction
    
    def get_scenario_factions(self, scenario_name: str) -> List[FactionTemplate]:
        """
        Get the faction templates for a scenario without loading the model.
        
        Args:
            scenario_name: Name of the scenario
            
        Returns:
            List of FactionTemplate objects
        """
        if scenario_name not in self._scenarios:
            return []
        
        config = self._scenarios[scenario_name]
        return self.faction_loader.get_scenario_factions(config.faction_names)
    
    def get_scenario_config(self, scenario_name: str) -> Optional[ImmutableConfig]:
        """
        Get the ImmutableConfig for a scenario without loading the model.
        
        Args:
            scenario_name: Name of the scenario
            
        Returns:
            ImmutableConfig instance or None
        """
        if scenario_name not in self._scenarios:
            return None
        
        config = self._scenarios[scenario_name]
        
        base_config = {
            'N_TICKS': config.n_ticks,
            'RANDOM_SEED': 42,
        }
        base_config.update(config.special_config)
        
        return ImmutableConfig(**base_config)
    
    def create_custom_scenario(
        self,
        name: str,
        factions: List[str],
        n_ticks: int = 1000,
        special_config: Optional[Dict[str, Any]] = None,
        shocks: Optional[List[Dict[str, Any]]] = None,
    ) -> ScenarioConfig:
        """
        Create a custom scenario programmatically.
        
        Args:
            name: Scenario name
            factions: List of faction template names
            n_ticks: Number of simulation ticks
            special_config: Optional configuration overrides
            shocks: Optional list of shock events
            
        Returns:
            ScenarioConfig object (not saved to disk)
        """
        # Validate factions exist
        self.faction_loader.get_scenario_factions(factions)
        
        return ScenarioConfig(
            name=name,
            description=f"Custom scenario: {name}",
            version="custom",
            faction_names=factions,
            n_ticks=n_ticks,
            special_config=special_config or {},
            shocks=shocks or [],
        )
    
    def search_scenarios(self, query: str) -> List[Dict[str, str]]:
        """
        Search scenarios by name or description.
        
        Args:
            query: Search query string
            
        Returns:
            List of matching scenario dictionaries
        """
        query_lower = query.lower()
        results = []
        
        for name, config in self._scenarios.items():
            searchable = f"{name} {config.name} {config.description}".lower()
            if query_lower in searchable:
                results.append({
                    'name': name,
                    'description': config.description.strip()
                })
        
        return results


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def load_scenario(scenario_name: str, seed: int = 42) -> Any:
    """
    Convenience function to load a scenario and return configured Model.
    
    Args:
        scenario_name: Name of the scenario
        seed: Random seed
        
    Returns:
        CRUCIBLE Model instance
    """
    loader = ScenarioLoader()
    return loader.load(scenario_name, seed)


def list_available_scenarios() -> List[Dict[str, str]]:
    """
    Convenience function to list all available scenarios.
    
    Returns:
        List of scenario dictionaries
    """
    loader = ScenarioLoader()
    return loader.list_scenarios()


def get_scenario_details(scenario_name: str) -> Optional[Dict[str, Any]]:
    """
    Convenience function to get scenario metadata.
    
    Args:
        scenario_name: Name of the scenario
        
    Returns:
        Dictionary with scenario metadata
    """
    loader = ScenarioLoader()
    return loader.get_scenario_info(scenario_name)
