"""
CRUCIBLE Faction Template Loader

Loads real-world faction templates from YAML configuration and converts
them to CRUCIBLE Faction objects for simulation.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np

try:
    import yaml
except ImportError:
    raise ImportError("PyYAML is required for faction template loading. "
                      "Install with: pip install pyyaml")


@dataclass
class FactionTemplate:
    """
    Template for creating a faction from real-world actor data.
    
    Attributes:
        name: Internal identifier (e.g., 'united_states')
        display_name: Human-readable name (e.g., 'United States')
        capital: Economic strength (0-100 scale)
        agenda: 3D vector [ECONOMIC, GOVERNANCE, FOREIGN_POLICY]
        identity_strength: Resistance to agenda change (0-1)
        metadata: Additional descriptive fields
    """
    name: str
    display_name: str
    capital: float
    agenda: List[float]
    identity_strength: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_faction_config(self, scale_capital: bool = True) -> Dict[str, Any]:
        """
        Convert template to CRUCIBLE Faction configuration.
        
        Args:
            scale_capital: If True, scale capital to 0-1 range for CRUCIBLE.
                          If False, keep 0-100 scale.
        
        Returns:
            Dictionary suitable for Faction initialization
        """
        capital_value = self.capital / 100.0 if scale_capital else self.capital
        
        # For backward compatibility with single-dimension agenda,
        # use governance dimension as the primary agenda value
        primary_agenda = self.agenda[1] if len(self.agenda) >= 2 else self.agenda[0]
        
        return {
            'id': hash(self.name) % 10000,  # Generate stable ID from name
            'agenda': primary_agenda,
            'capital': capital_value,
            'identity_strength': self.identity_strength,
            'metadata': {
                'template_name': self.name,
                'display_name': self.display_name,
                'agenda_3d': self.agenda,
                **self.metadata
            }
        }


class FactionTemplateLoader:
    """
    Loads and manages faction templates from YAML configuration.
    
    This class provides methods to:
    - Load faction templates from YAML file
    - Convert templates to CRUCIBLE Faction objects
    - Query available templates
    - Get subsets of factions for scenarios
    
    Example:
        >>> loader = FactionTemplateLoader()
        >>> loader.list_available()
        ['united_states', 'china', 'russia', ...]
        >>> factions = loader.get_scenario_factions(['usa', 'china', 'russia'])
        >>> len(factions)
        3
    """
    
    DEFAULT_PATH = Path(__file__).parent / "faction_templates.yaml"
    
    def __init__(self, yaml_path: Optional[Path] = None):
        """
        Initialize the FactionTemplateLoader.
        
        Args:
            yaml_path: Path to faction templates YAML file.
                      If None, uses default path in crucible/data/.
        """
        self.yaml_path = yaml_path or self.DEFAULT_PATH
        self._templates: Dict[str, FactionTemplate] = {}
        self._metadata: Dict[str, Any] = {}
        self._load_templates()
    
    def _load_templates(self) -> None:
        """Load templates from YAML file."""
        if not self.yaml_path.exists():
            raise FileNotFoundError(
                f"Faction templates file not found: {self.yaml_path}. "
                "Ensure crucible/data/faction_templates.yaml exists."
            )
        
        with open(self.yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        if not data or 'factions' not in data:
            raise ValueError(
                "Invalid faction templates format. Expected 'factions' key."
            )
        
        # Load metadata if present
        self._metadata = data.get('metadata', {})
        
        # Parse each faction template
        for name, template_data in data['factions'].items():
            self._templates[name] = FactionTemplate(
                name=name,
                display_name=template_data.get('display_name', name),
                capital=float(template_data.get('capital', 50)),
                agenda=list(template_data.get('agenda', [0.5, 0.5, 0.5])),
                identity_strength=float(template_data.get('identity_strength', 0.5)),
                metadata=template_data.get('metadata', {})
            )
    
    def list_available(self) -> List[str]:
        """
        Return list of all available template names.
        
        Returns:
            List of template name strings
            
        Example:
            >>> loader = FactionTemplateLoader()
            >>> loader.list_available()
            ['united_states', 'china', 'russia', 'european_union', ...]
        """
        return list(self._templates.keys())
    
    def get_template(self, name: str) -> Optional[FactionTemplate]:
        """
        Get a specific faction template by name.
        
        Args:
            name: Template name (case-insensitive)
            
        Returns:
            FactionTemplate if found, None otherwise
            
        Example:
            >>> template = loader.get_template('united_states')
            >>> template.display_name
            'United States'
        """
        # Case-insensitive lookup
        name_lower = name.lower().replace(' ', '_')
        
        # Try exact match first
        if name_lower in self._templates:
            return self._templates[name_lower]
        
        # Try display name match
        for template in self._templates.values():
            if template.display_name.lower() == name.lower():
                return template
        
        # Try partial match
        for template_name, template in self._templates.items():
            if name_lower in template_name or name_lower in template.display_name.lower():
                return template
        
        return None
    
    def get_scenario_factions(self, names: List[str]) -> List[FactionTemplate]:
        """
        Get faction templates for a specific scenario.
        
        Args:
            names: List of faction names to include
            
        Returns:
            List of FactionTemplate objects for specified factions
            
        Raises:
            ValueError: If any faction name is not found
            
        Example:
            >>> factions = loader.get_scenario_factions(
            ...     ['united_states', 'china', 'russia']
            ... )
            >>> len(factions)
            3
        """
        result = []
        missing = []
        
        for name in names:
            template = self.get_template(name)
            if template is None:
                missing.append(name)
            else:
                result.append(template)
        
        if missing:
            raise ValueError(
                f"Faction templates not found: {missing}. "
                f"Available templates: {self.list_available()}"
            )
        
        return result
    
    def create_factions_for_model(self, names: List[str], 
                                   seed: int = 42) -> List[Dict[str, Any]]:
        """
        Create faction configurations ready for CRUCIBLE Model initialization.
        
        Args:
            names: List of faction names to include
            seed: Random seed for any stochastic initialization
            
        Returns:
            List of faction configuration dictionaries
            
        Example:
            >>> configs = loader.create_factions_for_model(
            ...     ['united_states', 'china']
            ... )
            >>> configs[0]['agenda']
            0.85  # Governance dimension
        """
        templates = self.get_scenario_factions(names)
        configs = []
        
        rng = np.random.default_rng(seed)
        
        for i, template in enumerate(templates):
            config = template.to_faction_config(scale_capital=True)
            config['id'] = i  # Sequential IDs for model
            configs.append(config)
        
        return configs
    
    def get_template_metadata(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a specific faction template.
        
        Args:
            name: Template name
            
        Returns:
            Dictionary with metadata fields or None if not found
        """
        template = self.get_template(name)
        if template:
            return {
                'name': template.name,
                'display_name': template.display_name,
                'capital': template.capital,
                'agenda_3d': template.agenda,
                'identity_strength': template.identity_strength,
                **template.metadata
            }
        return None
    
    def get_all_templates(self) -> Dict[str, FactionTemplate]:
        """
        Get all loaded templates.
        
        Returns:
            Dictionary mapping template names to FactionTemplate objects
        """
        return self._templates.copy()
    
    def get_library_metadata(self) -> Dict[str, Any]:
        """
        Get library-level metadata (version, data sources, etc.).
        
        Returns:
            Dictionary with library metadata
        """
        return self._metadata.copy()
    
    def search_templates(self, query: str) -> List[FactionTemplate]:
        """
        Search templates by name or description.
        
        Args:
            query: Search query string
            
        Returns:
            List of matching FactionTemplate objects
        """
        query_lower = query.lower()
        results = []
        
        for template in self._templates.values():
            # Search in name, display name, and description
            searchable = (
                template.name.lower() + ' ' +
                template.display_name.lower() + ' ' +
                template.metadata.get('description', '').lower()
            )
            
            if query_lower in searchable:
                results.append(template)
        
        return results
    
    def filter_by_attribute(self, attribute: str, value: Any) -> List[FactionTemplate]:
        """
        Filter templates by a specific attribute value.
        
        Args:
            attribute: Attribute name (e.g., 'nuclear_weapons')
            value: Value to match
            
        Returns:
            List of matching FactionTemplate objects
            
        Example:
            >>> nuclear_states = loader.filter_by_attribute('nuclear_weapons', True)
            >>> len(nuclear_states)
            6  # USA, China, Russia, India, Israel, North Korea
        """
        results = []
        
        for template in self._templates.values():
            if attribute in template.metadata:
                if template.metadata[attribute] == value:
                    results.append(template)
        
        return results


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def load_faction_templates(yaml_path: Optional[Path] = None) -> FactionTemplateLoader:
    """
    Convenience function to load faction templates.
    
    Args:
        yaml_path: Optional path to YAML file
        
    Returns:
        Loaded FactionTemplateLoader instance
    """
    return FactionTemplateLoader(yaml_path)


def get_faction_config(name: str, yaml_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Get CRUCIBLE configuration for a single faction.
    
    Args:
        name: Faction name
        yaml_path: Optional path to YAML file
        
    Returns:
        Faction configuration dictionary or None
    """
    loader = FactionTemplateLoader(yaml_path)
    template = loader.get_template(name)
    if template:
        return template.to_faction_config()
    return None


def get_scenario_configs(names: List[str], 
                         yaml_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Get CRUCIBLE configurations for a scenario's factions.
    
    Args:
        names: List of faction names
        yaml_path: Optional path to YAML file
        
    Returns:
        List of faction configuration dictionaries
    """
    loader = FactionTemplateLoader(yaml_path)
    return loader.create_factions_for_model(names)
