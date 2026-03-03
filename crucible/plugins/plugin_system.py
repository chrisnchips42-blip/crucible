"""
CRUCIBLE Plugin System

Automatic discovery and loading of plugins for:
- Custom agents
- Custom metrics
- Custom contest rules
- Custom network generators
- Data calibrators
"""

import importlib
import pkgutil
import inspect
from pathlib import Path
from typing import Dict, List, Any, Optional, Type
from abc import ABC, abstractmethod
import json


class Plugin(ABC):
    """Base class for all CRUCIBLE plugins."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique plugin name."""
        pass
    
    @property
    def version(self) -> str:
        return "1.0.0"
    
    @property
    def description(self) -> str:
        return ""
    
    @abstractmethod
    def activate(self) -> None:
        """Called when plugin is loaded."""
        pass
    
    def deactivate(self) -> None:
        """Called when plugin is unloaded."""
        pass


class AgentPlugin(Plugin):
    """Plugin for custom agent/faction types."""
    
    @abstractmethod
    def get_agent_class(self) -> Type:
        """Return the agent class."""
        pass
    
    @property
    def agent_config(self) -> Dict[str, Any]:
        """Default configuration for this agent type."""
        return {}


class MetricPlugin(Plugin):
    """Plugin for custom metrics."""
    
    @abstractmethod
    def compute(self, model: Any) -> float:
        """Compute metric value from model state."""
        pass
    
    @property
    def metric_name(self) -> str:
        return self.name


class NetworkPlugin(Plugin):
    """Plugin for custom network generators."""
    
    @abstractmethod
    def generate(self, n_nodes: int, **kwargs) -> Any:
        """Generate a networkx graph."""
        pass


class ContestPlugin(Plugin):
    """Plugin for custom contest rules."""
    
    @abstractmethod
    def get_contest_class(self) -> Type:
        """Return the contest class."""
        pass


class CalibratorPlugin(Plugin):
    """Plugin for empirical data calibrators."""
    
    @abstractmethod
    def get_target_data(self) -> Dict[str, Any]:
        """Return target empirical data."""
        pass


class PluginManager:
    """
    Manages plugin discovery, loading, and lifecycle.
    
    Auto-discovers plugins from:
    - Built-in plugins/ directory
    - User plugins in ~/.crucible/plugins/
    - Paths specified in CRUCIBLE_PLUGINS env var
    """
    
    def __init__(self, plugin_dirs: List[str] = None):
        self.plugin_dirs = plugin_dirs or []
        self.plugins: Dict[str, Plugin] = {}
        self.plugin_types: Dict[str, List[Plugin]] = {
            'agent': [],
            'metric': [],
            'network': [],
            'contest': [],
            'calibrator': [],
        }
        
        # Add default plugin directories
        self._add_default_dirs()
    
    def _add_default_dirs(self) -> None:
        """Add default plugin directories."""
        # Built-in plugins
        builtin_dir = Path(__file__).parent.parent / 'plugins'
        if builtin_dir.exists():
            self.plugin_dirs.append(str(builtin_dir))
        
        # User plugins
        user_dir = Path.home() / '.crucible' / 'plugins'
        if user_dir.exists():
            self.plugin_dirs.append(str(user_dir))
        
        # Environment variable paths
        import os
        env_paths = os.environ.get('CRUCIBLE_PLUGINS', '')
        if env_paths:
            self.plugin_dirs.extend(env_paths.split(':'))
    
    def discover(self) -> List[str]:
        """
        Discover all available plugins.
        
        Returns list of loaded plugin names.
        """
        loaded = []
        
        for plugin_dir in self.plugin_dirs:
            dir_path = Path(plugin_dir)
            if not dir_path.exists():
                continue
            
            # Find all Python modules in directory
            for module_info in pkgutil.iter_modules([str(dir_path)]):
                module_name = module_info.name
                if module_name.startswith('_'):
                    continue
                
                try:
                    # Load module
                    spec = importlib.util.spec_from_file_location(
                        module_name, 
                        dir_path / f"{module_name}.py"
                    )
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    
                    # Find plugin classes
                    for name, obj in inspect.getmembers(module, inspect.isclass):
                        if issubclass(obj, Plugin) and obj != Plugin:
                            plugin = obj()
                            self.register(plugin)
                            loaded.append(plugin.name)
                
                except Exception as e:
                    print(f"Warning: Failed to load plugin {module_name}: {e}")
        
        return loaded
    
    def register(self, plugin: Plugin) -> None:
        """Register a plugin."""
        self.plugins[plugin.name] = plugin
        
        # Categorize by type
        if isinstance(plugin, AgentPlugin):
            self.plugin_types['agent'].append(plugin)
        elif isinstance(plugin, MetricPlugin):
            self.plugin_types['metric'].append(plugin)
        elif isinstance(plugin, NetworkPlugin):
            self.plugin_types['network'].append(plugin)
        elif isinstance(plugin, ContestPlugin):
            self.plugin_types['contest'].append(plugin)
        elif isinstance(plugin, CalibratorPlugin):
            self.plugin_types['calibrator'].append(plugin)
        
        # Activate
        plugin.activate()
    
    def unregister(self, plugin_name: str) -> None:
        """Unregister a plugin."""
        if plugin_name not in self.plugins:
            return
        
        plugin = self.plugins[plugin_name]
        plugin.deactivate()
        
        del self.plugins[plugin_name]
        
        # Remove from categories
        for plugins in self.plugin_types.values():
            if plugin in plugins:
                plugins.remove(plugin)
    
    def get_plugin(self, name: str) -> Optional[Plugin]:
        """Get a plugin by name."""
        return self.plugins.get(name)
    
    def get_plugins_by_type(self, plugin_type: str) -> List[Plugin]:
        """Get all plugins of a specific type."""
        return self.plugin_types.get(plugin_type, [])
    
    def get_agent(self, name: str) -> Optional[Type]:
        """Get agent class by name."""
        for plugin in self.plugin_types['agent']:
            if plugin.name == name:
                return plugin.get_agent_class()
        return None
    
    def get_metric(self, name: str) -> Optional[MetricPlugin]:
        """Get metric plugin by name."""
        for plugin in self.plugin_types['metric']:
            if plugin.name == name:
                return plugin
        return None
    
    def get_network_generator(self, name: str) -> Optional[NetworkPlugin]:
        """Get network generator plugin by name."""
        for plugin in self.plugin_types['network']:
            if plugin.name == name:
                return plugin
        return None
    
    def list_plugins(self) -> Dict[str, List[Dict]]:
        """List all available plugins with metadata."""
        result = {}
        
        for plugin_type, plugins in self.plugin_types.items():
            result[plugin_type] = [
                {
                    'name': p.name,
                    'version': p.version,
                    'description': p.description,
                }
                for p in plugins
            ]
        
        return result
    
    def save_plugin_config(self, path: str) -> None:
        """Save current plugin configuration."""
        config = {
            'plugin_dirs': self.plugin_dirs,
            'enabled_plugins': list(self.plugins.keys()),
        }
        
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_plugin_config(self, path: str) -> None:
        """Load plugin configuration."""
        with open(path, 'r') as f:
            config = json.load(f)
        
        if 'plugin_dirs' in config:
            self.plugin_dirs.extend(config['plugin_dirs'])
        
        # Re-discover with new paths
        self.discover()


# Module-level plugin manager instance (not a global singleton pattern)
# Prefer passing PluginManager explicitly via dependency injection
_default_plugin_manager: Optional[PluginManager] = None


def get_plugin_manager() -> PluginManager:
    """
    Get or create default plugin manager.
    
    DEPRECATED: Prefer passing PluginManager explicitly via dependency injection.
    This function exists for backward compatibility.
    """
    global _default_plugin_manager
    if _default_plugin_manager is None:
        _default_plugin_manager = PluginManager()
        _default_plugin_manager.discover()
    return _default_plugin_manager


def create_plugin_manager(plugin_dirs: Optional[List[str]] = None) -> PluginManager:
    """
    Create a new PluginManager instance.
    
    Preferred approach for dependency injection.
    
    Args:
        plugin_dirs: Optional list of directories to search for plugins
        
    Returns:
        New PluginManager instance
    """
    manager = PluginManager(plugin_dirs)
    manager.discover()
    return manager


def register_plugin(plugin: Plugin, manager: Optional[PluginManager] = None) -> None:
    """
    Register a plugin.
    
    Args:
        plugin: Plugin instance to register
        manager: Optional PluginManager (uses default if not provided)
    """
    if manager is None:
        manager = get_plugin_manager()
    manager.register(plugin)


# Decorator for easy plugin registration (uses default manager)
def plugin(cls):
    """Decorator to automatically register a plugin class."""
    instance = cls()
    register_plugin(instance)
    return cls
