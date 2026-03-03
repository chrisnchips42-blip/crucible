"""CRUCIBLE Plugins Package"""

from .plugin_system import (
    Plugin, AgentPlugin, MetricPlugin, NetworkPlugin,
    ContestPlugin, CalibratorPlugin, PluginManager,
    get_plugin_manager, create_plugin_manager, register_plugin, plugin,
)

__all__ = [
    'Plugin', 'AgentPlugin', 'MetricPlugin', 'NetworkPlugin',
    'ContestPlugin', 'CalibratorPlugin', 'PluginManager',
    'get_plugin_manager', 'create_plugin_manager',  # create_plugin_manager is preferred
    'register_plugin', 'plugin',
]
