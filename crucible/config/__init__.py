"""CRUCIBLE Configuration Package"""

from .config import Config, DEFAULT_CONFIG, new_config, default_config
from .config_new import ImmutableConfig, ConfigBuilder, create_config
from .yaml_loader import load_yaml_config, save_yaml_config, create_example_yaml
from .presets import get_preset, get_experiment_preset, list_presets

__all__ = [
    # Legacy mutable config (backward compatibility)
    'Config',
    'DEFAULT_CONFIG',  # Deprecated: use new_config() instead
    'new_config',
    'default_config',
    
    # New immutable config (preferred)
    'ImmutableConfig',
    'ConfigBuilder',
    'create_config',
    
    # YAML utilities
    'load_yaml_config',
    'save_yaml_config',
    'create_example_yaml',
    
    # Presets
    'get_preset',
    'get_experiment_preset',
    'list_presets',
]
