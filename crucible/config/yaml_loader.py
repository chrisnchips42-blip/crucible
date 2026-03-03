"""
YAML Configuration Loader for CRUCIBLE
"""

import yaml
from pathlib import Path
from .config import Config


def load_yaml_config(path: str) -> Config:
    """Load configuration from YAML file."""
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    return Config.from_dict(data)


def save_yaml_config(config: Config, path: str) -> None:
    """Save configuration to YAML file."""
    with open(path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)


def create_example_yaml(path: str = "config.yaml.example") -> None:
    """Create an example YAML configuration file."""
    config = Config()
    save_yaml_config(config, path)


if __name__ == "__main__":
    create_example_yaml()
    print(f"Created example configuration file: config.yaml.example")
