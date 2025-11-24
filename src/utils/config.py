"""Configuration management utilities."""

import toml
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from TOML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        content = f.read()
        # Replace 'null' with empty string for TOML compatibility
        # TOML doesn't support null, so we'll handle it as empty string
        content = content.replace(' = null', ' = ""')
        content = content.replace('= null', '= ""')
        return toml.loads(content)


def save_config(config: Dict[str, Any], config_path: str):
    """Save configuration to TOML file."""
    with open(config_path, 'w') as f:
        toml.dump(config, f)


