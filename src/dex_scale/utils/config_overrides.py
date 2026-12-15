"""
Utilities for handling Hydra-style configuration overrides.

This module provides functions to apply command-line configuration overrides
to nested configuration dictionaries, similar to Hydra's override system.
"""

from typing import Any, Dict, List, Optional


def apply_hydra_overrides(
    config: dict,
    overrides: List[str],
    prefix_to_strip: str = None,
    context: str = ""
) -> dict:
    """
    Apply Hydra-style configuration overrides to a nested dictionary.
    
    Args:
        config: Configuration dictionary (modified in-place)
        overrides: List of override strings (e.g., ['params.config.learning_rate=0.0001'])
        prefix_to_strip: Optional prefix to strip from keys (e.g., 'agent.')
        context: Context name for log messages (e.g., 'Learner', 'Rollout')
    
    Returns:
        Modified config dictionary
    
    Example:
        >>> config = {'params': {'config': {'lr': 0.001}}}
        >>> apply_hydra_overrides(config, ['params.config.lr=0.01'], context='Learner')
        [Learner]   Override: params.config.lr = 0.01 (was: 0.001)
    """
    for override in overrides:
        if '=' not in override:
            _log(f"⚠️  Skipping invalid override (no '='): {override}", context)
            continue
        
        # Split into key path and value
        key_path, value_str = override.split('=', 1)
        
        # Strip prefix if specified
        if prefix_to_strip and key_path.startswith(prefix_to_strip):
            key_path = key_path[len(prefix_to_strip):]
        
        keys = key_path.split('.')
        
        # Parse value (try to infer type)
        value = parse_override_value(value_str)
        
        # Navigate to the nested location and set value
        current = config
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        # Set the final value
        final_key = keys[-1]
        old_value = current.get(final_key, '<not set>')
        current[final_key] = value
        
        _log(f"  Override: {key_path} = {value} (was: {old_value})", context)
    
    return config


def parse_override_value(value_str: str) -> Any:
    """
    Parse a string value from Hydra override to the appropriate Python type.
    
    Supports: bool, None, int, float, str, and simple lists.
    
    Args:
        value_str: String value to parse
    
    Returns:
        Parsed value with appropriate type
        
    Examples:
        >>> parse_override_value('true')
        True
        >>> parse_override_value('3.14')
        3.14
        >>> parse_override_value('[1,2,3]')
        [1, 2, 3]
    """
    value_str = value_str.strip()
    
    # Strip surrounding quotes if present (handles both single and double quotes)
    if (value_str.startswith('"') and value_str.endswith('"')) or \
       (value_str.startswith("'") and value_str.endswith("'")):
        value_str = value_str[1:-1]
    
    # Boolean
    if value_str.lower() in ['true', 'false']:
        return value_str.lower() == 'true'
    
    # None/null
    if value_str.lower() in ['none', 'null']:
        return None
    
    # List (simplified - handles simple comma-separated lists)
    if value_str.startswith('[') and value_str.endswith(']'):
        inner = value_str[1:-1].strip()
        if not inner:
            return []
        # Recursively parse elements
        elements = [parse_override_value(x.strip()) for x in inner.split(',')]
        return elements
    
    if value_str.startswith('(') and value_str.endswith(')'):
        inner = value_str[1:-1].strip()
        if not inner:
            return ()
        # Recursively parse elements
        elements = [parse_override_value(x.strip()) for x in inner.split(',')]
        return tuple(elements)
    
    # Number (int or float)
    try:
        if '.' in value_str or 'e' in value_str.lower():
            return float(value_str)
        return int(value_str)
    except ValueError:
        pass
    
    # String (remove quotes if present)
    if (value_str.startswith('"') and value_str.endswith('"')) or \
       (value_str.startswith("'") and value_str.endswith("'")):
        return value_str[1:-1]
    
    # Default to string
    return value_str


def clean_and_apply_overrides(
    config: dict,
    overrides: List[str],
    prefix_to_strip: str = 'agent.',
    context: str = ""
) -> dict:
    """
    Strip a prefix from overrides and apply them to config.
    
    This is useful when the command-line uses 'agent.params.config.X' but
    the config dict is already at the algorithm level with structure {'params': {'config': ...}}.
    
    Args:
        config: Configuration dictionary to modify
        overrides: List of override strings
        prefix_to_strip: Prefix to strip from override keys (default: 'agent.')
        context: Context name for logging
    
    Returns:
        Modified config dictionary
    """
    if not overrides:
        return config
    
    # Strip prefix from overrides
    cleaned_args = []
    for arg in overrides:
        if '=' in arg:
            key, value = arg.split('=', 1)
            if key.startswith(prefix_to_strip):
                key = key[len(prefix_to_strip):]
            cleaned_args.append(f"{key}={value}")
        else:
            cleaned_args.append(arg)
    
    # Apply cleaned overrides
    return apply_hydra_overrides(config, cleaned_args, context=context)


def sync_buffer_config(agent_cfg: dict) -> None:
    """
    Sync buffer_config with main config values after overrides are applied.
    
    This ensures buffer_config.horizon_length matches params.config.horizon_length
    after Hydra overrides have been applied to the main config.
    
    Args:
        agent_cfg: Algorithm configuration dictionary with structure:
            {'params': {'config': {..., 'buffer_config': {...}}}}
    """
    config = agent_cfg.get('params', {}).get('config', {})
    buffer_config = config.get('buffer_config', {})
    
    synced = []
    
    # Sync horizon_length
    if 'horizon_length' in config:
        buffer_config['horizon_length'] = config['horizon_length']
        synced.append(f"horizon_length={config['horizon_length']}")
    
    # Sync num_actors -> max_num_envs
    if 'num_actors' in config:
        buffer_config['max_num_envs'] = config['num_actors']
        synced.append(f"max_num_envs={config['num_actors']}")
    
    return synced


def split_overrides_by_prefix(overrides: List[str], prefixes: List[str] = ['agent.', 'env.']) -> Dict[str, List[str]]:
    """
    Split overrides into groups based on their prefix.
    
    Args:
        overrides: List of override strings (e.g., ['agent.lr=0.01', 'env.use_camera=True'])
        prefixes: List of prefixes to split on (default: ['agent.', 'env.'])
    
    Returns:
        Dictionary mapping prefix to list of overrides with that prefix
        Example: {
            'agent.': ['agent.lr=0.01'],
            'env.': ['env.use_camera=True'],
            '': ['other.param=value']  # No matching prefix
        }
    """
    result = {prefix: [] for prefix in prefixes}
    result[''] = []  # For overrides without a matching prefix
    
    for override in overrides:
        matched = False
        for prefix in prefixes:
            if override.startswith(prefix):
                result[prefix].append(override)
                matched = True
                break
        if not matched:
            result[''].append(override)
    
    return result


def apply_overrides_to_dataclass(config_obj, overrides: List[str], prefix_to_strip: str = '', context: str = '') -> None:
    """
    Apply Hydra-style overrides to a dataclass configuration object.
    
    This is useful for Isaac Lab configs which are dataclasses, not dicts.
    
    Args:
        config_obj: Dataclass config object (e.g., IsaacLab env_cfg)
        overrides: List of override strings
        prefix_to_strip: Prefix to strip from keys (e.g., 'env.')
        context: Context name for logging
    """
    for override in overrides:
        if '=' not in override:
            _log(f"⚠️  Skipping invalid override (no '='): {override}", context)
            continue
        
        key_path, value_str = override.split('=', 1)
        
        # Strip prefix if specified
        if prefix_to_strip and key_path.startswith(prefix_to_strip):
            key_path = key_path[len(prefix_to_strip):]
        
        keys = key_path.split('.')
        value = parse_override_value(value_str)
        
        # Navigate to the nested location (supporting both attributes and dict keys)
        current = config_obj
        for i, key in enumerate(keys[:-1]):
            # Try attribute access first
            if hasattr(current, key):
                current = getattr(current, key)
            # Fall back to dict key access
            elif isinstance(current, dict) and key in current:
                current = current[key]
            else:
                _log(f"⚠️  Config path not found: {'.'.join(keys[:i+1])}", context)
                break
        else:
            # Set the final value (supporting both attributes and dict keys)
            final_key = keys[-1]
            if hasattr(current, final_key):
                old_value = getattr(current, final_key)
                setattr(current, final_key, value)
                _log(f"  Override: {key_path} = {value} (was: {old_value})", context)
            elif isinstance(current, dict) and final_key in current:
                old_value = current[final_key]
                current[final_key] = value
                _log(f"  Override: {key_path} = {value} (was: {old_value})", context)
            else:
                _log(f"⚠️  Attribute not found: {key_path}", context)


def _log(message: str, context: str = "") -> None:
    """Helper to print log messages with optional context."""
    if context:
        print(f"[{context}] {message}")
    else:
        print(message)

