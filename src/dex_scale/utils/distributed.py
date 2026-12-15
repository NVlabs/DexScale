"""
Utilities for distributed training with torch.distributed and torchrun.

This module provides helper functions to detect and configure distributed
training when launched via torchrun or other distributed frameworks.
"""

import os

DEFAULT_MASTER_PORT = 29500


def is_torchrun_launched() -> bool:
    """
    Check if script was launched via torchrun (elastic training).

    The elastic agent, and only the elastic agent, sets these:
    - TORCHELASTIC_RUN_ID: Unique ID for the torchrun job
    - TORCHELASTIC_RESTART_COUNT: which attempt this is

    LOCAL_RANK / RANK are deliberately NOT part of the test: any launcher can
    set them by hand, and a process that has only those has no elastic agent -
    so no agent store at MASTER_ADDR:MASTER_PORT and no rendezvous for the
    startup barrier to join. This is the single predicate for "am I under
    torchrun"; ``startup_barrier.barrier_enabled`` and ``open_startup_phase``
    call it rather than re-deriving it, which is how they came to disagree.

    Returns:
        True if launched via torchrun, False otherwise
    """
    return (
        'TORCHELASTIC_RUN_ID' in os.environ or
        'TORCHELASTIC_RESTART_COUNT' in os.environ
    )


def get_distributed_config_from_env() -> dict[str, any]:
    """
    Get distributed training configuration from environment variables set by torchrun.
    
    When launched via torchrun, these environment variables are automatically set:
    - RANK: Global rank of this process across all nodes (0-indexed)
    - LOCAL_RANK: Local rank on this node (0-indexed)
    - WORLD_SIZE: Total number of processes across all nodes
    - MASTER_ADDR: Address of rank 0 (rendezvous endpoint)
    - MASTER_PORT: Port for communication
    - GROUP_RANK: Rank of this node (node ID)
    - LOCAL_WORLD_SIZE: Number of processes on this node
    
    Returns:
        Dictionary with distributed training configuration:
        {
            'distributed': True,
            'rank': int,              # Global rank
            'local_rank': int,        # Local rank on this node
            'world_size': int,        # Total processes
            'master_addr': str,       # Master node address
            'master_port': int,       # Master node port
            'group_rank': int,        # Node ID
            'local_world_size': int,  # Processes per node
        }
    """
    return {
        'distributed': True,
        'rank': int(os.environ.get('RANK', 0)),
        'local_rank': int(os.environ.get('LOCAL_RANK', 0)),
        'world_size': int(os.environ.get('WORLD_SIZE', 1)),
        'master_addr': os.environ.get('MASTER_ADDR', 'localhost'),
        'master_port': int(os.environ.get('MASTER_PORT', DEFAULT_MASTER_PORT)),
        'group_rank': int(os.environ.get('GROUP_RANK', 0)),  # Node ID
        'local_world_size': int(os.environ.get('LOCAL_WORLD_SIZE', 1)),  # Processes per node
    }


def apply_distributed_config_to_args(args, elastic_config: dict) -> None:
    """
    Apply distributed configuration from environment to argparse args.
    
    This is useful when a script is launched via torchrun and needs to
    override command-line arguments with torchrun's elastic configuration.
    
    Args:
        args: Argparse Namespace to modify
        elastic_config: Dict from get_distributed_config_from_env()
    
    Example:
        >>> if is_torchrun_launched():
        >>>     config = get_distributed_config_from_env()
        >>>     apply_distributed_config_to_args(args, config)
    """
    args.distributed = elastic_config['distributed']
    args.rank = elastic_config['rank']
    args.world_size = elastic_config['world_size']
    args.master_addr = elastic_config.get('master_addr', 'localhost')
    args.master_port = elastic_config.get('master_port', 29500)
    args.local_rank = elastic_config['local_rank']


def print_distributed_info(config: dict, context: str = "") -> None:
    """
    Print distributed training configuration info.
    
    Args:
        config: Distributed config dict from get_distributed_config_from_env()
        context: Context name for log messages (e.g., 'Learner')
    """
    prefix = f"[{context}] " if context else ""
    
    print(f"{prefix}Distributed training configuration:")
    print(f"{prefix}  Rank:            {config['rank']}/{config['world_size']}")
    print(f"{prefix}  Local rank:      {config['local_rank']}/{config['local_world_size']}")
    print(f"{prefix}  Node (group):    {config['group_rank']}")
    print(f"{prefix}  Master endpoint: {config['master_addr']}:{config['master_port']}")


def get_device_for_rank(rank: int, devices_per_node: int | None = None) -> str:
    """
    Get the appropriate CUDA device string for a given rank.
    
    Args:
        rank: Global or local rank
        devices_per_node: Number of GPUs per node (default: use rank directly)
    
    Returns:
        Device string like 'cuda:0', 'cuda:1', etc.
    """
    if devices_per_node is not None:
        device_id = rank % devices_per_node
    else:
        device_id = rank
    
    return f"cuda:{device_id}"


