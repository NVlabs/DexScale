"""
Process management utilities for DexScaleServer and DexScaleSimWorker.

Provides helpers for:
- Process spawning and termination
- Health checking
- Signal handling
- Process cleanup
"""

import os
import signal
import subprocess
import psutil
import time
from typing import Optional, List
from pathlib import Path


def spawn_process(
    command: List[str],
    env: Optional[dict] = None,
    cwd: Optional[Path] = None,
    **kwargs
) -> subprocess.Popen:
    """
    Spawn a new process with proper setup.
    
    Args:
        command: Command and arguments to execute
        env: Environment variables (None to inherit)
        cwd: Working directory
        **kwargs: Additional arguments to pass to Popen
        
    Returns:
        Popen process object
    """
    # Merge environment if provided
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    
    # Default kwargs for process spawning
    default_kwargs = {
        'start_new_session': True,  # Detach from parent session
        'stdout': subprocess.PIPE,
        'stderr': subprocess.PIPE,
        'env': process_env,
    }
    default_kwargs.update(kwargs)
    
    if cwd:
        default_kwargs['cwd'] = str(cwd)
    
    return subprocess.Popen(command, **default_kwargs)


def terminate_process(
    process: subprocess.Popen,
    timeout: float = 5.0,
    force: bool = True
) -> bool:
    """
    Gracefully terminate a process with fallback to kill.
    
    Args:
        process: Process to terminate
        timeout: Timeout for graceful termination
        force: If True, force kill after timeout
        
    Returns:
        True if process was terminated, False otherwise
    """
    if process.poll() is not None:
        return True  # Already terminated
    
    try:
        # Try graceful termination first (SIGTERM)
        process.terminate()
        
        try:
            process.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            if force:
                # Force kill (SIGKILL)
                process.kill()
                process.wait(timeout=2.0)
                return True
            return False
            
    except Exception as e:
        print(f"Warning: Error terminating process {process.pid}: {e}")
        return False


def terminate_process_tree(
    pid: int,
    timeout: float = 5.0,
    include_parent: bool = True
) -> bool:
    """
    Terminate a process and all its children.
    
    Args:
        pid: Process ID to terminate
        timeout: Timeout for graceful termination
        include_parent: If True, also terminate the parent process
        
    Returns:
        True if all processes were terminated
    """
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        
        # Terminate children first
        for child in children:
            try:
                child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        # Wait for children to terminate
        gone, alive = psutil.wait_procs(children, timeout=timeout)
        
        # Force kill remaining children
        for proc in alive:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        # Terminate parent if requested
        if include_parent:
            try:
                parent.terminate()
                parent.wait(timeout=timeout)
            except psutil.TimeoutExpired:
                parent.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        return True
        
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    except Exception as e:
        print(f"Warning: Error terminating process tree {pid}: {e}")
        return False


def is_process_running(pid: int) -> bool:
    """
    Check if a process is running.
    
    Args:
        pid: Process ID to check
        
    Returns:
        True if process is running, False otherwise
    """
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def get_process_info(pid: int) -> Optional[dict]:
    """
    Get information about a running process.
    
    Args:
        pid: Process ID
        
    Returns:
        Dictionary with process info, or None if process not found
    """
    try:
        process = psutil.Process(pid)
        return {
            'pid': pid,
            'name': process.name(),
            'status': process.status(),
            'cpu_percent': process.cpu_percent(interval=0.1),
            'memory_info': process.memory_info()._asdict(),
            'create_time': process.create_time(),
            'cmdline': process.cmdline(),
        }
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def wait_for_process_start(
    pid: int,
    timeout: float = 10.0,
    check_interval: float = 0.1
) -> bool:
    """
    Wait for a process to start and be running.
    
    Args:
        pid: Process ID to wait for
        timeout: Maximum time to wait
        check_interval: Interval between checks
        
    Returns:
        True if process started, False if timeout
    """
    start_time = time.time()
    while time.time() - start_time < timeout:
        if is_process_running(pid):
            return True
        time.sleep(check_interval)
    return False


def cleanup_defunct_processes():
    """
    Clean up defunct (zombie) child processes.
    
    Reaps any zombie children to prevent resource leaks.
    """
    try:
        while True:
            pid, status = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                break  # No more zombies
    except ChildProcessError:
        pass  # No children to reap


def send_signal_safe(pid: int, sig: signal.Signals) -> bool:
    """
    Safely send a signal to a process.
    
    Args:
        pid: Process ID
        sig: Signal to send
        
    Returns:
        True if signal sent successfully, False otherwise
    """
    try:
        os.kill(pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False

