"""
Shared memory utilities for inter-process communication.

Provides high-performance cross-process synchronization primitives:
- SharedMemoryLock: POSIX semaphore-based lock (~0.5 μs, 4x faster than file locks)
- Direct memory mapping utilities for rollout processes
- Atomic operations for shared counters
"""

import mmap
import os
import time
from typing import Optional


class SharedMemoryLock:
    """
    POSIX named semaphore-based lock for cross-process synchronization.
    
    Uses POSIX named semaphores which are:
    - Kernel-based (very fast, ~0.1-0.5 μs)
    - Cross-process (work between unrelated processes)
    - No TCP overhead (unlike multiprocessing.Manager)
    - No file I/O (unlike file locks)
    
    Named semaphores persist in kernel until explicitly unlinked.
    
    Usage:
        # Owner process
        lock = SharedMemoryLock('buffer_lock', create=True)
        
        # Non-owner process
        lock = SharedMemoryLock('buffer_lock', create=False)
        
        # Use like any lock
        lock.acquire()
        try:
            # critical section
        finally:
            lock.release()
        
        # Or as context manager
        with lock:
            # critical section
            pass
    """
    
    def __init__(self, name: str, create: bool = False):
        """
        Initialize POSIX named semaphore lock.
        
        Args:
            name: Unique name for this lock (will be prefixed with /)
            create: True if owner (creates semaphore), False if attaching
        """
        import posix_ipc
        
        self.name = f"/{name}"  # POSIX semaphores need leading /
        self.create = create
        
        if create:
            # Create semaphore with initial value 1 (unlocked)
            # O_CREX ensures exclusive creation (fails if exists)
            try:
                self._sem = posix_ipc.Semaphore(
                    self.name,
                    flags=posix_ipc.O_CREAT | posix_ipc.O_EXCL,
                    initial_value=1
                )
            except posix_ipc.ExistentialError:
                # Semaphore already exists from previous run, unlink and recreate
                try:
                    posix_ipc.unlink_semaphore(self.name)
                except:
                    pass
                self._sem = posix_ipc.Semaphore(
                    self.name,
                    flags=posix_ipc.O_CREAT,
                    initial_value=1
                )
        else:
            # Open existing semaphore
            # Wait briefly if not ready yet
            for i in range(30):
                try:
                    self._sem = posix_ipc.Semaphore(self.name)
                    break
                except posix_ipc.ExistentialError:
                    if i < 29:
                        time.sleep(0.1)
                    else:
                        raise RuntimeError(
                            f"Semaphore '{self.name}' not found. "
                            f"Make sure the owner process created it first."
                        )
    
    def acquire(self, block: bool = True, timeout: Optional[float] = None):
        """
        Acquire the lock.
        
        Args:
            block: If True, block until lock is acquired. If False, return immediately.
            timeout: Max seconds to wait if blocking (None = wait forever)
        
        Returns:
            True if lock was acquired, False if non-blocking and lock was busy
        
        Raises:
            posix_ipc.BusyError: If timeout exceeded
        """
        import posix_ipc
        
        if not block:
            # Non-blocking acquire
            try:
                self._sem.acquire(timeout=0)
                return True
            except posix_ipc.BusyError:
                return False
        elif timeout is not None:
            # Blocking with timeout
            try:
                self._sem.acquire(timeout=timeout)
                return True
            except posix_ipc.BusyError:
                return False
        else:
            # Blocking indefinitely
            self._sem.acquire()
            return True
    
    def release(self):
        """Release the lock."""
        self._sem.release()
    
    def __enter__(self):
        """Context manager entry."""
        self.acquire()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False
    
    def unlink(self):
        """
        Clean up semaphore (only call from owner process).
        
        This removes the semaphore from the kernel. Should only be called
        by the process that created it (create=True).
        """
        if self.create:
            try:
                import posix_ipc
                posix_ipc.unlink_semaphore(self.name)
            except:
                pass


class DirectMemoryMapper:
    """
    Direct memory mapping utility for rollout processes.
    
    Bypasses Python's SharedMemory to avoid cleanup issues in non-owner processes.
    Uses direct mmap on /dev/shm for zero-overhead attachment.
    """
    
    @staticmethod
    def attach(name: str, size: int) -> mmap.mmap:
        """
        Attach to existing shared memory segment via direct mmap.
        
        Args:
            name: Shared memory segment name
            size: Size of the segment in bytes
        
        Returns:
            mmap object for the shared memory
        
        Raises:
            FileNotFoundError: If shared memory segment doesn't exist
            RuntimeError: If mmap fails
        """
        shm_path = f"/dev/shm/{name}"
        
        try:
            # Open file descriptor (read/write)
            fd = os.open(shm_path, os.O_RDWR)
            
            # Create mmap directly without using SharedMemory class
            # CRITICAL: Use MAP_SHARED to ensure writes propagate between processes
            memory = mmap.mmap(
                fd, size,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE
            )
            
            # Close fd (mmap keeps working)
            os.close(fd)
            
            return memory
        
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Shared memory '{name}' not found at {shm_path}\n"
                f"Make sure the owner process has created it first."
            ) from None
        except Exception as e:
            raise RuntimeError(
                f"Failed to attach to shared memory '{name}': {e}\n"
                f"Path: {shm_path}"
            ) from e
    
    @staticmethod
    def create_fake_shm_wrapper(name: str, buf: mmap.mmap):
        """
        Create a fake SharedMemory-like wrapper for API compatibility.
        
        This allows code using SharedMemory API to work with direct mmap,
        but prevents accidental unlink by rollout processes.
        
        Args:
            name: Shared memory name
            buf: mmap buffer
        
        Returns:
            Object with SharedMemory-like interface but no unlink functionality
        """
        class DirectMemory:
            def __init__(self, name, buf):
                self.name = name
                self.buf = buf
                self._unlink = False  # Never unlink!
            
            def close(self):
                """Close the mmap (safe operation)"""
                pass  # Handled externally
            
            def unlink(self):
                """Never actually unlink - this is a non-owner process"""
                pass
        
        return DirectMemory(name, buf)

