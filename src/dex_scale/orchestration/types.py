"""
Shared types and data structures for orchestration.

This module defines dataclasses and enums used across the orchestration layer.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time


class ProcessStatus(Enum):
    """Execution status of a managed learner or rollout."""
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    FAILED = "failed"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass
class WorkerInfo:
    """Information about a dex worker."""
    pid: int
    hostname: str
    port: int
    gpu: str
    gpu_memory_used: float
    server_address: str
    status: str
    script_dir: str
    queue_size: int
    
    def __repr__(self) -> str:
        return (f"WorkerInfo(pid={self.pid}, port={self.port}, gpu={self.gpu}, "
                f"status={self.status})")


@dataclass
class RolloutAssignment:
    """Placement and execution state of a rollout on a persistent worker."""
    worker_id: int
    assigned_gpu: str
    dex_worker: dict
    script_path: Optional[str] = None
    status: ProcessStatus = ProcessStatus.IDLE
    start_time: Optional[float] = None
    simulation_decision: Optional[str] = None
    reload_revisions: dict[str, str] = field(default_factory=dict)
    dependency_revisions: dict[str, str] = field(default_factory=dict)
    reload_modules: list[str] | None = None  # None inherits the job; explicit replacement list survives recovery
    last_heartbeat: Optional[float] = None
    restart_count: int = 0
    seed: Optional[int] = None
    rollout_idx: int = 0  # Index of this rollout worker (0 to num_rollouts-1)
    task: str = ""  # Task this rollout worker runs
    last_error: Optional[str] = None  # Last error traceback if failed
    idle_since: float | None = None
    submission_uncertain: bool = False
    setup_complete: bool = False
    admitted: bool = False  # Dynamically added; its script identity must survive uncertain submission
    replacement: bool = False
    probation: bool = False  # Replacement stays held until healthy or explicitly removed
    asset_trees: dict[str, str] = field(default_factory=dict)  # trees its rollout add brought

    @property
    def dynamic_invocation(self) -> bool:
        """Operator-created invocations need unique names and the full startup grace."""
        return self.admitted or self.replacement
    
    def __repr__(self) -> str:
        return (f"RolloutAssignment(worker_id={self.worker_id}, gpu={self.assigned_gpu}, "
                f"status={self.status.value}, restarts={self.restart_count})")
    
    def is_stale(self, timeout: float = 60.0) -> bool:
        """Check if this rollout hasn't sent a heartbeat recently."""
        if self.last_heartbeat is None:
            return False
        return (time.time() - self.last_heartbeat) > timeout
    
    def mark_failed(self) -> None:
        """Mark failure; restart_count counts actual retry attempts."""
        self.status = ProcessStatus.FAILED
    
    def can_restart(self, max_restarts: int) -> bool:
        """Check if this rollout can be restarted."""
        return not self.probation and self.restart_count < max_restarts


@dataclass
class LearnerInfo:
    """Information about the learner process."""
    pid: Optional[int] = None
    gpu: str = "cuda:0"
    status: ProcessStatus = ProcessStatus.IDLE
    start_time: Optional[float] = None
    buffer_name: Optional[str] = None
    policy_name: Optional[str] = None
    
    def is_running(self) -> bool:
        """Check if learner is currently running."""
        return self.status == ProcessStatus.RUNNING and self.pid is not None


@dataclass
class OrchestrationStats:
    """Statistics about the orchestration session."""
    total_rollouts: int = 0
    active_rollouts: int = 0
    failed_rollouts: int = 0
    total_restarts: int = 0
    start_time: float = field(default_factory=time.time)
    
    def runtime_seconds(self) -> float:
        """Get total runtime in seconds."""
        return time.time() - self.start_time
    
    def success_rate(self) -> float:
        """Calculate success rate (active / total)."""
        if self.total_rollouts == 0:
            return 0.0
        return self.active_rollouts / self.total_rollouts
    
    def __repr__(self) -> str:
        return (f"OrchestrationStats(total={self.total_rollouts}, "
                f"active={self.active_rollouts}, failed={self.failed_rollouts}, "
                f"runtime={self.runtime_seconds():.1f}s)")

