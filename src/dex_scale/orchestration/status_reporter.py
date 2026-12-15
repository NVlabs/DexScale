"""
Status reporting and statistics for orchestration.

This module provides status printing and statistics tracking for
distributed training orchestration.
"""

import time
from datetime import timedelta
from typing import Dict

from dex_scale.orchestration.types import (
    LearnerInfo,
    OrchestrationStats,
    ProcessStatus,
    RolloutAssignment,
)


class StatusReporter:
    """Reports orchestration status and statistics."""
    
    def __init__(self):
        """Initialize status reporter."""
        self.stats = OrchestrationStats()
        self.last_print_time = 0
        self.print_interval = 30.0  # Print every 30 seconds by default
    
    def update_stats(
        self,
        learner_info: LearnerInfo,
        rollout_assignments: dict[int, RolloutAssignment],
    ) -> None:
        """
        Update internal statistics.
        
        Args:
            learner_info: Current learner information
            rollout_assignments: Dictionary of rollout assignments
        """
        rollout_assignments = dict(rollout_assignments)
        self.stats.total_rollouts = len(rollout_assignments)
        self.stats.active_rollouts = sum(
            1 for req in rollout_assignments.values()
            if req.status in [ProcessStatus.RUNNING, ProcessStatus.STARTING]
        )
        
        # Count completed rollouts (stopped with 0 restarts = successful completion)
        completed_rollouts = sum(
            1 for req in rollout_assignments.values()
            if req.status == ProcessStatus.STOPPED and req.restart_count == 0
        )
        
        self.stats.failed_rollouts = sum(
            1 for req in rollout_assignments.values()
            if req.status == ProcessStatus.FAILED
        )
        self.stats.total_restarts = sum(
            req.restart_count for req in rollout_assignments.values()
        )
        
        # Store completed count for success rate calculation
        self.stats.completed_rollouts = completed_rollouts
    
    def should_print(self, force: bool = False) -> bool:
        """
        Check if it's time to print status.
        
        Args:
            force: Force printing regardless of interval
        
        Returns:
            True if should print now
        """
        if force:
            return True
        
        current_time = time.time()
        if current_time - self.last_print_time >= self.print_interval:
            return True
        
        return False
    
    def print_status(
        self,
        learner_info: LearnerInfo,
        rollout_assignments: dict[int, RolloutAssignment],
        force: bool = False,
    ) -> None:
        """
        Print current orchestration status.
        
        Args:
            learner_info: Current learner information
            rollout_assignments: Dictionary of rollout assignments
            force: Force printing regardless of interval
        """
        rollout_assignments = dict(rollout_assignments)
        if not self.should_print(force):
            return
        
        self.update_stats(learner_info, rollout_assignments)
        self.last_print_time = time.time()
        
        # Print header
        print("\n" + "=" * 60)
        print("ORCHESTRATION STATUS")
        print("=" * 60)
        
        # Runtime
        runtime = timedelta(seconds=int(self.stats.runtime_seconds()))
        print(f"Runtime: {runtime}")
        
        # Learner status
        self._print_learner_status(learner_info)
        
        # Rollout status
        self._print_rollout_status(rollout_assignments)
        
        # Statistics
        self._print_statistics()
        
        print("=" * 60 + "\n")
    
    def _print_learner_status(self, learner_info: LearnerInfo) -> None:
        """Print learner status section."""
        print(f"\nLearner:")
        print(f"  Status: {learner_info.status.value}")
        print(f"  PID: {learner_info.pid or 'N/A'}")
        print(f"  GPU: {learner_info.gpu}")
        if learner_info.buffer_name:
            print(f"  Buffer: {learner_info.buffer_name}")
        if learner_info.policy_name:
            print(f"  Policy: {learner_info.policy_name}")
    
    def _print_rollout_status(self, rollout_assignments: Dict[int, RolloutAssignment]) -> None:
        """Print rollout status section."""
        if not rollout_assignments:
            print("\nRollouts: None")
            return
        
        print(f"\nRollouts ({len(rollout_assignments)} total):")
        
        # Group by status
        by_status = {}
        for req in rollout_assignments.values():
            status = req.status
            if status not in by_status:
                by_status[status] = []
            by_status[status].append(req)
        
        # Print grouped status
        for status in [ProcessStatus.RUNNING, ProcessStatus.STARTING, ProcessStatus.FAILED, ProcessStatus.STOPPED]:
            if status in by_status:
                count = len(by_status[status])
                print(f"  {status.value.capitalize()}: {count}")
                
                # Show details for failed rollouts
                if status == ProcessStatus.FAILED and count > 0:
                    for req in by_status[status][:5]:  # Show first 5
                        print(f"    - Worker {req.worker_id}: restarts={req.restart_count}")
                    if count > 5:
                        print(f"    ... and {count - 5} more")
    
    def _print_statistics(self) -> None:
        """Print statistics section."""
        print("\nStatistics:")
        print(f"  Total Rollouts: {self.stats.total_rollouts}")
        print(f"  Active: {self.stats.active_rollouts}")
        print(f"  Failed: {self.stats.failed_rollouts}")
        print(f"  Total Restarts: {self.stats.total_restarts}")
        
        if self.stats.total_rollouts > 0:
            success_rate = (self.stats.active_rollouts / self.stats.total_rollouts) * 100
            print(f"  Success Rate: {success_rate:.1f}%")
    
    def print_summary(
        self,
        learner_info: LearnerInfo,
        rollout_assignments: dict[int, RolloutAssignment],
    ) -> None:
        """
        Print final summary at shutdown.
        
        Args:
            learner_info: Current learner information
            rollout_assignments: Dictionary of rollout assignments
        """
        rollout_assignments = dict(rollout_assignments)
        self.update_stats(learner_info, rollout_assignments)
        
        print("\n" + "=" * 60)
        print("ORCHESTRATION SUMMARY")
        print("=" * 60)
        
        runtime = timedelta(seconds=int(self.stats.runtime_seconds()))
        print(f"Total Runtime: {runtime}")
        print(f"Total Rollouts: {self.stats.total_rollouts}")
        print(f"Final Active: {self.stats.active_rollouts}")
        print(f"Total Failed: {self.stats.failed_rollouts}")
        print(f"Total Restarts: {self.stats.total_restarts}")
        
        if self.stats.total_rollouts > 0:
            # Calculate success rate based on completed rollouts, not active ones
            success_rate = (self.stats.completed_rollouts / self.stats.total_rollouts) * 100
            print(f"Final Success Rate: {success_rate:.1f}%")
        
        print("=" * 60 + "\n")
