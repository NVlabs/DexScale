"""
Performance Profiler for Disaggregated RL Workflow.

Tracks timing for:
1. Collection (including buffer writes)
2. Training
3. Policy sharing (save/load)
4. Data transfer
"""

import time
from typing import Dict, Optional
from collections import defaultdict
import threading


class WorkflowProfiler:
    """Thread-safe profiler for tracking operation timings."""
    
    def __init__(self, name: str, print_every: int = 50):
        """
        Initialize profiler.
        
        Args:
            name: Name of this profiler instance (e.g., "Rollout_0", "Learner")
            print_every: Print stats every N epochs/horizons
        """
        self.name = name
        self.print_every = print_every
        self.epoch_count = 0
        self.skip_first_epoch = True  # Skip first epoch to avoid startup bias
        
        # Timing accumulators (sum of times)
        self.timings = defaultdict(float)
        
        # Count accumulators (number of times each operation was performed)
        self.counts = defaultdict(int)
        
        # Current operation start time (for nested timing)
        self._stack = []
        
        # Lock for thread safety
        self._lock = threading.Lock()
    
    def start(self, operation: str):
        """
        Start timing an operation.
        
        Args:
            operation: Name of operation (e.g., "collection", "env_steps", "buffer_writes")
        """
        self._stack.append((operation, time.time()))
    
    def end(self, operation: Optional[str] = None):
        """
        End timing an operation and accumulate the time.
        
        Args:
            operation: Name of operation (must match start(), or None to pop last)
        """
        if not self._stack:
            return
        
        if operation is None:
            op_name, start_time = self._stack.pop()
        else:
            # Find matching operation in stack
            for i in range(len(self._stack) - 1, -1, -1):
                if self._stack[i][0] == operation:
                    op_name, start_time = self._stack.pop(i)
                    break
            else:
                return  # Operation not found in stack
        
        elapsed = time.time() - start_time
        
        with self._lock:
            self.timings[op_name] += elapsed
            self.counts[op_name] += 1
    
    def record(self, operation: str, elapsed: float):
        """
        Directly record a timing (for operations timed externally).
        
        Args:
            operation: Name of operation
            elapsed: Time elapsed in seconds
        """
        with self._lock:
            self.timings[operation] += elapsed
            self.counts[operation] += 1
    
    def epoch_complete(self):
        """
        Mark epoch complete and print stats if needed.
        """
        with self._lock:
            self.epoch_count += 1
            
            # Skip first epoch to avoid startup bias (env init, process startup, etc.)
            if self.skip_first_epoch and self.epoch_count == 1:
                self._reset_stats()  # Discard first epoch timings
                return
            
            if self.epoch_count % self.print_every == 0:
                self._print_stats()
                self._reset_stats()
    
    def _print_stats(self):
        """Print accumulated timing statistics."""
        if not self.timings:
            return
        
        print(f"\n{'='*80}")
        if self.skip_first_epoch:
            print(f"[{self.name}] Performance Profile - Epoch {self.epoch_count} (excluding epoch 1 startup)")
        else:
            print(f"[{self.name}] Performance Profile - Epoch {self.epoch_count}")
        print(f"{'='*80}")
        
        # Find root operation (starts with "1_")
        root_ops = {k: v for k, v in self.timings.items() if k.startswith("1_")}
        root_time = sum(root_ops.values()) if root_ops else sum(self.timings.values())
        
        # Sort by operation name (to maintain logical order: 1_, 2_, 3_, etc.)
        sorted_ops = sorted(self.timings.items(), key=lambda x: x[0])
        
        # For learner, compute pure policy training time and insert it into the list
        pure_training_entry = None
        if "Learner" in self.name and "1_total_epoch" in self.timings:
            overhead = (
                self.timings.get("3_gae_computation", 0.0) +
                self.timings.get("4_buffer_prep", 0.0) +
                self.timings.get("5_episode_stats", 0.0)
            )
            pure_training = self.timings["1_total_epoch"] - overhead
            count = self.counts["1_total_epoch"]
            pure_training_entry = ("6_pure_policy_training", pure_training, count)
        
        print(f"{'Operation':<30} {'Total (s)':<12} {'Count':<8} {'Avg (ms)':<12} {'%':<8}")
        print(f"{'-'*80}")
        
        for op_name, total_time_op in sorted_ops:
            count = self.counts[op_name]
            avg_time_ms = (total_time_op / count) * 1000 if count > 0 else 0
            
            # Skip percentage for wait_for_data (it's idle time, not part of active work)
            if op_name == "2_wait_for_data":
                print(f"{op_name:<30} {total_time_op:<12.3f} {count:<8} {avg_time_ms:<12.2f} {'N/A':<8}")
            else:
                # Calculate % relative to root operation time
                percent = (total_time_op / root_time) * 100 if root_time > 0 else 0
                print(f"{op_name:<30} {total_time_op:<12.3f} {count:<8} {avg_time_ms:<12.2f} {percent:<8.1f}")
            
            # Insert pure policy training after 5_episode_stats
            if pure_training_entry and op_name == "5_episode_stats":
                name, time_val, count_val = pure_training_entry
                avg_ms = (time_val / count_val) * 1000 if count_val > 0 else 0
                percent = (time_val / root_time) * 100 if root_time > 0 else 0
                print(f"{name:<30} {time_val:<12.3f} {count_val:<8} {avg_ms:<12.2f} {percent:<8.1f}")
        
        print(f"{'-'*80}")
        print(f"{'TOTAL (root operations)':<30} {root_time:<12.3f}")
        
        # For rollout process, show cycle overhead (operations between collections)
        if "Rollout" in self.name:
            cycle_overhead_ops = ["9_claim_slots", "10_final_policy_update"]
            overhead_total = sum(self.timings.get(op, 0.0) for op in cycle_overhead_ops)
            
            if overhead_total > 0:
                print(f"{'-'*80}")
                print(f"{'CYCLE OVERHEAD (between collections):':<30}")
                for op in cycle_overhead_ops:
                    if op in self.timings:
                        time_val = self.timings[op]
                        count_val = self.counts[op]
                        avg_ms = (time_val / count_val) * 1000 if count_val > 0 else 0
                        print(f"  {op:<28} {time_val:<12.3f} {count_val:<8} {avg_ms:<12.2f}")
                
                print(f"{'  Total overhead:':<30} {overhead_total:<12.3f}")
                total_cycle = root_time + overhead_total
                print(f"{'  Total cycle time:':<30} {total_cycle:<12.3f} (collection + overhead)")
        
        print(f"{'='*80}\n")
    
    def _reset_stats(self):
        """Reset accumulated statistics."""
        self.timings.clear()
        self.counts.clear()


# Global profiler instances
_profilers: Dict[str, WorkflowProfiler] = {}


def get_profiler(name: str, print_every: int = 50) -> WorkflowProfiler:
    """
    Get or create a profiler instance.
    
    Args:
        name: Name of profiler
        print_every: Print stats every N epochs
    
    Returns:
        WorkflowProfiler instance
    """
    if name not in _profilers:
        _profilers[name] = WorkflowProfiler(name, print_every)
    return _profilers[name]

