"""
P2P Copy Process for asynchronous cross-GPU data transfers.

This module provides a separate process that handles P2P (peer-to-peer) copies
from a worker device (e.g., cuda:0) to a buffer device (e.g., cuda:1) asynchronously,
allowing the main simulation/training loop to continue without blocking.
"""

import os
import queue
import signal
import time
from multiprocessing.connection import wait
from multiprocessing.context import BaseContext
from threading import Thread

import torch
import torch.multiprocessing as mp

from dex_scale.utils.debug import is_debug_enabled
from dex_scale.utils.ipc import (
    request_cuda_tensors,
    share_tensor_dict,
    share_tensor_inplace,
)


def _terminate_on_creator_exit(sentinel: int) -> None:
    wait([sentinel])
    os.kill(os.getpid(), signal.SIGKILL)


def _watch_creator() -> None:
    # A forkserver child has the server as its OS parent. The public creator
    # sentinel also follows the writer, without polling the copy loop.
    creator = mp.parent_process()
    if creator is not None:
        Thread(target=_terminate_on_creator_exit, args=(creator.sentinel,), daemon=True).start()


def _fmt_tensor(name: str, t) -> str:
    """One-line shape+device+storage summary for debug logs."""
    if t is None:
        return f"{name}=None"
    sz_mb = (t.element_size() * t.numel()) / (1024 * 1024)
    sptr = t.untyped_storage().data_ptr() if hasattr(t, "untyped_storage") else 0
    return (f"{name}: shape={tuple(t.shape)} dtype={t.dtype} dev={t.device} "
            f"size={sz_mb:.2f}MB sptr={hex(sptr)}")


def p2p_copy_worker(
    copy_queue: mp.Queue,
    control_conn,
    stop_event: mp.Event,
    buffer_device: torch.device,
    buffer_name: str,
    identity: str,
):
    """
    Unified P2P worker for all cases (with or without extra tensors).

    Uses integer-based slot ranges for zero overhead:
    - No tensor allocation for indices
    - No share_memory_() on indices
    - Direct slice indexing (fastest)
    - Handles extra tensors via optional dict
    - Supports dict observations: obs=None, dict keys passed as obs_<key> in extra_data

    Args:
        copy_queue: Multiprocessing queue for receiving copy jobs
        control_conn: Pipe for startup, flush acknowledgements and STOP commands
        stop_event: Event to signal worker shutdown
        buffer_device: Target device for copies (e.g., cuda:1)
        buffer_name: Name of buffer to attach IPC handles from
        identity: Writer, source device and destination shard; prefixed to every line
    """
    _watch_creator()
    tag = f"[{identity}]"

    # Linux OS-parent death: the writer under spawn, the server under
    # forkserver. The creator watcher separately follows the original writer.
    try:
        import ctypes
        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(
            PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0
        )
    except Exception:
        pass

    # Register signal handlers for graceful shutdown on Ctrl+C or kill
    def signal_handler(signum, frame):
        print(f"  {tag} 🛑 P2P process received signal {signum}, shutting down...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        print(f"  {tag} 🔄 P2P copy process initializing (PID: {os.getpid()}) on {buffer_device}...", flush=True)

        # Initialize CUDA in spawned process
        torch.cuda.set_device(buffer_device)
        buffer_stream = torch.cuda.Stream(device=buffer_device)

        # Attach to IPC-shared tensors
        import pickle
        from pathlib import Path
        handles_path = Path(f"/tmp/{buffer_name}_cuda_handles.pkl")

        if not handles_path.exists():
            raise RuntimeError(f"IPC handles not found at {handles_path}")

        with open(handles_path, 'rb') as f:
            handles = pickle.load(f)

        # This process imports its own references, independently of its writer.
        tensor_buffers = request_cuda_tensors(handles['ipc_address'], buffer_device)

        # Get core tensor buffers (for fast access without dict lookup)
        obs_buffer = tensor_buffers.get('observations')
        actions_buffer = tensor_buffers.get('actions')
        rewards_buffer = tensor_buffers.get('rewards')
        dones_buffer = tensor_buffers.get('dones')

        print(f"  {tag} ✅ P2P copy process ready (PID: {os.getpid()}) on {buffer_device}", flush=True)
        # Tell the parent the CUDA-IPC attach is done. Until this lands, a flush
        # from any rollout would be waiting on an interpreter that has not
        # finished booting, and would time out against a healthy child.
        control_conn.send(("READY", None))

        # Process-local stats
        processed_count = 0
        _warned_tensors = set()  # suppress repeated "not in buffer" warnings
        last_report_time = time.perf_counter()
        _dbg = is_debug_enabled()

        def _process_control_commands():
            while True:
                try:
                    has_msg = control_conn.poll(0.0)
                except (EOFError, BrokenPipeError):
                    stop_event.set()
                    break
                if not has_msg:
                    break
                try:
                    cmd, payload = control_conn.recv()
                except (EOFError, BrokenPipeError):
                    stop_event.set()
                    break
                if cmd == "STOP":
                    stop_event.set()
                    control_conn.send(("STOP_ACK", payload))
                else:
                    raise RuntimeError(f"Unknown P2P control command: {cmd}")

        while not stop_event.is_set():
            _process_control_commands()
            if stop_event.is_set():
                break
            try:
                # Idle timeout bounds STOP latency. Flush markers arrive on
                # this same queue and wake the consumer with their preceding data.
                job = copy_queue.get(timeout=0.001)

                if job is None:  # Poison pill
                    break
                if len(job) == 2 and job[0] == "FLUSH":
                    # This queue marker follows every earlier job from this
                    # writer, including jobs still in its Queue feeder thread.
                    buffer_stream.synchronize()
                    control_conn.send(("FLUSH_ACK", job[1]))
                    continue

                # Unified format: integers + core tensors + optional extras
                timestep, slot_start, slot_count, obs, actions, rewards, dones, extra_data = job
                slot_end = slot_start + slot_count
                slot_slice = slice(slot_start, slot_end)

                if _dbg:
                    parts = [_fmt_tensor("obs", obs)]
                    if extra_data:
                        for _k, _v in extra_data.items():
                            parts.append(_fmt_tensor(_k, _v))
                    print(f"[DEX_SCALE_DEBUG] {tag} [p2p PID={os.getpid()}] GET "
                          f"t={timestep} slots=[{slot_start}:{slot_end}] "
                          f"qsize~={copy_queue.qsize() if hasattr(copy_queue, 'qsize') else '?'} "
                          f"| {' | '.join(parts)}", flush=True)

                # Zero-overhead copies: direct slice indexing
                with torch.cuda.stream(buffer_stream):
                    if timestep >= 0:
                        # Per-timestep tensors: [T, N, *shape]
                        # Core tensors (direct buffer references, minimal conditionals)
                        # Note: For dict observations, obs=None and all keys are passed as obs_<key> in extra_data
                        if obs_buffer is not None and obs is not None:
                            obs_buffer[timestep, slot_slice].copy_(obs, non_blocking=True)
                        if actions_buffer is not None and actions is not None:
                            actions_buffer[timestep, slot_slice].copy_(actions, non_blocking=True)
                        if rewards_buffer is not None and rewards is not None:
                            rewards_buffer[timestep, slot_slice].copy_(rewards, non_blocking=True)
                        if dones_buffer is not None and dones is not None:
                            dones_buffer[timestep, slot_slice].copy_(dones, non_blocking=True)

                        # Extra tensors (dict iteration only when present)
                        # For dict observations, this includes obs_<key> tensors
                        if extra_data:
                            for name, src_tensor in extra_data.items():
                                if name in tensor_buffers:
                                    tensor_buffers[name][timestep, slot_slice].copy_(src_tensor, non_blocking=True)
                                elif name not in _warned_tensors:
                                    _warned_tensors.add(name)
                                    print(f"  {tag} ⚠️  Warning: Extra tensor '{name}' not in buffer, skipping (suppressing further warnings)")
                    else:
                        # Batch-level tensors: [N, *shape] (timestep=-1 is sentinel)
                        if extra_data:
                            for name, src_tensor in extra_data.items():
                                if name in tensor_buffers:
                                    tensor_buffers[name][slot_slice].copy_(src_tensor, non_blocking=True)
                                elif name not in _warned_tensors:
                                    _warned_tensors.add(name)
                                    print(f"  {tag} ⚠️  Warning: Batch tensor '{name}' not in buffer, skipping (suppressing further warnings)")

                processed_count += 1

                # Periodic progress reporting
                if processed_count in [1, 10, 100, 500, 1000] or processed_count % 5000 == 0:
                    elapsed = time.perf_counter() - last_report_time
                    if processed_count == 1:
                        print(f"  {tag} ✅ P2P process: First batch copied!")
                    else:
                        fps = (min(processed_count, 5000)) / elapsed if elapsed > 0 else 0
                        try:
                            qsize = copy_queue.qsize()
                        except (NotImplementedError, OSError, ValueError):
                            qsize = "?"
                        print(f"  {tag} 🔄 P2P process: Processed {processed_count} batches | Rate: {fps:.1f} batches/s | Queue: {qsize}")

                    if processed_count % 5000 == 0:
                        last_report_time = time.perf_counter()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"  {tag} ⚠️  P2P process error: {e}")
                import traceback
                traceback.print_exc()
                break

        # Cleanup
        buffer_stream.synchronize()
        print(f"  {tag} 🔄 P2P process stopped (PID: {os.getpid()})")
        print(f"  {tag} 🔄 Total batches processed: {processed_count}")

    except Exception as e:
        print(f"  {tag} ✗ P2P process fatal error: {e}", flush=True)
        import traceback
        traceback.print_exc()


class P2PCopyProcess:
    """
    Manages a dedicated process for asynchronous P2P copies between GPUs.

    This class creates and manages a separate process that handles cross-GPU
    data transfers, allowing the main process to continue without blocking on
    memory copies.

    Example:
        >>> p2p = P2PCopyProcess("cuda:1", buffer_name="rollouts",
        ...                      identity="writer=0 src=cuda:0 -> shard 0 (cuda:1)")
        >>> p2p.start()
        >>> p2p.submit_copy(0, 0, obs.shape[0], obs, actions, rewards, dones)
        >>> p2p.flush()  # all accepted copies have finished before publication
        >>> p2p.stop()
    """

    def __init__(
        self,
        buffer_device: str | torch.device,
        buffer_name: str,
        *,
        identity: str,
        queue_size: int = 1000,
        backpressure: bool = True,
        backpressure_timeout: float = 0.001,
        startup_timeout: float = 180.0,
        mp_context: BaseContext | None = None,
    ):
        """
        Initialize P2P copy process.

        Args:
            buffer_device: Target device for copies (e.g., 'cuda:1')
            buffer_name: Name of buffer to attach IPC handles from
            identity: Writer, source device and destination shard, e.g.
                ``writer=3 src=cuda:0 -> shard 1 (cuda:1)``; every line the parent
                or child prints about this copy stream starts with it
            queue_size: Maximum size of the copy queue
            backpressure: If True, wait for queue space up to the configured timeout;
                otherwise enqueue immediately. A full queue raises in either mode.
            backpressure_timeout: Timeout in seconds when backpressure is enabled
            mp_context: Explicit spawn or forkserver context. Defaults to spawn;
                the caller owns any forkserver preload policy.
        """
        self.buffer_device = torch.device(buffer_device) if isinstance(buffer_device, str) else buffer_device
        self.buffer_name = buffer_name
        self.identity = identity
        self._tag = f"[{identity}]"
        self.queue_size = queue_size
        self.startup_timeout = startup_timeout
        self.backpressure = backpressure
        self.backpressure_timeout = backpressure_timeout

        self.mp_ctx = mp.get_context("spawn") if mp_context is None else mp_context
        if self.mp_ctx.get_start_method() not in ("spawn", "forkserver"):
            raise ValueError("P2P copies require a spawn or forkserver context")

        # Multiprocessing primitives (will be created in start())
        self.copy_queue = None
        self.control_parent_conn = None
        self.control_child_conn = None
        self.stop_event = None
        self.process: mp.Process | None = None

        # Stats
        self.submitted_count = 0
        self.dropped_count = 0
        self.blocked_count = 0
        self.total_block_time = 0.0
        self._flush_sequence = 0

    def start(self):
        """Start the P2P copy process."""
        # Every primitive must use the child's selected context.
        ctx = self.mp_ctx
        self.copy_queue = ctx.Queue(maxsize=self.queue_size)
        self.control_parent_conn, self.control_child_conn = ctx.Pipe()
        self.stop_event = ctx.Event()

        # Save and clear sys.argv before spawning to prevent argparse errors
        # When spawn re-executes __main__, it shouldn't see injected args
        import sys
        original_argv = sys.argv.copy()

        try:
            # Keep only the script name, clear all arguments
            sys.argv = sys.argv[:1]

            # The helper stays lazy until the writer selects its P2P route.
            self.process = ctx.Process(
                target=p2p_copy_worker,
                args=(
                    self.copy_queue,
                    self.control_child_conn,
                    self.stop_event,
                    self.buffer_device,
                    self.buffer_name,
                    self.identity,
                ),
                daemon=False
            )
            started_at = time.perf_counter()
            self.process.start()
        except BaseException:
            self.stop()
            raise
        finally:
            # Restore original argv
            sys.argv = original_argv

        # The child owns its copy of the pipe endpoint after spawn.
        self.control_child_conn.close()
        self.control_child_conn = None
        try:
            if not self.control_parent_conn.poll(self.startup_timeout):
                raise TimeoutError(
                    f"{self._tag} P2P copy process (PID {self.process.pid}) did not report ready within "
                    f"{self.startup_timeout}s"
                )
            kind, _ = self.control_parent_conn.recv()
            if kind != "READY":
                raise RuntimeError(f"{self._tag} Expected READY from P2P copy process, got {kind}")
        except BaseException:
            self.stop()
            raise
        print(
            f"  {self._tag} ✓ P2P copy process ready (PID: {self.process.pid}) "
            f"in {time.perf_counter() - started_at:.1f}s"
        )
        import atexit
        atexit.register(self._atexit_terminate)

    def _atexit_terminate(self):
        """Best-effort terminate at interpreter exit. Safe to call multiple times."""
        proc = self.process
        if proc is None:
            return
        try:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
        except Exception:
            pass

    def stop(self):
        """Stop the child and release queue/pipe resources; safe after failed startup."""
        import atexit

        atexit.unregister(self._atexit_terminate)
        if self.stop_event is not None:
            self.stop_event.set()
        if self.control_parent_conn is not None:
            try:
                self.control_parent_conn.send(("STOP", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        if self.process is not None:
            if self.process.pid is not None:
                self.process.join(timeout=5.0)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout=2.0)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout=2.0)
            self.process = None
        if self.copy_queue is not None:
            try:
                while True:
                    self.copy_queue.get_nowait()
            except (queue.Empty, EOFError, OSError):
                pass
            # Failed/stopped consumers cannot drain a producer's feeder thread.
            self.copy_queue.cancel_join_thread()
            self.copy_queue.close()
            self.copy_queue = None
        for connection in (self.control_parent_conn, self.control_child_conn):
            if connection is not None:
                connection.close()
        self.control_parent_conn = None
        self.control_child_conn = None
        self.stop_event = None

    def flush(self, timeout: float | None = None):
        """Wait for a FIFO marker after all accepted writes to finish on the GPU.

        The queue, not the control pipe, orders this marker against payloads.
        Sequence acknowledgements prevent a late response to a timed-out flush
        from satisfying the next publication barrier.
        """
        if self.process is None or not self.process.is_alive():
            raise RuntimeError(f"{self._tag} P2P copy process is not running; cannot flush writes")
        if self.copy_queue is None or self.control_parent_conn is None:
            raise RuntimeError(f"{self._tag} P2P copy channel is closed; cannot flush writes")
        wait_timeout = 30.0 if timeout is None else timeout
        if wait_timeout < 0:
            raise ValueError("P2P flush timeout must be nonnegative")
        deadline = time.monotonic() + wait_timeout
        self._flush_sequence += 1
        sequence = self._flush_sequence
        try:
            self.copy_queue.put(("FLUSH", sequence), block=True,
                                timeout=max(0.0, deadline - time.monotonic()))
        except queue.Full as error:
            raise TimeoutError(f"{self._tag} Timed out trying to enqueue P2P flush marker") from error
        try:
            while self.control_parent_conn.poll(max(0.0, deadline - time.monotonic())):
                kind, received = self.control_parent_conn.recv()
                if kind != "FLUSH_ACK" or not isinstance(received, int) or received > sequence:
                    raise RuntimeError(f"{self._tag} Unexpected P2P flush response: {(kind, received)!r}")
                if received == sequence:
                    return
                # A previous flush may have timed out before its ACK arrived.
                if time.monotonic() >= deadline:
                    break
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError(f"{self._tag} P2P control connection closed while waiting for flush ACK") from error
        if not self.process.is_alive():
            raise RuntimeError(f"{self._tag} P2P copy process is not running; writes were not flushed")
        raise TimeoutError(f"{self._tag} Timed out waiting for P2P flush acknowledgement after {wait_timeout}s")

    def submit_copy(
        self,
        timestep: int,
        slot_start: int,
        slot_count: int,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extra_data: dict[str, torch.Tensor] | None = None
    ):
        """
        Submit tensors for asynchronous P2P copy (unified method).

        Optimized for zero overhead with integer-based slot ranges:
        - No tensor allocation for indices
        - No share_memory_() on indices
        - Direct slice indexing in worker
        - Optional extra tensors via dict

        Args:
            timestep: Timestep index (e.g., 0-15)
            slot_start: Starting slot index (e.g., 0)
            slot_count: Number of contiguous slots (e.g., 256)
            obs: Observations tensor [slot_count, ...]
            actions: Actions tensor [slot_count, ...]
            rewards: Rewards tensor [slot_count]
            dones: Dones tensor [slot_count]
            extra_data: Optional dict of extra tensors
        """
        submit_start = time.perf_counter()

        # Share memory for tensors (only if not None)
        if obs is not None:
            share_tensor_inplace(obs)
        if actions is not None:
            share_tensor_inplace(actions)
        if rewards is not None:
            share_tensor_inplace(rewards)
        if dones is not None:
            share_tensor_inplace(dones)

        # Share extra tensors if present
        if extra_data:
            share_tensor_dict(extra_data)

        # Submit to queue (unified format: 8-element tuple)
        try:
            if self.backpressure:
                self.copy_queue.put(
                    (timestep, slot_start, slot_count, obs, actions, rewards, dones, extra_data),
                    block=True,
                    timeout=self.backpressure_timeout
                )
            else:
                self.copy_queue.put(
                    (timestep, slot_start, slot_count, obs, actions, rewards, dones, extra_data),
                    block=False
                )

            submit_time = time.perf_counter() - submit_start
            if submit_time > 0.0001:
                self.blocked_count += 1
                self.total_block_time += submit_time

            self.submitted_count += 1

            # Periodic queue monitoring
            if self.submitted_count % 1000 == 0:
                try:
                    qsize = self.copy_queue.qsize()
                except (NotImplementedError, OSError, ValueError):
                    qsize = "N/A"
                avg_block_time = (self.total_block_time / self.blocked_count * 1000) if self.blocked_count > 0 else 0
                print(f"  {self._tag} 📊 Queue: {qsize}/{self.queue_size} | Submitted: {self.submitted_count} | " +
                      f"Dropped: {self.dropped_count} | Blocked: {self.blocked_count} ({avg_block_time:.2f}ms avg)")

        except queue.Full as error:
            self.dropped_count += 1
            raise RuntimeError(f"{self._tag} P2P copy queue is full; payload was not accepted") from error

    def get_stats(self) -> dict[str, int | float | str]:
        """
        Get copy process statistics.

        Returns:
            Dictionary with submission statistics including submitted count,
            dropped count, blocked count, and timing information.
        """
        avg_block_time = (self.total_block_time / self.blocked_count * 1000) if self.blocked_count > 0 else 0
        try:
            current_qsize = self.copy_queue.qsize()
        except (NotImplementedError, OSError, ValueError):
            current_qsize = 'N/A'

        return {
            'submitted': self.submitted_count,
            'dropped': self.dropped_count,
            'blocked': self.blocked_count,
            'avg_block_time_ms': avg_block_time,
            'total_block_time_ms': self.total_block_time * 1000,
            'queue_size': current_qsize,
            'queue_capacity': self.queue_size
        }

    def __del__(self):
        """Cleanup on deletion."""
        if hasattr(self, 'process') and self.process and self.process.is_alive():
            self.stop()
