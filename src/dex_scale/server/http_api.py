# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
HTTP API for DexScaleServer management.

Provides REST endpoints to control DexScaleServer, manage worker pools,
and run standalone scripts.
"""

import glob
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Optional
from uuid import UUID
from weakref import WeakValueDictionary

from flask import Flask, Response, g, jsonify, request

from dex_scale.server.learner_control import (
    LearnerControlError,
    control_learner,
    validate_request,
)
from dex_scale.utils.http_helpers import (
    bad_request,
    error,
    get_request_json,
    health_check,
    not_found,
    success,
)
from dex_scale.utils.paths import checkout_import_root


def _eval_summary_or_none(run_dir: str):
    """Evaluation summary for a run, or None when it was never evaluated or its file is unreadable.

    A state poll must not fail because one run's eval file is mid-rewrite or stale.
    """
    from dex_scale.utils.eval_records import eval_summary

    try:
        return eval_summary(run_dir)
    except (OSError, ValueError):
        return None


class DexScaleServerHTTPAPI:
    """
    HTTP API server for DexScaleServer management.

    Provides endpoints to:
    - Run standalone scripts
    - Manage worker pools
    - Query server status
    """

    def __init__(self, dex_server, host: str = "0.0.0.0", port: int = 9000,
                 restart_command: list[str] | None = None):
        """
        Initialize the HTTP API server.

        Args:
            dex_server: DexScaleServer instance to control
            host: Host to bind to
            port: Port to bind to
        """
        self.dex_server = dex_server
        self.host = host
        self.port = port
        from dex_scale.server.restart import ServerRestart

        self.restart = ServerRestart(dex_server, restart_command)

        # Create Flask app
        self.app = Flask('dex_scale_server_api')
        self.app.json.sort_keys = False
        from dex_scale.server.launch import LaunchManager

        self.launch_manager = LaunchManager(dex_server, port)
        self._network_probes = WeakValueDictionary()
        self._network_probe_lock = threading.Lock()
        self._setup_routes()

        # Server thread
        self._server_thread: Optional[threading.Thread] = None
        self._running = False

    def _setup_routes(self):
        """Set up Flask routes."""

        @self.app.before_request
        def admit_mutation() -> tuple[Response, int] | None:
            if request.method in {"GET", "HEAD", "OPTIONS"} or request.path == "/server/restart":
                return None
            with self.restart.lock:
                if self.restart.pending is not None:
                    return jsonify(error("Server restart is pending", status_code=409)[0]), 409
                self.restart.mutations += 1
                g.server_mutation = True
            return None

        @self.app.teardown_request
        def release_mutation(exc: BaseException | None) -> None:
            if g.pop("server_mutation", False):
                with self.restart.lock:
                    self.restart.mutations -= 1

        @self.app.get('/server/lifecycle')
        def server_lifecycle() -> Response:
            return jsonify(self.restart.status())

        @self.app.post('/server/restart')
        def restart_server() -> tuple[Response, int]:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return jsonify(error("Expected a JSON object", status_code=400)[0]), 400
            try:
                operation_id = str(UUID(data["operation_id"]))
                branch = data.get("branch")
                if branch is not None and (not isinstance(branch, str) or not branch):
                    raise ValueError("branch must be a nonempty string")
                revision = data.get("expected_revision")
                if (revision is not None or branch is None) and (not isinstance(revision, str) or not revision):
                    raise ValueError("expected_revision must be a nonempty string")
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                return jsonify(error(str(exc), status_code=400)[0]), 400
            try:
                revision = self.restart.request(operation_id, revision, branch)
            except ValueError as exc:
                return jsonify(error(str(exc), status_code=409)[0]), 409
            response = jsonify(operation_id=operation_id, status="accepted", target_revision=revision)
            # Wake the main-thread owner only after the acknowledgement is sent.
            if self.restart.pending is not None:
                response.call_on_close(self.dex_server.shutdown_requested.set)
            return response, 202

        @self.app.route('/server/launch', methods=['POST'])
        def launch_experiment() -> tuple[Response, int]:
            from pydantic import ValidationError

            from dex_scale.server.launch import LaunchRequest

            data = get_request_json(['operation_id', 'config', 'node_rank', 'run_name', 'script_name', 'args'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            try:
                launch = LaunchRequest.model_validate(data)
            except ValidationError as exc:
                return jsonify(error(str(exc), status_code=400)[0]), 400
            payload, code = self.launch_manager.launch(launch)
            return jsonify(payload), code

        @self.app.route('/server/launch/<uuid:operation_id>', methods=['GET'])
        def launch_status(operation_id: UUID) -> tuple[Response, int]:
            record = self.launch_manager.status(operation_id)
            if record is None:
                return jsonify(not_found('Unknown launch operation')[0]), 404
            return jsonify(record.response()), record.http_status

        @self.app.route('/network/preflight', methods=['POST'])
        def network_preflight():
            from dex_scale.utils.rendezvous_probe import RendezvousProbe, probe_rendezvous
            data = get_request_json(['action'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            try:
                action = data['action']
                if action == 'listen':
                    port = int(data['port'])
                    if not 0 <= port <= 65535:
                        raise ValueError('Invalid rendezvous port')
                    with self._network_probe_lock:
                        probe = RendezvousProbe(port)
                        self._network_probes[probe.token] = probe
                    return jsonify(success(token=probe.token, port=probe.port)[0])
                if action == 'probe':
                    probe_rendezvous(data['host'], int(data['port']), data['token'])
                elif action == 'close':
                    with self._network_probe_lock:
                        probe = self._network_probes.pop(data['token'])
                    probe.close()
                else:
                    raise ValueError('Unknown network preflight action')
                return jsonify(success('Rendezvous preflight complete')[0])
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                return jsonify(error(f'Rendezvous preflight: {exc}', status_code=409)[0]), 409

        @self.app.route('/journal', methods=['GET'])
        def journal():
            from dex_scale.utils.event_journal import read_events
            try:
                events = read_events(run=request.args.get('name'), limit=int(request.args.get('limit', '100')))
            except ValueError as exc:
                return jsonify(error(str(exc), status_code=400)[0]), 400
            return jsonify(success(events=events)[0])

        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            return jsonify(health_check()[0])

        @self.app.route('/run', methods=['POST'])
        def run_script():
            """
            Run a standalone script (Python or shell).

            Request body:
            {
                "script_path": "/path/to/script.py",
                "args": ["--arg1", "value1"],
                "name": "my_script",
                "env": {"VAR": "value"},
                "cwd": "/path/to/workdir",
                "show_output": true,
                "shell": false
            }
            """
            data = get_request_json(['script_path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            script_path = data['script_path']
            args = data.get('args', None)
            name = data.get('name', None)
            env = data.get('env', None)
            cwd = data.get('cwd', None)
            show_output = data.get('show_output', True)
            shell = data.get('shell', False)

            try:
                process_name = self.dex_server.run_script(
                    script_path=script_path,
                    args=args,
                    name=name,
                    env=env,
                    cwd=cwd,
                    show_output=show_output,
                    shell=shell
                )

                if process_name:
                    status = self.dex_server.get_script_status(process_name)
                    return jsonify(success(
                        f"Script started: {process_name}",
                        process=status
                    )[0])
                else:
                    return jsonify(error("Failed to start script", status_code=500)[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/submit', methods=['POST'])
        def submit_script():
            """
            Submit a script by content (Python or shell).

            Request body:
            {
                "content": "#!/bin/bash\necho 'Hello World'",
                "name": "my_script.sh",
                "type": "shell",  # or "python"
                "args": ["--arg1", "value1"],
                "env": {"VAR": "value"},
                "cwd": "/path/to/workdir",
                "show_output": true
            }
            """
            data = get_request_json(['content', 'name'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            content = data['content']
            name = data['name']
            script_type = data.get('type', 'python')  # default to python
            args = data.get('args', None)
            env = data.get('env', None)
            cwd = data.get('cwd', None)
            show_output = data.get('show_output', True)

            # Validate script type
            if script_type not in ['python', 'shell']:
                return jsonify(bad_request(f"Invalid script type: {script_type}. Must be 'python' or 'shell'")[0])

            try:
                import tempfile

                # Create temporary file with appropriate extension
                ext = '.sh' if script_type == 'shell' else '.py'
                fd, temp_path = tempfile.mkstemp(suffix=ext, prefix=f"{name.replace('.', '_')}_")

                try:
                    # Write content to file
                    with os.fdopen(fd, 'w') as f:
                        f.write(content)

                    # Make executable if shell script
                    if script_type == 'shell':
                        os.chmod(temp_path, 0o755)

                    # Run the script
                    process_name = self.dex_server.run_script(
                        script_path=temp_path,
                        args=args,
                        name=name,
                        env=env,
                        cwd=cwd,
                        show_output=show_output,
                        shell=(script_type == 'shell')
                    )

                    if process_name:
                        status = self.dex_server.get_script_status(process_name)
                        return jsonify(success(
                            f"Script started: {process_name}",
                            process=status,
                            temp_file=temp_path
                        )[0])
                    else:
                        # Clean up if failed
                        try:
                            os.remove(temp_path)
                        except:
                            pass
                        return jsonify(error("Failed to start script", status_code=500)[0])

                except Exception as e:
                    # Clean up on error
                    try:
                        os.remove(temp_path)
                    except:
                        pass
                    raise e

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/scripts', methods=['GET'])
        def list_scripts():
            """List all running standalone scripts."""
            try:
                scripts = self.dex_server.list_scripts()
                return jsonify(success(scripts=scripts)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/experiments/<name>/learner', methods=['GET'])
        def learner_status(name):
            """Read live learner state by exact experiment, run or script name."""
            try:
                return jsonify(success(**control_learner(self.dex_server, name, "status"))[0])
            except LearnerControlError as exc:
                body, code = error(str(exc), status_code=exc.status_code)
                return jsonify(body), code

        @self.app.route('/experiments/<name>/learner/<action>', methods=['POST'])
        def learner_command(name, action):
            """Coordinate learner replacement without unloading rollout scripts."""
            if action not in {"prepare", "stop", "start", "complete", "abort", "modify", "resize", "rollout_add", "rollout_remove", "rollout_replace", "rollout_status", "rollout_operation"}:
                body, code = not_found(f"Unknown learner action: {action}")
                return jsonify(body), code
            if not request.data:
                payload = {}
            elif not request.is_json:
                body, code = error("Content-Type must be application/json", status_code=415)
                return jsonify(body), code
            else:
                payload = request.get_json(silent=True)
                if not isinstance(payload, dict):
                    body, code = bad_request("Request body must be a JSON object")
                    return jsonify(body), code
            try:
                options = validate_request(action, payload)
                return jsonify(success(**control_learner(self.dex_server, name, action, **options))[0])
            except ValueError as exc:
                body, code = bad_request(str(exc))
                return jsonify(body), code
            except LearnerControlError as exc:
                body, code = error(str(exc), status_code=exc.status_code)
                return jsonify(body), code
            except Exception as exc:  # noqa: BLE001
                self.app.logger.exception("learner %s on %s failed", action, name)
                body, code = error(f"{type(exc).__name__}: {exc}", status_code=500)
                return jsonify(body), code

        @self.app.route('/scripts/<name>', methods=['GET'])
        def get_script_status(name):
            """Get status of a specific script."""
            try:
                status = self.dex_server.get_script_status(name)
                if status:
                    return jsonify(success(script=status)[0])
                else:
                    # HTTP 200 on purpose: launch/osmo completion polls read this
                    # envelope; ``script: null`` tells supervisors the name is gone.
                    return jsonify(not_found(f"Script '{name}' not found", script=None)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/scripts/<name>/startup', methods=['GET'])
        def script_startup(name):
            from dex_scale.server.learner_control import LearnerControlError, startup_status

            try:
                return jsonify(success(**startup_status(self.dex_server, name))[0])
            except LearnerControlError as exc:
                return jsonify(error(str(exc), status_code=exc.status_code)[0]), exc.status_code

        @self.app.route('/scripts/<name>', methods=['DELETE'])
        def stop_script(name):
            """Stop a running script."""
            try:
                current = self.dex_server.get_script_status(name)
                if current is None:
                    return jsonify(not_found(f"Script '{name}' not found", script=None)[0]), 404
                job_id = request.args.get('job_id')
                if job_id is not None and current.get('job_id') != job_id:
                    return jsonify(error("Script now belongs to a different job", status_code=409)[0]), 409
                script_stopped = self.dex_server.stop_script(name, expected_job_id=job_id)
                if script_stopped:
                    return jsonify(success(f"Script '{name}' stopped")[0])
                else:
                    return jsonify(error(f"Failed to stop script '{name}'", status_code=500)[0]), 500
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/scripts/<name>/stop', methods=['GET'])
        def script_stop_status(name):
            """Reconcile cleanup for a server-assigned identity without repeating signals."""
            job_id = request.args.get('job_id')
            if not job_id:
                return jsonify(bad_request("job_id is required")[0]), 400
            try:
                return jsonify(success(**self.dex_server.script_stop_status(name, job_id))[0])
            except Exception as exc:
                return jsonify(error(str(exc), status_code=500)[0]), 500

        @self.app.route('/scripts/<name>/logs', methods=['GET'])
        def get_script_logs(name):
            """Get stdout/stderr logs for a script.

            Query params:
                tail: Number of lines from the end (default: 50)
                stream: 'stdout' or 'stderr' (default: 'stdout')
            """
            try:
                tail = int(request.args.get('tail', 50))
                stream = request.args.get('stream', 'stdout')
                if stream not in ('stdout', 'stderr'):
                    return jsonify(bad_request("stream must be stdout or stderr")[0]), 400
                if name in ('.', '..') or '/' in name or '\\' in name:
                    return jsonify(bad_request("Invalid script name")[0]), 400
                log_dir = (Path.cwd() / 'logs' / 'scripts').resolve()
                log_file = (log_dir / f"{name}.{stream}.log").resolve()
                if not log_file.is_relative_to(log_dir):
                    return jsonify(bad_request("Log path escapes script log directory")[0]), 400

                if not os.path.isfile(log_file):
                    return jsonify(not_found(f"Log file not found: {name}.{stream}.log")[0])

                with open(log_file, 'r') as f:
                    lines = f.readlines()
                    tail_lines = lines[-tail:] if tail > 0 else lines

                return jsonify(success(
                    f"Last {len(tail_lines)} lines of {stream}",
                    script=name,
                    stream=stream,
                    lines=[l.rstrip() for l in tail_lines],
                    total_lines=len(lines),
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/scripts/<name>/worker_logs', methods=['GET'])
        def get_worker_logs(name):
            from dex_scale.utils.worker_logs import experiment_worker_logs
            try:
                workers = experiment_worker_logs(
                    Path.cwd() / "logs", name,
                    worker_directory=self.dex_server.worker_pool.log_directory,
                    tail=int(request.args.get("tail", 50)), stream=request.args.get("stream", "stdout"))
                return jsonify(success(workers=workers)[0])
            except FileNotFoundError:
                return jsonify(not_found("No saved experiment state for worker log lookup")[0]), 404
            except ValueError as exc:
                return jsonify(error(str(exc), status_code=400)[0]), 400

        @self.app.route('/scripts/<name>/metrics', methods=['GET'])
        def get_script_metrics(name):
            """Get latest training metrics parsed from stdout log.

            Returns the most recent iteration's metrics (reward, fps, epoch, etc.)
            by parsing the last lines of the stdout log file.
            """
            try:
                log_dir = os.path.join(os.getcwd(), 'logs', 'scripts')
                log_file = os.path.join(log_dir, f"{name}.stdout.log")

                if not os.path.isfile(log_file):
                    return jsonify(not_found(f"No log file for {name}")[0])

                # Read last 100 lines and parse metrics
                with open(log_file, 'r') as f:
                    lines = f.readlines()[-100:]

                metrics = {}

                for line in reversed(lines):
                    # dex_rl format: [  296/500]  rew:      78.3  ...  tput: 326k  idle: 12%
                    # (sync rollout prints "... rollout: 326k  total: 297k" instead)
                    m = re.search(r'\[\s*(\d+)/(\d+)\]\s+rew:\s+([\d.]+|—)', line)
                    if m:
                        metrics['iteration'] = int(m.group(1))
                        metrics['max_iterations'] = int(m.group(2))
                        rew = m.group(3)
                        if rew != '—':
                            metrics['reward'] = float(rew)
                        metrics['progress'] = round(int(m.group(1)) / max(int(m.group(2)), 1), 3)

                        # Parse fps (async "tput:" or sync "total:")
                        fps_m = re.search(r'(?:tput|total):\s+([\d.]+[kM]?)', line)
                        if fps_m:
                            fps_str = fps_m.group(1)
                            if fps_str.endswith('M'):
                                metrics['fps'] = int(float(fps_str[:-1]) * 1e6)
                            elif fps_str.endswith('k'):
                                metrics['fps'] = int(float(fps_str[:-1]) * 1e3)
                            else:
                                metrics['fps'] = int(float(fps_str))
                        break

                return jsonify(success(script=name, metrics=metrics)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/scripts/kill-all', methods=['POST'])
        def kill_all_scripts():
            """Kill all running standalone scripts."""
            try:
                if not self.dex_server.stop_all_scripts():
                    return jsonify(error("Some jobs or worker scripts did not stop", status_code=409)[0]), 409
                return jsonify(success("All scripts stopped")[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/pool/status', methods=['GET'])
        def get_pool_status():
            """Get worker pool status."""
            try:
                status = self.dex_server.get_worker_pool_status()
                return jsonify(success(pool=status)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/pool/configure', methods=['POST'])
        def configure_pool():
            """
            Configure a GPU pool.

            Request body:
            {
                "gpu_id": 0,
                "worker_count": 2,
                "auto_respawn": true
            }
            """
            data = get_request_json(['gpu_id', 'worker_count'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            gpu_id = data['gpu_id']
            worker_count = data['worker_count']
            auto_respawn = data.get('auto_respawn', True)

            try:
                self.dex_server.configure_gpu_pool(gpu_id, worker_count, auto_respawn)
                return jsonify(success(f"Configured GPU {gpu_id} with {worker_count} workers")[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/pool/start', methods=['POST'])
        def start_pool():
            """Start the worker pool."""
            try:
                self.dex_server.start_worker_pool()
                return jsonify(success("Worker pool started")[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/pool/stop', methods=['POST'])
        def stop_pool():
            """Request worker-pool shutdown.

            Only sets a flag: the pool owner's main loop
            (``dex_scale serve``) performs the teardown on the main
            thread, exactly like Ctrl+C. Tearing down here on the request
            thread races the owner's exit — the process can die
            mid-teardown and orphan the Isaac-Sim workers.
            """
            try:
                self.dex_server.shutdown_requested.set()
                return jsonify(success("Worker pool stop requested")[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/pool/restart', methods=['POST'])
        def restart_pool():
            """
            Restart the worker pool.

            This will:
            1. Kill all running standalone scripts
            2. Terminate all worker processes
            3. Restart workers with existing configuration
            """
            try:
                self.dex_server.restart_worker_pool()
                return jsonify(success("Worker pool restarted")[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0]), 500

        @self.app.route('/workers/<int:worker_port>/detail', methods=['GET'])
        def worker_detail(worker_port: int):
            """Merge one managed worker's /info, /status and /paths.

            Workers listen on the server's host only, so callers on other
            machines (the dashboard behind an OSMO port-forward) reach them
            through here.
            """
            pool = self.dex_server.get_worker_pool_status()
            managed = {
                w.get('port')
                for gpu_pool in pool.get('gpu_pools', {}).values()
                for w in gpu_pool.get('workers', [])
            }
            if worker_port not in managed:
                return jsonify(not_found(f"No managed worker on port {worker_port}")[0]), 404
            import requests
            base = f"http://localhost:{worker_port}"
            try:
                info = requests.get(f"{base}/info", timeout=5).json()
                status = requests.get(f"{base}/status", timeout=5).json()
                paths = requests.get(f"{base}/paths", timeout=5).json()
            except requests.RequestException as e:
                return jsonify(error(f"Worker on port {worker_port} unreachable: {e}", status_code=502)[0]), 502
            return jsonify(success(
                pid=info.get('pid'),
                gpu=info.get('gpu'),
                process=info.get('process'),
                paths=paths.get('paths', []),
                worker_status=status.get('status'),
                is_busy=status.get('is_busy'),
                currently_executing=status.get('currently_executing'),
                queue_size=status.get('queue_size', 0),
            )[0])

        @self.app.route('/workers/discover', methods=['GET'])
        def discover_workers():
            """Discover workers managed by this DexScaleServer."""
            try:
                from dex_scale.server import DexScaleServer
                # Query this specific server's workers using its port
                workers = DexScaleServer.discover_sim_workers(
                    server_ports=[self.port],
                    hosts=['localhost']
                )
                return jsonify(success(workers=workers)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/claim', methods=['POST'])
        def claim_workers():
            """Atomically claim idle workers on specified GPUs for a job.

            Request body:
                {"gpu_ids": [0, 1, 2], "job_name": "my_experiment"}

            Returns claimed GPU IDs, or error if any are already claimed.
            """
            try:
                data = get_request_json(['gpu_ids', 'job_name'])
                if isinstance(data, tuple):
                    return jsonify(data[0]), data[1]

                result = self.dex_server.claim_workers(data['gpu_ids'], data['job_name'])
                if result['unavailable']:
                    return jsonify(error(
                        f"GPUs already claimed: {result['unavailable']}",
                        status_code=409,
                        claimed=result['claimed'],
                        unavailable=result['unavailable'],
                    )[0]), 409
                return jsonify(success(
                    f"Claimed GPUs {result['claimed']} for {data['job_name']}",
                    claimed=result['claimed'],
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/cancel', methods=['POST'])
        def cancel_pending_launch():
            data = get_request_json(['job_name'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            try:
                released = self.dex_server.cancel_pending_launch(data['job_name'])
                return jsonify(success('Pending launch cancelled', released=released)[0])
            except ValueError as exc:
                return jsonify(error(str(exc), status_code=409)[0]), 409

        @self.app.route('/workers/release', methods=['POST'])
        def release_workers():
            """Release a job's worker claims, optionally on selected GPUs.

            Request body:
                {"job_name": "my_experiment", "gpu_ids": [0, 1]}
            """
            try:
                data = get_request_json(['job_name'])
                if isinstance(data, tuple):
                    return jsonify(data[0]), data[1]

                options = {} if 'gpu_ids' not in data else {'gpu_ids': data['gpu_ids']}
                released = self.dex_server.release_workers(data['job_name'], **options)
                return jsonify(success(
                    f"Released GPUs {released}",
                    released=released,
                )[0])
            except RuntimeError as e:
                return jsonify(error(str(e), status_code=409)[0]), 409
            except ValueError as e:
                return jsonify(error(str(e), status_code=400)[0]), 400
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/claims', methods=['GET'])
        def get_claims():
            """Get current worker claims (gpu_id -> job_name)."""
            try:
                claims = self.dex_server.get_worker_claims()
                return jsonify(success(
                    claims={str(k): v for k, v in claims.items()},
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/add_path', methods=['POST'])
        def add_path_to_workers():
            """
            Add a directory to sys.path of all workers in the pool.

            Request body:
            {
                "path": "/tmp/shared_packages_123/site-packages",
                "reload_modules": true   # Optional: clear failed-import
                                         #          sentinels and invalidate
                                         #          importlib caches so the
                                         #          new path is picked up by
                                         #          subsequent imports.
            }

            ``reload_modules`` (default True) is critical when a worker
            has previously tried — and failed — to import a module from
            the path being added (e.g. setup added ``dex``
            *after* a rollout already raised ``ModuleNotFoundError:
            dextrah``). Forwarded to each worker's ``/add_path``.
            """
            data = get_request_json(['path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            path = data['path']
            reload_modules = data.get('reload_modules', True)

            try:
                # Discover workers to get their HTTP ports
                from dex_scale.server import DexScaleServer
                discovered_workers = DexScaleServer.discover_sim_workers(
                    server_ports=[self.dex_server.http_port] if self.dex_server.http_port else None
                )

                if not discovered_workers:
                    return jsonify(not_found("No workers discovered. Make sure workers are running with HTTP enabled.")[0])

                # Add path to all discovered workers
                results = []
                for worker_info in discovered_workers:
                    worker_port = worker_info.get('port')
                    worker_pid = worker_info.get('pid')

                    if not worker_port:
                        results.append({
                            "worker_port": None,
                            "worker_pid": worker_pid,
                            "status": "error",
                            "message": "Worker has no HTTP port"
                        })
                        continue

                    try:
                        # Send request to worker to add path
                        import requests
                        response = requests.post(
                            f"http://localhost:{worker_port}/add_path",
                            json={"path": path, "reload_modules": reload_modules},
                            timeout=5.0
                        )
                        results.append({
                            "worker_port": worker_port,
                            "worker_pid": worker_pid,
                            "status": "success" if response.status_code == 200 else "failed",
                            "response": response.json()
                        })
                    except Exception as e:
                        results.append({
                            "worker_port": worker_port,
                            "worker_pid": worker_pid,
                            "status": "error",
                            "message": str(e)
                        })

                success_count = sum(1 for r in results if r.get("status") == "success")

                return jsonify(success(
                    f"Path added to {success_count}/{len(results)} workers",
                    path=path,
                    results=results
                )[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/remove_path', methods=['POST'])
        def remove_path_from_workers():
            """
            Remove a directory from sys.path of all workers and optionally delete it.

            Request body:
            {
                "path": "/tmp/shared_packages_123/site-packages",
                "delete": true,
                "reload_modules": true  # Optional: unload cached modules from this path
            }
            """
            data = get_request_json(['path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            path = data['path']
            delete = data.get('delete', False)
            reload_modules = data.get('reload_modules', True)  # Default to True for better cleanup

            try:
                # Discover workers to get their HTTP ports
                from dex_scale.server import DexScaleServer
                discovered_workers = DexScaleServer.discover_sim_workers(
                    server_ports=[self.dex_server.http_port] if self.dex_server.http_port else None
                )

                if not discovered_workers:
                    return jsonify(not_found("No workers discovered. Make sure workers are running with HTTP enabled.")[0])

                # Remove path from all discovered workers
                results = []
                for worker_info in discovered_workers:
                    worker_port = worker_info.get('port')
                    worker_pid = worker_info.get('pid')

                    if not worker_port:
                        results.append({
                            "worker_port": None,
                            "worker_pid": worker_pid,
                            "status": "error",
                            "message": "Worker has no HTTP port"
                        })
                        continue

                    try:
                        # Send request to worker to remove path and unload modules
                        import requests
                        response = requests.post(
                            f"http://localhost:{worker_port}/remove_path",
                            json={"path": path, "reload_modules": reload_modules},
                            timeout=5.0
                        )
                        results.append({
                            "worker_port": worker_port,
                            "worker_pid": worker_pid,
                            "status": "success" if response.status_code == 200 else "failed",
                            "response": response.json()
                        })
                    except Exception as e:
                        results.append({
                            "worker_port": worker_port,
                            "worker_pid": worker_pid,
                            "status": "error",
                            "message": str(e)
                        })

                success_count = sum(1 for r in results if r.get("status") == "success")

                # Delete directory if requested
                if delete and success_count > 0:
                    import shutil

                    # Try to delete the base directory (parent of path)
                    # If path is /tmp/shared_packages_123/site-packages, delete /tmp/shared_packages_123
                    path_obj = Path(path)
                    if '/tmp/shared_packages_' in str(path):
                        # Find the shared_packages directory
                        for parent in path_obj.parents:
                            if parent.name.startswith('shared_packages_'):
                                try:
                                    shutil.rmtree(parent)
                                    deleted_path = str(parent)
                                    break
                                except Exception as e:
                                    deleted_path = None
                                    delete_error = str(e)
                                    break
                        else:
                            # Just delete the path itself
                            try:
                                if os.path.isdir(path):
                                    shutil.rmtree(path)
                                deleted_path = path
                            except Exception as e:
                                deleted_path = None
                                delete_error = str(e)
                    else:
                        deleted_path = None
                        delete_error = "Path is not in /tmp/shared_packages_*"

                    message = f"Path removed from {success_count}/{len(results)} workers"
                    if deleted_path:
                        message += f" and deleted: {deleted_path}"

                    return jsonify(success(
                        message,
                        path=path,
                        deleted=deleted_path,
                        delete_error=delete_error if not deleted_path else None,
                        results=results
                    )[0])
                else:
                    return jsonify(success(
                        f"Path removed from {success_count}/{len(results)} workers",
                        path=path,
                        results=results
                    )[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/add_reload_prefix', methods=['POST'])
        def add_reload_prefix_to_workers():
            """Add a module-name prefix to every worker's hot-reload include list.

            Request body: ``{"prefix": "dextrah"}`` or ``{"prefixes": ["a","b"]}``.

            Fans out to each alive worker's ``POST /reload_prefixes/add``.
            Use after ``git clone`` + ``/server/add_path`` so the new
            package gets ``importlib.reload()``'d between scripts.
            """
            data = get_request_json([])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            try:
                from dex_scale.server import DexScaleServer
                discovered = DexScaleServer.discover_sim_workers(
                    server_ports=[self.dex_server.http_port] if self.dex_server.http_port else None
                )
                if not discovered:
                    return jsonify(not_found("No workers discovered")[0])

                import requests
                results = []
                for w in discovered:
                    wp = w.get('port')
                    if not wp:
                        results.append({"worker_pid": w.get('pid'), "status": "error",
                                        "message": "no HTTP port"})
                        continue
                    try:
                        resp = requests.post(f"http://localhost:{wp}/reload_prefixes/add",
                                             json=data, timeout=5.0)
                        results.append({"worker_pid": w.get('pid'), "worker_port": wp,
                                        "status": "success" if resp.ok else "failed",
                                        "response": resp.json()})
                    except Exception as e:
                        results.append({"worker_pid": w.get('pid'), "worker_port": wp,
                                        "status": "error", "message": str(e)})
                ok = sum(1 for r in results if r.get("status") == "success")
                return jsonify(success(f"Updated {ok}/{len(results)} workers",
                                       results=results)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/list_reload_prefixes', methods=['GET'])
        def list_reload_prefixes_on_workers():
            """List hot-reload include prefixes across every alive worker.

            Returns one entry per discovered worker. Each worker is
            queried independently — when they diverge (e.g., a worker
            missed a prior fan-out), the per-worker ``prefixes`` lists
            will differ. A ``union`` field is included as a convenience.
            """
            try:
                from dex_scale.server import DexScaleServer
                discovered = DexScaleServer.discover_sim_workers(
                    server_ports=[self.dex_server.http_port] if self.dex_server.http_port else None
                )
                if not discovered:
                    return jsonify(not_found("No workers discovered")[0])

                import requests
                results = []
                union: set[str] = set()
                for w in discovered:
                    wp = w.get('port')
                    if not wp:
                        results.append({"worker_pid": w.get('pid'), "status": "error",
                                        "message": "no HTTP port"})
                        continue
                    try:
                        resp = requests.get(f"http://localhost:{wp}/reload_prefixes",
                                            timeout=5.0)
                        body = resp.json()
                        prefixes = body.get('prefixes') or []
                        union.update(prefixes)
                        results.append({"worker_pid": w.get('pid'), "worker_port": wp,
                                        "status": "success" if resp.ok else "failed",
                                        "prefixes": prefixes})
                    except Exception as e:
                        results.append({"worker_pid": w.get('pid'), "worker_port": wp,
                                        "status": "error", "message": str(e)})
                return jsonify(success(
                    f"Queried {len(results)} workers",
                    union=sorted(union),
                    results=results,
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/workers/remove_reload_prefix', methods=['POST'])
        def remove_reload_prefix_from_workers():
            """Remove a module-name prefix from every worker's hot-reload include list.

            Request body: ``{"prefix": "dextrah"}`` or ``{"prefixes": ["a","b"]}``.

            Fans out to each alive worker's ``POST /reload_prefixes/remove``.
            """
            data = get_request_json([])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]
            try:
                from dex_scale.server import DexScaleServer
                discovered = DexScaleServer.discover_sim_workers(
                    server_ports=[self.dex_server.http_port] if self.dex_server.http_port else None
                )
                if not discovered:
                    return jsonify(not_found("No workers discovered")[0])

                import requests
                results = []
                for w in discovered:
                    wp = w.get('port')
                    if not wp:
                        results.append({"worker_pid": w.get('pid'), "status": "error",
                                        "message": "no HTTP port"})
                        continue
                    try:
                        resp = requests.post(f"http://localhost:{wp}/reload_prefixes/remove",
                                             json=data, timeout=5.0)
                        results.append({"worker_pid": w.get('pid'), "worker_port": wp,
                                        "status": "success" if resp.ok else "failed",
                                        "response": resp.json()})
                    except Exception as e:
                        results.append({"worker_pid": w.get('pid'), "worker_port": wp,
                                        "status": "error", "message": str(e)})
                ok = sum(1 for r in results if r.get("status") == "success")
                return jsonify(success(f"Updated {ok}/{len(results)} workers",
                                       results=results)[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/server/add_path', methods=['POST'])
        def add_path_to_server():
            """
            Add a directory to sys.path of the DexScaleServer process itself.

            Auto-detects src/ layout: if <path>/src holds a package, adds <path>/src instead.

            This allows the SingleTaskOrchestrator and learner scripts to import packages
            that were added after server startup.

            Request body:
            {
                "path": "/workspace/dex"
            }
            """

            data = get_request_json(['path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            path = data['path']

            try:
                path = checkout_import_root(path)

                # Add to sys.path if not already there
                if path not in sys.path:
                    sys.path.insert(0, path)
                    added = True
                else:
                    added = False

                return jsonify(success(
                    'Path added to server sys.path' if added else 'Path already in server sys.path',
                    path=path,
                    sys_path_length=len(sys.path),
                    pid=os.getpid()
                )[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/server/remove_path', methods=['POST'])
        def remove_path_from_server():
            """
            Remove a directory from sys.path of the DexScaleServer process.

            Request body:
            {
                "path": "/workspace/dex",
                "reload_modules": true  # Optional: unload cached modules from this path
            }
            """

            data = get_request_json(['path'])
            if isinstance(data, tuple):
                return jsonify(data[0]), data[1]

            path = data['path']
            reload_modules = data.get('reload_modules', False)

            try:
                # Unload modules from this path first (if requested)
                unloaded_modules = []
                if reload_modules:
                    module_root = Path(path).absolute()
                    resolved_module_root = module_root.resolve()
                    modules_to_remove = []

                    # Find all modules loaded from this path
                    for module_name, module in list(sys.modules.items()):
                        if module is None:
                            continue

                        # Skip dex_scale and system packages
                        if module_name.startswith('dex_scale'):
                            continue

                        try:
                            module_file = getattr(module, '__file__', None)
                            if not module_file:
                                continue
                            module_path = Path(module_file)
                            # Synthetic library paths do not identify files relative to our cwd.
                            if not module_path.is_absolute():
                                continue
                            # Sync may have replaced the recorded file with an external symlink.
                            if (
                                module_path.is_relative_to(module_root)
                                or module_path.resolve().is_relative_to(resolved_module_root)
                            ):
                                modules_to_remove.append(module_name)
                        except:
                            continue

                    # Remove modules from sys.modules
                    for module_name in modules_to_remove:
                        del sys.modules[module_name]
                        unloaded_modules.append(module_name)

                # Remove from sys.path if present
                if path in sys.path:
                    sys.path.remove(path)
                    removed = True
                else:
                    removed = False

                return jsonify(success(
                    'Path removed from server sys.path' if removed else 'Path not in server sys.path',
                    path=path,
                    removed=removed,
                    unloaded_modules=unloaded_modules if reload_modules else None,
                    sys_path_length=len(sys.path),
                    pid=os.getpid()
                )[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/server/paths', methods=['GET'])
        def list_server_paths():
            """
            List all paths currently in the DexScaleServer's sys.path.

            Returns paths in reverse insertion order (most recently added first).
            """

            try:
                return jsonify(success(
                    'Current sys.path entries',
                    paths=sys.path,
                    path_count=len(sys.path),
                    pid=os.getpid()
                )[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/server/orchestrator_history', methods=['GET'])
        def orchestrator_history():
            """Return the most-recent ``orchestrator.json`` entries on this
            server's filesystem (active + completed). Used by the dashboard
            History tab. Capped at 50 most-recent.

            Each entry includes the W&B URL (if a sibling ``wandb_url.txt``
            was written by the learner) so the dashboard can deep-link.
            """
            try:
                running_pids = {s.get('pid') for s in self.dex_server.list_scripts()
                                if s.get('running') and s.get('pid')}
                log_base = os.path.join(os.getcwd(), 'logs', 'experiments')
                entries = []
                if os.path.isdir(log_base):
                    orch_files = sorted(
                        glob.glob(os.path.join(log_base, '*/orchestrator.json')),
                        key=os.path.getmtime, reverse=True,
                    )[:50]
                    for orch_path in orch_files:
                        try:
                            with open(orch_path) as f:
                                orch = json.load(f)
                        except (OSError, ValueError):
                            continue
                        orch_pid = orch.get('pid')
                        run_dir = os.path.dirname(orch_path)
                        wandb_url = None
                        wu_path = os.path.join(run_dir, 'wandb_url.txt')
                        if os.path.exists(wu_path):
                            try:
                                wandb_url = open(wu_path).read().strip() or None
                            except OSError:
                                pass
                        rollouts = orch.get('rollouts', []) or []
                        tasks = sorted({r.get('task') for r in rollouts if r.get('task')}) or (
                            [orch['learner_task']] if orch.get('learner_task') else [])
                        entries.append({
                            'tasks': tasks,
                            'run_name': orch.get('run_name'),
                            'experiment_name': orch.get('experiment_name'),
                            'learner_name': orch.get('learner_name'),
                            'rollout_name': orch.get('rollout_name'),
                            'learner_gpus': orch.get('learner_gpus'),
                            'envs_per_rollout': orch.get('envs_per_rollout'),
                            'total_rollouts': orch.get('total_rollouts', len(rollouts)),
                            'pid': orch_pid,
                            'active': orch_pid in running_pids if orch_pid else False,
                            'mtime': os.path.getmtime(orch_path),
                            'wandb_url': wandb_url,
                            'evaluation': _eval_summary_or_none(run_dir),
                        })
                return jsonify(success(
                    f'{len(entries)} orchestrator entries',
                    entries=entries,
                    pid=os.getpid(),
                )[0])
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

        @self.app.route('/experiments/<name>/eval', methods=['POST'])
        def run_evaluation(name):
            """Evaluate the experiment's newest checkpoint on one idle worker of this server.

            Body fields override the experiment's authored ``evaluation`` block
            (``num_envs``, ``num_episodes``, ``gpu``, ``video_source``,
            ``video_length``, ``success_key``, ``wandb``, ``checkpoint``).
            """

            from dex_scale.orchestration.evaluation_manager import submit_for_experiment
            from dex_scale.utils.orchestrator_state import state_file as _state_file

            body = request.get_json(silent=True) or {}
            checkpoint = body.pop("checkpoint", None)
            try:
                state_path = _state_file(name)
                if not state_path.exists():
                    return jsonify(not_found(f"no orchestrator.json for {name}")[0]), 404
                state = json.loads(state_path.read_text())
                result = submit_for_experiment(state, state_path, overrides=body, checkpoint=checkpoint)
                return jsonify(success(f"evaluation {result['record_id']} submitted", **result)[0])
            except (RuntimeError, ValueError, TypeError) as e:
                return jsonify(error(str(e), status_code=409)[0]), 409
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0]), 500

        @self.app.route('/recorder', methods=['GET'])
        def recorder_status():
            """Recorder-role workers of this pool with their rerun viewer URLs (host as the caller reached us)."""
            from dex_scale.server.recorder_control import recorder_workers

            host = request.host.rsplit(':', 1)[0]
            try:
                recorders = recorder_workers(self.dex_server.get_worker_pool_status(), host=host)
            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0]), 500
            return jsonify(success(f'{len(recorders)} recorder(s)', recorders=recorders, host=host)[0])

        @self.app.route('/recorder/play', methods=['POST'])
        def recorder_play():
            """Play a checkpoint on an idle recorder worker; body = PlayRequest fields."""
            from dex_scale.server.recorder_control import PlayRequest, recorder_workers, submit_play

            host = request.host.rsplit(':', 1)[0]
            try:
                play = PlayRequest.from_dict(request.get_json(silent=True) or {})
                recorders = recorder_workers(self.dex_server.get_worker_pool_status(), host=host)
                result = submit_play(play, recorders)
            except (ValueError, TypeError) as e:
                return jsonify(error(str(e))[0]), 400
            except RuntimeError as e:
                return jsonify(error(str(e), status_code=409)[0]), 409
            except Exception as e:
                return jsonify(error(str(e), status_code=502)[0]), 502
            return jsonify(success(f"playing {play.checkpoint} on recorder {result['worker']['pid']}", **result)[0])

        @self.app.route('/recorder/stop', methods=['POST'])
        def recorder_stop():
            """Interrupt the recorder's current play (body: optional slot GPU:IDX)."""
            from dex_scale.server.recorder_control import recorder_workers, stop_play

            body = request.get_json(silent=True) or {}
            host = request.host.rsplit(':', 1)[0]
            try:
                recorders = recorder_workers(self.dex_server.get_worker_pool_status(), host=host)
                results = stop_play(recorders, body.get('slot'))
            except RuntimeError as e:
                return jsonify(error(str(e), status_code=409)[0]), 409
            except Exception as e:
                return jsonify(error(str(e), status_code=502)[0]), 502
            return jsonify(success('stop requested', results=results)[0])

        @self.app.route('/experiments/<name>/record', methods=['POST'])
        def record_clip(name):
            """Queue an on-demand clip for the experiment's dormant recorder (body: video_length, note)."""
            from dex_scale.utils.orchestrator_state import state_file as _state_file
            from dex_scale.utils.record_requests import write_record_request

            body = request.get_json(silent=True) or {}
            try:
                state_path = _state_file(name)
                if not state_path.exists():
                    return jsonify(not_found(f"no orchestrator.json for {name}")[0]), 404
                path = write_record_request(state_path.parent, video_length=body.get("video_length"), note=body.get("note"))
                return jsonify(success(f"clip requested: {path.name}", request_file=path.name)[0])
            except (ValueError, TypeError) as e:
                return jsonify(error(str(e))[0]), 400

        @self.app.route('/experiments/<run_name>/eval/clips/<filename>', methods=['GET'])
        def eval_clip(run_name, filename):
            """Serve one recorded evaluation clip from ``logs/experiments/<run>/eval/clips``."""
            from flask import send_from_directory

            from dex_scale.utils.eval_records import clips_dir

            if "/" in run_name or run_name in (".", "..") or "/" in filename or filename in (".", ".."):
                return jsonify(error("invalid run or clip name")[0]), 400
            directory = clips_dir(os.path.join(os.getcwd(), 'logs', 'experiments', run_name))
            if not (directory / filename).is_file():
                return jsonify(not_found(f"no clip {filename} for {run_name}")[0]), 404
            return send_from_directory(str(directory), filename, mimetype="video/mp4", conditional=True)

        @self.app.route('/server/state', methods=['GET'])
        def server_state():
            """
            Get comprehensive server state for cluster-level status.

            Returns worker count, installed deps (git repos on sys.path),
            and the active job (from the most recent orchestrator.json).
            """
            import subprocess

            try:
                # --- Worker count ---
                workers_total = 0
                workers_available = 0
                workers_ready = 0
                workers_busy = 0
                workers_starting = 0
                workers_unhealthy = 0
                workers_detail = []
                ready_statuses = {'idle', 'busy'}
                required_dirs = ('script_dir', 'completed_dir', 'failed_dir')
                try:
                    pool = self.dex_server.get_worker_pool_status()
                    for gpu_id, gpu_pool in pool.get('gpu_pools', {}).items():
                        workers = gpu_pool.get('workers', [])
                        desired_count = gpu_pool.get('desired_count')
                        if desired_count is None:
                            desired_count = len(workers)
                        workers_total += desired_count
                        workers_starting += max(0, desired_count - len(workers))
                        for w in workers:
                            healthy = w.get('is_healthy', False)
                            status_value = w.get("status", "unknown")
                            is_busy = bool(w.get("is_busy", False))
                            dirs_ready = all(w.get(field) for field in required_dirs)
                            ready_default = healthy and dirs_ready and status_value in ready_statuses
                            ready = bool(w.get("is_ready", ready_default))
                            if ready:
                                workers_ready += 1
                                if is_busy or status_value == "busy":
                                    workers_busy += 1
                                elif status_value == "idle":
                                    workers_available += 1
                            elif healthy:
                                workers_starting += 1
                            else:
                                workers_unhealthy += 1
                            workers_detail.append({
                                "gpu": int(gpu_id),
                                "worker_index": w.get("worker_index"),
                                "kit_cameras_enabled": w.get("kit_cameras_enabled"),
                                "role": w.get("role", "collector"),
                                "visualizer": w.get("visualizer"),
                                "rerun_web_port": w.get("rerun_web_port"),
                                "rerun_grpc_port": w.get("rerun_grpc_port"),
                                "pid": w.get("pid"),
                                "port": w.get("port"),
                                "healthy": healthy,
                                "ready": ready,
                                "status": status_value,
                                "is_busy": is_busy,
                                "script_dir": w.get("script_dir"),
                                "completed_dir": w.get("completed_dir"),
                                "failed_dir": w.get("failed_dir"),
                                "queue_size": w.get("queue_size", 0),
                                "currently_executing": w.get("currently_executing"),
                                "uptime": round(w.get("uptime", 0)),
                            })
                except Exception:
                    pass

                # --- Deps: git repos found on sys.path ---
                deps = []
                seen_roots = set()
                for path in sys.path:
                    # Walk up from the sys.path entry to find the git repo root
                    candidate = os.path.abspath(path)
                    # Limit search depth to avoid scanning up to /
                    for _ in range(5):
                        if not candidate or candidate == os.path.dirname(candidate):
                            break
                        git_dir = os.path.join(candidate, '.git')
                        if os.path.isdir(git_dir) and candidate not in seen_roots:
                            seen_roots.add(candidate)
                            try:
                                branch = subprocess.check_output(
                                    ['git', '-C', candidate, 'rev-parse', '--abbrev-ref', 'HEAD'],
                                    timeout=2, stderr=subprocess.DEVNULL
                                ).decode().strip()
                                commit = subprocess.check_output(
                                    ['git', '-C', candidate, 'rev-parse', '--short', 'HEAD'],
                                    timeout=2, stderr=subprocess.DEVNULL
                                ).decode().strip()
                                deps.append({
                                    "path": candidate,
                                    "branch": branch,
                                    "commit": commit,
                                })
                            except Exception:
                                deps.append({"path": candidate, "branch": None, "commit": None})
                            break
                        candidate = os.path.dirname(candidate)

                # Also scan editable pip packages (PEP 660 __editable__ installs)
                try:
                    from importlib.metadata import distributions
                    for dist in distributions():
                        # Check if this is an editable install with a direct_url.json
                        try:
                            du = dist.read_text('direct_url.json')
                            if du:
                                du_data = json.loads(du)
                                url = du_data.get('url', '')
                                if url.startswith('file://'):
                                    repo_path = url[7:]  # strip file://
                                    # Walk up to find .git
                                    candidate = repo_path
                                    for _ in range(3):
                                        if not candidate or candidate == os.path.dirname(candidate):
                                            break
                                        if os.path.isdir(os.path.join(candidate, '.git')) and candidate not in seen_roots:
                                            seen_roots.add(candidate)
                                            try:
                                                branch = subprocess.check_output(
                                                    ['git', '-C', candidate, 'rev-parse', '--abbrev-ref', 'HEAD'],
                                                    timeout=2, stderr=subprocess.DEVNULL
                                                ).decode().strip()
                                                commit = subprocess.check_output(
                                                    ['git', '-C', candidate, 'rev-parse', '--short', 'HEAD'],
                                                    timeout=2, stderr=subprocess.DEVNULL
                                                ).decode().strip()
                                                deps.append({"path": candidate, "branch": branch, "commit": commit})
                                            except Exception:
                                                deps.append({"path": candidate, "branch": None, "commit": None})
                                            break
                                        candidate = os.path.dirname(candidate)
                        except Exception:
                            continue
                except Exception:
                    pass

                # --- Active jobs from orchestrator.json files ---
                active_jobs = []
                scripts = self.dex_server.list_scripts()
                running_scripts = [s for s in scripts if s.get('running')]
                running_pids = {s.get('pid') for s in running_scripts if s.get('pid')}

                # Find ALL orchestrator.json files whose PID matches a script on THIS server
                log_base = os.path.join(os.getcwd(), 'logs', 'experiments')
                if os.path.isdir(log_base) and running_pids:
                    orch_files = sorted(
                        glob.glob(os.path.join(log_base, '*/orchestrator.json')),
                        key=os.path.getmtime, reverse=True
                    )
                    for orch_path in orch_files:
                        try:
                            with open(orch_path) as f:
                                orch = json.load(f)
                            orch_pid = orch.get('pid')
                            if orch_pid not in running_pids:
                                continue

                            rollouts = orch.get('rollouts', [])
                            task_counts = {}
                            for r in rollouts:
                                t = r.get('task', 'unknown')
                                task_counts[t] = task_counts.get(t, 0) + 1

                            active_jobs.append({
                                "name": orch.get("name"),
                                "experiment_name": orch.get("experiment_name"),
                                "run_name": orch.get("run_name"),
                                "learner": orch.get("learner"),
                                "learner_name": orch.get("learner_name"),
                                "rollout_name": orch.get("rollout_name"),
                                "envs_per_rollout": orch.get("envs_per_rollout"),
                                "total_rollouts": orch.get("total_rollouts", len(rollouts)),
                                "total_envs": orch.get("envs_per_rollout", 0) * len(rollouts),
                                "max_num_tasks": orch.get("max_num_tasks", 0),
                                "task_index_map": orch.get("task_index_map"),
                                "per_task_args": orch.get("per_task_args", {}),
                                # Explicit learner_gpu so dashboard can label
                                # GPU cards correctly during startup before
                                # rollouts have registered themselves.
                                "learner_gpu": orch.get("learner_gpu"),
                                "task_rollout_counts": task_counts,
                                "rollouts": [
                                    {
                                        "gpu": r.get("gpu"),
                                        "task": r.get("task"),
                                        "status": r.get("status"),
                                    }
                                    for r in rollouts
                                ],
                            })
                        except Exception:
                            continue

                # Deduplicate jobs by run_name (unique per launch)
                _seen = set()
                _unique = []
                for job in active_jobs:
                    key = job.get("run_name") or job.get("experiment_name") or job.get("name")
                    if key not in _seen:
                        _seen.add(key)
                        _unique.append(job)
                active_jobs = _unique

                # Enrich jobs with live metrics from metrics.json
                for job in active_jobs:
                    run_name = job.get("run_name")
                    if run_name:
                        metrics_path = os.path.join(log_base, run_name, "metrics.json")
                        try:
                            with open(metrics_path) as f:
                                job["metrics"] = json.load(f)
                        except Exception:
                            job["metrics"] = {}
                        job["evaluation"] = _eval_summary_or_none(os.path.join(log_base, run_name))

                # Worker claims
                claims = {str(k): v for k, v in self.dex_server.get_worker_claims().items()}

                return jsonify(success(
                    'Server state',
                    build=self.restart.revisions(),
                    gpu_layout=self.dex_server.get_gpu_layout(),
                    workers_total=workers_total,
                    workers_available=workers_available,
                    workers_ready=workers_ready,
                    workers_busy=workers_busy,
                    workers_starting=workers_starting,
                    workers_unhealthy=workers_unhealthy,
                    workers_detail=workers_detail,
                    worker_claims=claims,
                    deps=deps,
                    active_jobs=active_jobs,
                    running_scripts=[s.get('name') for s in running_scripts],
                    pid=os.getpid(),
                )[0])

            except Exception as e:
                return jsonify(error(str(e), status_code=500)[0])

    def start(self):
        """Start the HTTP API server in a background thread."""
        if self._running:
            print("[DexScaleServerAPI] Already running")
            return

        from werkzeug.serving import make_server

        listener = make_server(self.host, self.port, self.app, threaded=True)
        # Werkzeug enables inheritance for its reloader. Our owner uses exec,
        # so the old listener must close when the replacement starts.
        listener.socket.set_inheritable(False)
        self._running = True
        self._server_thread = threading.Thread(target=listener.serve_forever, daemon=True)
        self._server_thread.start()

        print(f"[DexScaleServerAPI] Started on http://{self.host}:{self.port}")
        print(f"[DexScaleServerAPI] Endpoints:")
        print(f"       POST   /run - Run standalone script")
        print(f"       POST   /submit - Submit script by content")
        print(f"       GET    /scripts - List running scripts")
        print(f"       GET    /scripts/<name> - Get script status")
        print(f"       DELETE /scripts/<name> - Stop script")
        print(f"       POST   /scripts/kill-all - Kill all running scripts")
        print(f"       GET    /pool/status - Get worker pool status")
        print(f"       POST   /pool/configure - Configure GPU pool")
        print(f"       POST   /pool/start - Start worker pool")
        print(f"       POST   /pool/stop - Stop worker pool")
        print(f"       POST   /pool/restart - Restart worker pool")
        print(f"       GET    /workers/discover - Discover workers")
        print(f"       POST   /workers/add_path - Add path to all workers")
        print(f"       POST   /workers/remove_path - Remove path from all workers")
        print(f"       POST   /server/add_path - Add path to server")
        print(f"       POST   /server/remove_path - Remove path from server")
        print(f"       GET    /server/paths - List server paths")
        print(f"       GET    /server/state - Get server state (deps, active job, workers)")

    def stop(self):
        """Stop the HTTP API server."""
        self._running = False
        print("[DexScaleServerAPI] Stopped")
