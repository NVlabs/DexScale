# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale dashboard`` — live terminal dashboard for cluster monitoring."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError


def _query_server(server: str) -> tuple[str, Optional[dict]]:
    """Query a server's state (metrics included in active_jobs)."""
    try:
        client = DexScaleClient(server, timeout=5)
        data = client.server_state()
        return server, data
    except DexScaleClientError:
        return server, None


def _fmt_fps(v):
    if v >= 1e6:
        return f"{v/1e6:.1f}M"
    elif v >= 1000:
        return f"{v/1e3:.0f}k"
    return str(v)


def _progress_bar(progress: float, width: int = 20) -> str:
    filled = int(progress * width)
    return "█" * filled + "░" * (width - filled)


def run_dashboard(servers: list[str], refresh: int = 5):
    """Run a live-updating terminal dashboard."""
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    console = Console()

    def _build_display() -> Panel:
        results = {}
        with ThreadPoolExecutor(max_workers=len(servers)) as pool:
            futures = {pool.submit(_query_server, s): s for s in servers}
            for f in futures:
                server, data = f.result()
                results[server] = data

        # Build main jobs table
        jobs_table = Table(
            show_header=True,
            header_style="bold cyan",
            expand=True,
            padding=(0, 1),
            title_style="bold",
        )
        jobs_table.add_column("Job", style="bold white", min_width=20)
        jobs_table.add_column("Server", style="dim")
        jobs_table.add_column("Tasks")
        jobs_table.add_column("GPUs", justify="center", style="magenta")
        jobs_table.add_column("Progress", min_width=30)
        jobs_table.add_column("Reward", justify="right", style="green bold")
        jobs_table.add_column("FPS", justify="right", style="cyan")

        busy_count = 0
        idle_count = 0
        unreachable_count = 0
        total_fps = 0

        for server in servers:
            data = results.get(server)

            if data is None:
                unreachable_count += 1
                continue

            claims = data.get("worker_claims", {})
            jobs = data.get("active_jobs", [])
            scripts = data.get("running_scripts", [])

            # A run owns claims under its timestamped name, not its experiment label.
            seen = set()
            represented_claims = set()
            unique_jobs = []
            for j in jobs:
                run = j.get("run_name") or j.get("name") or j.get("experiment_name")
                represented_claims.update((run, j.get("name"), j.get("experiment_name")))
                if run not in seen:
                    seen.add(run)
                    unique_jobs.append(j)

            if unique_jobs or claims or scripts:
                busy_count += 1
            else:
                workers_total = data.get("workers_total", 0)
                workers_avail = data.get("workers_available", 0)
                if workers_avail < workers_total:
                    idle_count += 1  # starting
                else:
                    idle_count += 1

            for j in unique_jobs:
                exp_name = j.get("run_name") or j.get("experiment_name") or j.get("name", "?")
                task_counts = j.get("task_rollout_counts", {})
                task_str = ", ".join(f"{t} ({c})" for t, c in task_counts.items()) or "—"
                owners = {j.get("run_name"), j.get("name"), j.get("experiment_name")}
                job_gpus = [g for g, jn in claims.items() if jn in owners]
                gpu_str = ",".join(str(g) for g in job_gpus) if job_gpus else "—"

                # Metrics from metrics.json (embedded in job by /server/state)
                m = j.get("metrics", {})
                iteration = m.get("iteration", 0)
                max_iter = m.get("max_iterations", 0)
                progress = m.get("progress", 0)
                reward = m.get("reward")
                fps = m.get("fps", 0)
                total_fps += fps

                # Progress bar with iteration count
                if max_iter > 0:
                    bar = _progress_bar(progress)
                    progress_str = f"{bar} {iteration}/{max_iter}"
                else:
                    progress_str = "—"

                reward_str = f"{reward:.1f}" if reward is not None else "—"
                if m.get("reward_nonfinite"):
                    reward_str = "[red]Non-finite[/red]"
                if reward is not None or m.get("reward_nonfinite"):
                    observed_at = m.get("reward_timestamp")
                    age = "unknown age" if observed_at is None else f"{max(0, int(time.time() - observed_at))}s ago"
                    reward_str += f"\n[dim]{age}[/dim]"
                fps_str = _fmt_fps(fps) if fps else "—"

                jobs_table.add_row(
                    exp_name, server, task_str, gpu_str,
                    progress_str, reward_str, fps_str,
                )

            # Show starting jobs (claimed but no orchestrator.json)
            claimed_without_job = set(claims.values()) - represented_claims
            for name in claimed_without_job:
                job_gpus = [g for g, jn in claims.items() if jn == name]
                jobs_table.add_row(
                    name, server, "—", ",".join(str(g) for g in job_gpus),
                    Text("starting...", style="yellow"), "—", "—",
                )

        # Servers summary table
        servers_table = Table(
            show_header=True,
            header_style="bold cyan",
            expand=True,
            padding=(0, 1),
        )
        servers_table.add_column("Server", style="dim", min_width=18)
        servers_table.add_column("Workers", justify="center")
        servers_table.add_column("Status", justify="center")

        for server in servers:
            data = results.get(server)
            if data is None:
                servers_table.add_row(server, "—", Text("✗ unreachable", style="red"))
                continue

            wt = data.get("workers_total", 0)
            wa = data.get("workers_available", 0)
            claims = data.get("worker_claims", {})
            jobs = data.get("active_jobs", [])
            scripts = data.get("running_scripts", [])

            if jobs or claims or scripts:
                status = Text("● busy", style="green")
            elif wa < wt:
                status = Text("◐ starting", style="yellow")
            else:
                status = Text("○ idle", style="blue")

            servers_table.add_row(server, f"{wa}/{wt}", status)

        # Summary line
        total = len(servers)
        summary = Text()
        summary.append(f" {total} servers", style="bold")
        summary.append("  ")
        summary.append(f"● {busy_count} busy", style="green")
        summary.append("  ")
        summary.append(f"○ {idle_count} idle", style="blue")
        if unreachable_count:
            summary.append("  ")
            summary.append(f"✗ {unreachable_count} down", style="red")
        if total_fps:
            summary.append("  │  ")
            summary.append(f"Total FPS: {_fmt_fps(total_fps)}", style="cyan bold")

        content = Group(
            jobs_table,
            Text(""),
            servers_table,
            Text(""),
            summary,
        )

        return Panel(
            content,
            title="[bold white] DexScale Cluster [/bold white]",
            subtitle=f"[dim]refreshing every {refresh}s  •  Ctrl+C to exit[/dim]",
            border_style="bright_blue",
            padding=(1, 2),
        )

    try:
        with Live(_build_display(), console=console, refresh_per_second=0.5) as live:
            while True:
                time.sleep(refresh)
                live.update(_build_display())
    except KeyboardInterrupt:
        console.print("\n[dim]Dashboard stopped.[/dim]")
