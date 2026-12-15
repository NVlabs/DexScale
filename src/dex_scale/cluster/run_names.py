"""Exact experiment/run identities shared by cluster controls and diagnostics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypedDict

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.utils.run_names import matches_run, script_run_name

_RUN_SUFFIX = re.compile(r"_(?P<stamp>[0-9]{8}_[0-9]{6})$")
# CI appends a revision; use it for ordering only after identity is established.
_RUN_CHRONOLOGY = re.compile(r"_(?P<stamp>[0-9]{8}_[0-9]{6})(?:_[0-9a-fA-F]{7,40})?$")


class _NamedScript(TypedDict):
    name: str


class ScriptRecord(_NamedScript, total=False):
    running: bool
    job_id: str


@dataclass
class RunSelection:
    run_name: str
    inventory: list[tuple[str, DexScaleClient, list[ScriptRecord]]]
    failures: list[tuple[str, DexScaleClientError]]


def resolve_cluster_run(
    query: str, clients: dict[str, DexScaleClient], *, newest: bool, require_complete: bool = False
) -> RunSelection:
    """Resolve once across reachable servers before any caller acts on a script.

    Exact run names allow controls on reachable peers. Destructive callers need
    every server's inventory and identity lookup to resolve experiment aliases
    before changing scripts.
    """
    inventory, failures = [], []
    for server, client in clients.items():
        try:
            response = client.list_scripts()
            if response.get("status") == "error":
                raise DexScaleClientError(response.get("message", "Cannot list scripts"), server)
            inventory.append((server, client, response.get("scripts", [])))
        except DexScaleClientError as error:
            failures.append((server, error))
    all_scripts = [script for _, _, scripts in inventory for script in scripts]
    candidates = set()
    if not any(matches_run(script["name"], query) for script in all_scripts):
        resolved = []
        for server, client, scripts in inventory:
            try:
                candidates.update(experiment_runs(client, query, scripts, require_complete=require_complete))
                resolved.append((server, client, scripts))
            except DexScaleClientError as error:
                if error.status_code == 409:
                    raise ValueError(f"Cannot resolve {query!r} on {server}: {error}") from error
                failures.append((server, error))
        if require_complete and failures:
            errors = "; ".join(f"{server}: {error}" for server, error in failures)
            raise ValueError(
                f"Cannot resolve experiment {query!r} across all requested servers: {errors}. "
                "Use an exact run name to target reachable servers."
            )
        inventory = resolved
        all_scripts = [script for _, _, scripts in inventory for script in scripts]
    return RunSelection(resolve_run(query, all_scripts, candidates, newest=newest), inventory, failures)


def experiment_runs(
    client: DexScaleClient, query: str, scripts: list[ScriptRecord], *, require_complete: bool = False
) -> set[str]:
    """Resolve live identity through learner controls, including custom CI names.

    A starting orchestrator may not have its control socket yet. Its standard
    timestamped name still identifies it exactly, without a prefix search. A
    failed control lookup cannot establish uniqueness for destructive callers.
    """
    runs = set()
    for script in scripts:
        run = script_run_name(script["name"])
        suffix = _RUN_SUFFIX.search(run)
        if suffix and run[: suffix.start()] == query:
            runs.add(run)
    if not any(script.get("running") for script in scripts):
        return runs
    try:
        response = client.learner_status(query)
    except DexScaleClientError as exc:
        if exc.status_code == 404 or (exc.status_code == 503 and not require_complete):
            return runs
        if exc.status_code != 409:
            raise
        # The alias is ambiguous. Resolve each running script's authoritative
        # identity so the caller can refuse or select the newest whole run.
        matching_scripts = 0
        for script in scripts:
            if not script.get("running"):
                continue
            try:
                learner = client.learner_status(script["name"])["learner"]
            except DexScaleClientError as lookup_error:
                if lookup_error.status_code == 404 or (lookup_error.status_code == 503 and not require_complete):
                    continue
                raise
            if learner["experiment_name"] == query:
                runs.add(learner["run_name"])
                matching_scripts += 1
        # A 409 reported multiple live matches. Resolve at least those matches;
        # unrelated setup/sync scripts legitimately have no learner controls.
        if matching_scripts < 2:
            raise exc
    else:
        runs.add(response["learner"]["run_name"])
    return runs


def resolve_run(query: str, scripts: list[ScriptRecord], runs: set[str], *, newest: bool) -> str:
    """Select an exact run, or a unique/newest active experiment run.

    Completed runs remain selectable by exact name; logs also fall back to the
    newest completed experiment when none of its runs is active.
    """
    if any(matches_run(script["name"], query) for script in scripts):
        return query
    active = {script_run_name(script["name"]) for script in scripts if script.get("running")}
    candidates = runs & active
    if newest and not candidates:
        candidates = runs
    if not candidates:
        return query
    if len(candidates) > 1 and not newest:
        raise ValueError(f"Experiment {query!r} is ambiguous; use an exact run name: {sorted(candidates)}")

    def chronology(run: str) -> tuple[str, str]:
        suffix = _RUN_CHRONOLOGY.search(run)
        return (suffix.group("stamp") if suffix else "", run)

    return max(candidates, key=chronology)
