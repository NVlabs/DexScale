# Downloading OSMO Datasets at Runtime

**Pull an OSMO dataset onto a running dex_server, without resubmitting the workflow.**

- **Duration**: 5 minutes
- **Prerequisites**: A running dex_server you can reach via `dex_scale status`

---

## The command

```bash
dex_scale osmo dataset my-dataset \
    --uri s3://bucket/my-dataset/ \
    --servers localhost:8010 \
    --symlink_to /dex_ws/my-project/data/my-dataset \
    --symlink_subpath data
```

Runs `osmo data download` with OSMO CLI 6.4.x inside the container and creates the requested symlink. Supply the storage URI explicitly: OSMO 6.4 no longer resolves service-side dataset names. Experiment `OsmoDataset` and `DepDataset` declarations likewise require `uri="s3://bucket/my-dataset/"` alongside the local `name`.

The runner records the URI in `.dex_scale_download_source` before the first transfer. Every invocation runs `osmo data download --resume`: OSMO checksums existing files and skips matching copies, while missing or changed files are downloaded. Old `.dex_scale_download_complete` files are ignored. A directory recorded under another URI, or holding data with no source record, is refused: choose a new name or remove that directory. Keep the source URI immutable while cached. Experiment declarations that share a target and name share one download; giving them different URIs fails setup. Separate commands that start runners for one directory on a server take turns through `.dex_scale_download_lock`: a later runner waits for the transfer in progress, then resumes from the same URI or refuses another source.

OSMO 6.4 can report `Download Failed on files` while exiting zero. A successful command exit, including during experiment setup, does not verify that every file arrived. Check the OSMO transfer report in the script logs and rerun the same command to retry failed files. Requested symlink targets must exist before links are created; that check does not verify the contents of those directories.

---

## Flags

| Flag | Purpose |
|------|---------|
| `<name>` *(positional)* | Local dataset directory name. |
| `--uri URI` | **Required.** Storage source, e.g. `s3://bucket/my-dataset/`. |
| `--servers HOST:PORT ...` | **Required.** Which dex_server(s) get the dataset. No auto-pick — the dataset must land on the server that will read it. |
| `--target PARENT_DIR` | Where the dataset lands. The runner places the content in a `<name>/` sub-folder, so the final path is `<target>/<name>/...`. Defaults to `/workspace`. |
| `--symlink_to PATH` | Create a symlink at this absolute path, without `..` components, pointing at the downloaded data. |
| `--symlink_subpath SUB` | Relative sub-path without `..` inside `<target>/<name>/`. Point the symlink here instead of the dataset root when useful content is in a sub-folder. |
| `--wait SECONDS` | Wait this many seconds after submission (does not verify completion). |

---

## Resulting layout

After the command above:

```
/workspace/my-dataset/      ← local dataset directory
└── data/                             ← (matches --symlink_subpath)
    └── files, ...

/dex_ws/my-project/data/my-dataset
  → /workspace/my-dataset/data
```

If you don't need the `data/` sub-folder hop, drop `--symlink_subpath` and the symlink points straight at the dataset root.

---

## Multi-server

Same dataset on multiple servers — just list them:

```bash
dex_scale osmo dataset <name> --uri s3://bucket/data/ --servers localhost:8001 localhost:8002 ...
```

---

## When NOT to use this

Dextrah distillation textures and backgrounds arrive as asset trees declared by the training recipes.

Data known at workflow submit time belongs in the workflow YAML's own inputs instead. The `dataset:` input that `scripts/osmo/dex_server_run.yaml` declares for its assets is resolved by the OSMO service, not by this command, so it does not take the storage-URI form above. This command provisions **already-running** servers.

---

## Tracking + troubleshooting

```bash
# Was the download script dispatched?
dex_scale status --servers localhost:8010

# Watch progress (download writes progress to stderr — that's normal, not an error)
dex_scale logs osmo_dataset_<name>_0 --servers localhost:8010 --tail 200
```

**Symlink shows up but `cd` into it fails** → mismatch between `--symlink_subpath` and the dataset's actual layout. Run `ls -lah /workspace/<name>/` on the server to see what the OSMO CLI actually produced.

**`osmo: command not found` in script logs** → OSMO CLI isn't installed in this container. Re-submit the workflow with `nv-osmo` in the install step.


## Downloads during setup

`dex_scale setup` handles servers in order. On each server, it submits the declared datasets
one after another and then monitors those downloads concurrently. Healthy downloads have no
elapsed-time cutoff; a large transfer can finish even when it takes more than 30 minutes.
Consecutive unreachable status polls fail after three minutes and report the outcome as unknown.
Restore the server connection and inspect the named script before retrying.
A failed download or Ctrl-C stops the sibling downloads that setup started, using their
server-assigned job identities. If an older server accepts a script without a job identity,
setup still monitors it and prints a warning that automatic cleanup is unavailable. Inspect
or stop that script explicitly before retrying; update dex-scale and restart the server to enable
automatic cleanup. Cleanup runs across servers concurrently and sends each identity-fenced stop
once; a lost reply is checked through its cleanup receipt. A script removed from the server while
setup waits is reported immediately instead of waiting for a timeout. Ctrl-C during submission
prints the script/server to inspect because the server may have accepted it without a reply.
