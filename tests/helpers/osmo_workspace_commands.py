"""Record OSMO startup commands without fetching repos or installing packages."""

import json
import os
import subprocess
import sys
from pathlib import Path

# Package directories of the checked-out dex branch, by layout: under src/, at the
# checkout root (startup refuses that layout), or nowhere.
DEXTRAH_LAYOUTS = {"src": ["src/dextrah"], "root": ["dextrah"], "none": []}


def main() -> int:
    command = Path(sys.argv[0]).name
    args = sys.argv[1:]
    root = Path(os.environ["OSMO_TEST_ROOT"])
    entry: dict[str, str | bool | list[str] | dict[str, str]] = {"command": command, "args": args, "cwd": os.getcwd()}
    if command == "dex_scale":
        entry["environment"] = {
            key: os.environ[key]
            for key in (
                "DEX_SCALE_DEPS_ROOT",
                "PYTHONUNBUFFERED",
                "NCCL_NET",
                "GLOO_SOCKET_IFNAME",
            )
        }
        if "WANDB_ENTITY" in os.environ:
            entry["environment"]["WANDB_ENTITY"] = os.environ["WANDB_ENTITY"]
        entry["wandb_authenticated"] = os.environ["WANDB_API_KEY"] == "test-wandb-secret"
        entry["pythonpath"] = os.environ.get("PYTHONPATH", "")
    with (root / "commands.jsonl").open("a") as record:
        record.write(json.dumps(entry) + "\n")

    if command == "ibv_devinfo":
        if args == ["-l"]:
            print("1 HCA found:\n\tmlx5_0")
        else:
            print("hca_id: mlx5_0\nport: 1\nstate: PORT_ACTIVE (4)\nlink_layer: InfiniBand")
    elif command == "cat":
        if args[0] == os.environ.get("OSMO_MISSING_CREDENTIAL"):
            print(f"missing credential: {args[0]}", file=sys.stderr)
            return 1
        credentials = {
            "/tmp/wandb/api-key": "test-wandb-secret",
        }
        print(credentials[args[0]])
    elif command == "git":
        real_checkout = os.environ.get("OSMO_REAL_GIT_CHECKOUT")
        if real_checkout and args[:2] == ["-C", real_checkout] and args[2] != "lfs":
            return subprocess.run([os.environ["OSMO_REAL_GIT"], *args], check=False).returncode
        if args[0] == "clone":
            checkout = Path(args[2])
            assert checkout.is_relative_to(root)
            (checkout / ".git").mkdir(parents=True)
            if checkout.name == "fabrics-sim":
                (checkout / "urdfpy_patch.sh").write_text("#!/bin/bash\ngit record-urdfpy-patch\n")
            elif checkout.name == "dex":
                (checkout / "scripts").mkdir()
                (checkout / "scripts/apply_isaac_patches.sh").write_text('#!/bin/bash\ngit record-dex-patch "$@"\n')
                for package in DEXTRAH_LAYOUTS[os.environ.get("OSMO_DEXTRAH_LAYOUT", "src")]:
                    (checkout / package).mkdir(parents=True)
                    (checkout / package / "__init__.py").write_text("")
        elif "apply" in args and os.environ.get("OSMO_PATCH_MISMATCH") == "1":
            return 1
        elif args[0] == "record-dex-patch" and os.environ.get("OSMO_DEX_PATCH_MISMATCH") == "1":
            print("Dex patch does not apply", file=sys.stderr)
            return 1
    elif command in {"python", "uv"}:
        assert args[:3] == ["-m", "pip", "install"] or args[:2] == ["pip", "install"]
        install_paths = [Path(args[index + 1]).name for index, arg in enumerate(args) if arg == "-e"]
        if os.environ.get("OSMO_FAIL_INSTALL") in install_paths:
            print("package installation failed", file=sys.stderr)
            return 12
    elif command not in {"dex_scale", "git-lfs", "apt-get"}:
        raise AssertionError(f"Unexpected command: {command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
