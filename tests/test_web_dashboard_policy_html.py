"""Policy metadata is untrusted text, including arbitrary W&B Best bucket names."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from dex_scale.cluster.commands.web_dashboard import _HTML


@pytest.mark.parametrize(
    "scenario",
    [
        "player-recovery",
        "player-setup-selection",
        "player-setup-empty",
        "player-setup-retry",
        "evaluation-error",
        "evaluation-links",
    ],
)
def test_dashboard_errors_and_links(scenario: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript rendering test requires Node.js")
    result = subprocess.run(
        [node, str(Path(__file__).parent / "javascript" / "dashboard_errors.cjs"), scenario],
        input=_HTML,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("url", ["javascript:alert(1)", "https://wandb.ai/example-entity/test/runs/example"])
@pytest.mark.parametrize("picked", [None, '<img src=x onerror="alert(1)">'])
def test_policy_table_escapes_metadata_and_refuses_script_links(picked: str | None, url: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript rendering test requires Node.js")
    payload = '<img src=x onerror="alert(1)">'
    row = {
        "name": payload,
        "task": payload,
        "at_iter": payload,
        "checkpoint": payload,
        "wandb_url": url,
        "metrics": {"custom/" + payload: payload},
        "best": {"picked": picked, "scores": {payload: 1.0}},
        "trained_on": {"branch": payload, "commit": payload, "date": payload},
    }
    script = _HTML.split("function loadPolicies(){", 1)[1].split("function loadHistory(", 1)[0]
    javascript = (
        "const cells = {};\n"
        "global.document = {getElementById: k => cells[k] ||= {}};\n"
        f"global.fetch = async () => ({{json: async () => ({{policies: [{json.dumps(row)}]}})}});\n"
        "function loadPolicies(){" + script + "\nloadPolicies();\n"
        "setImmediate(() => process.stdout.write(cells['policies-tbl'].innerHTML));\n"
    )
    result = subprocess.run([node], input=javascript, text=True, capture_output=True, check=True, timeout=10)
    assert "<img" not in result.stdout
    assert "javascript:" not in result.stdout
    assert "&lt;img" in result.stdout
    assert "🏆 &lt;img" in result.stdout
    if url.startswith("https:"):
        assert f'href="{url}"' in result.stdout


def test_tasks_metadata_is_data_not_inline_javascript():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required")
    payload = "');alert(1);//\"<img>"
    task = {
        "task": payload,
        "registered_by": [payload],
        "policies": [{"name": payload, "checkpoint": payload, "wandb_url": "javascript:alert(1)"}],
    }
    script = _HTML.split("function esc(x)", 1)[1].split("function playFromLibrary", 1)[0]
    javascript = (
        "const cells = {}; global.document = {getElementById: k => cells[k] ||= "
        '{value:"",querySelectorAll:()=>[]}};\nfunction esc(x)'
        + script
        + "\nrenderTasks("
        + json.dumps({"tasks": [task]})
        + ");\n"
        'process.stdout.write(cells["tasks-tbl"].innerHTML);'
    )
    result = subprocess.run([node], input=javascript, text=True, capture_output=True, check=True, timeout=10)
    assert "onclick=" not in result.stdout
    assert "javascript:" not in result.stdout
    assert "<img>" not in result.stdout


@pytest.mark.parametrize("picker", ["plPickLibrary", "playFromLibrary"])
@pytest.mark.parametrize("setup", ["setup.py", ""])
def test_policy_selection_clears_previous_task_overrides(picker: str, setup: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript rendering test requires Node.js")
    script = f"function {picker}(" + _HTML.split(f"function {picker}(", 1)[1].split("\nfunction ", 1)[0]
    javascript = (
        "const cells = {};\n"
        "global.document = {getElementById: k => cells[k] ||= {value: '', click() {}}};\n"
        "global.window = {scrollTo() {}};\n"
        "function plInit() {}\n"
        f"const _plLibrary = [{{checkpoint: 'next.pth', task: 'NextTask', setup_scripts: {json.dumps([setup] if setup else [])}}}];\n"
        "document.getElementById('pl-lib').value = '0';\n"
        "document.getElementById('pl-env').value = 'env.command_x=1';\n"
        "document.getElementById('pl-setup').value = 'old.py';\n"
        "document.getElementById('pl-video').value = 'sensor:old:rgb';\n"
        + script
        + f"\n{picker}('next.pth', 'NextTask', {json.dumps(setup)});\n"
        "process.stdout.write(JSON.stringify(Object.fromEntries(\n"
        "  ['pl-ckpt', 'pl-task', 'pl-env', 'pl-setup', 'pl-video', 'pl-lib'].map(k => [k, cells[k].value]))));\n"
    )
    result = subprocess.run([node], input=javascript, text=True, capture_output=True, check=True, timeout=10)
    assert json.loads(result.stdout) == {
        "pl-ckpt": "next.pth",
        "pl-task": "NextTask",
        "pl-env": "",
        "pl-setup": setup,
        "pl-video": "",
        "pl-lib": "" if picker == "playFromLibrary" else "0",
    }


def test_play_sends_overrides_without_persisting_them() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript rendering test requires Node.js")
    script = "function plPlay(" + _HTML.split("function plPlay(", 1)[1].split("\nfunction ", 1)[0]
    javascript = (
        """
const saved = {}, sent = [];
global.document = {getElementById: id => ({value: id === 'pl-env' ? 'env.seed=7' : '', checked: false})};
global.localStorage = {setItem: (key, value) => saved[key] = value};
global.fetch = (url, options) => {sent.push(JSON.parse(options.body)); return new Promise(() => {});};
"""
        + script
        + """
plPlay();
process.stdout.write(JSON.stringify({saved, body: sent[0]}));
"""
    )
    result = subprocess.run([node], input=javascript, text=True, capture_output=True, check=True, timeout=10)
    output = json.loads(result.stdout)
    assert output["body"]["env_overrides"] == "env.seed=7"
    assert "dex.pl-env" not in output["saved"]
    assert "dex.pl-video" not in output["saved"]


@pytest.mark.parametrize("field", ["pl-env", "pl-video"])
def test_player_init_does_not_restore_saved_task_overrides(field):
    node = shutil.which("node")
    if node is None:
        pytest.skip("JavaScript rendering test requires Node.js")
    script = "function plInit(" + _HTML.split("function plInit(", 1)[1].split("\nfunction ", 1)[0]
    javascript = """
const cells = {};
global.window = {};
global.document = {getElementById: k => cells[k] ||= {value: ''}};
global.localStorage = {getItem: k => k === 'dex.pl-env' ? 'env.seed=999' : null};
global.fetch = () => new Promise(() => {});
""".replace("pl-env", field) + script + "\nplInit(); process.stdout.write(JSON.stringify(cells));"
    result = subprocess.run([node], input=javascript, text=True, capture_output=True, check=True, timeout=10)
    assert json.loads(result.stdout).get(field, {}).get("value", "") == ""
