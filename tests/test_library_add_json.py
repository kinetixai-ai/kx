"""`kx library add --json` prints exactly one JSON document and fails when anything failed.

Run through the real console entry point in a subprocess, because the --json error mode is switched
on in cli.main() from argv, which CliRunner does not go through. Before this fix a bad reference
printed the generic {"ok": false} error object and then the command's own result object, so stdout
was two JSON documents and could not be parsed; and a mix of good and bad references exited 0.
No network: the bad reference is rejected before any request, and the good ones come from the
offline --from-file fixture.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "papers.json"


def _kx(tmp_path, *args):
    # The whole environment minus kx's own variables, as the other subprocess tests do: Windows
    # Python needs SYSTEMROOT, APPDATA and the like to start, and a bare environment printed nothing.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KX_", "KINETIXAI_", "OLLAMA_"))}
    env.update({
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "KX_CONFIG_DIR": str(tmp_path / "config"),
        "KX_DATA_DIR": str(tmp_path / "data"),
        "KX_NO_KEYRING": "1",
        "KX_NO_UPDATE_CHECK": "1",
        "KX_OFFLINE": "1",
        "PYTHONIOENCODING": "utf-8",
        "NO_COLOR": "1",
    })
    r = subprocess.run([sys.executable, "-m", "kinetixai", *args], capture_output=True, text=True, env=env, timeout=60)
    assert r.stdout.strip(), f"kx printed nothing (exit {r.returncode}); stderr:\n{r.stderr}"
    return r


def test_one_bad_ref_prints_one_json_document_and_fails(tmp_path):
    r = _kx(tmp_path, "library", "add", "not-an-id", "--json")
    doc = json.loads(r.stdout)  # raises if stdout holds more than one document
    assert r.returncode == 1, r.stdout + r.stderr
    assert doc["ok"] is False
    assert doc["added"] == [] and len(doc["failed"]) == 1 and doc["failed"][0]["ref"] == "not-an-id"
    assert "not-an-id" in r.stderr  # the human message still goes to stderr


def test_mixed_good_and_bad_refs_report_both_in_one_document_and_fail(tmp_path):
    r = _kx(tmp_path, "library", "add", "--from-file", str(FIXTURE), "not-an-id", "--json")
    doc = json.loads(r.stdout)
    assert r.returncode == 1, "a partial failure must not exit 0"
    assert doc["ok"] is False
    assert len(doc["added"]) == 3 and len(doc["failed"]) == 1


def test_all_good_refs_succeed_with_ok_true(tmp_path):
    r = _kx(tmp_path, "library", "add", "--from-file", str(FIXTURE), "--json")
    doc = json.loads(r.stdout)
    assert r.returncode == 0, r.stderr
    assert doc["ok"] is True and len(doc["added"]) == 3 and doc["failed"] == []


def test_a_usage_error_still_prints_the_generic_error_object(tmp_path):
    # Not a per-reference failure: the command never ran, so the generic object is right.
    r = _kx(tmp_path, "library", "add", "--json")
    doc = json.loads(r.stdout)
    assert r.returncode == 2 and doc == {"ok": False, "error": doc["error"]}
