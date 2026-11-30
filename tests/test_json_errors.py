"""With --json, failures must still be machine-readable on stdout."""
import json
import os
import subprocess
import sys

import pytest


def _kx(tmp_path, *args, stdin=None):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), NO_COLOR="1")
    for k in ("KX_TOKEN", "KINETIXAI_TOKEN"):
        env.pop(k, None)
    return subprocess.run([sys.executable, "-m", "kinetixai.cli", *args], capture_output=True,
                          text=True, env=env, input=stdin, timeout=120)


@pytest.mark.parametrize("args,stdin", [
    (["config", "get", "no_such_setting", "--json"], None),
    (["config", "set", "no_such_setting", "1", "--json"], None),
    (["library", "remove", "999999", "--json"], None),
    (["login", "--token-stdin", "--json"], "not-a-kx-token\n"),
])
def test_errors_are_json_with_json_flag(tmp_path, args, stdin):
    r = _kx(tmp_path, *args, stdin=stdin)
    assert r.returncode != 0
    doc = json.loads(r.stdout)
    assert doc["ok"] is False and doc["error"]
    assert "error:" in r.stderr  # human message still on stderr


def test_errors_stay_plain_without_json_flag(tmp_path):
    r = _kx(tmp_path, "config", "get", "no_such_setting")
    assert r.returncode != 0
    assert r.stdout.strip() == ""
    assert "error:" in r.stderr


def test_json_after_double_dash_is_not_a_flag(tmp_path):
    r = _kx(tmp_path, "config", "get", "no_such_setting", "--", "--json")
    assert r.returncode != 0
