"""Command-line usability: an option that takes another option as its value is caught with a clear
message for every command, notes export picks its format from the file name, and success, error and
answer output use one consistent style."""
from __future__ import annotations

import io
import json
import sys

import pytest
from rich.console import Console

from kinetixai import cli, notes, output


def _main(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["kx", *args])
    monkeypatch.setattr(output, "JSON_ERRORS", False)
    monkeypatch.setattr(output, "_json_error_emitted", False)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    out = capsys.readouterr()
    return exc.value.code, out.out, out.err


@pytest.mark.parametrize("args", [
    ["notes", "export", "-o", "-f", "notes.json"],
    ["notes", "export", "-f", "-o", "notes.json"],
    ["read", "1706.03762", "--ask", "--json"],
    ["read", "1706.03762", "--section", "--figures"],
    ["search", "lora", "--limit", "--json"],
])
def test_option_followed_by_option_is_a_usage_error_with_a_hint(monkeypatch, capsys, args):
    code, out, err = _main(monkeypatch, capsys, *args)
    assert code == 2
    assert "needs a value, but the next word is the option" in err
    assert "hint:" in err and "Traceback" not in err


def test_notes_export_hint_is_the_working_command(monkeypatch, capsys):
    _, _, err = _main(monkeypatch, capsys, "notes", "export", "-o", "-f", "notes.json")
    assert "kx notes export -f json -o notes.json" in " ".join(err.split())


def test_usage_error_is_one_json_object_in_json_mode(monkeypatch, capsys):
    code, out, _ = _main(monkeypatch, capsys, "search", "lora", "--limit", "--json")
    data = json.loads(out)
    assert code == 2 and data["ok"] is False and "--limit" in data["error"] and data["hint"]


@pytest.mark.parametrize("args", [
    ["notes", "add", "1706.03762", "--", "-free lunch"],  # free text after --
    ["read", "1706.03762", "--find", "-free"],
])
def test_text_that_starts_with_a_dash_is_not_mistaken_for_an_option(args):
    assert cli._option_swallows_option(args) is None


def test_negative_numbers_and_equals_form_pass():
    assert cli._option_swallows_option(["search", "x", "--limit", "-1"]) is None
    assert cli._option_swallows_option(["notes", "export", "--out=-f", "-f", "md"]) is None


def test_export_format_follows_the_file_name(tmp_path, monkeypatch, capsys):
    notes.add("1706.03762", "check warmup", page=7)
    monkeypatch.chdir(tmp_path)
    code, out, _ = _main(monkeypatch, capsys, "notes", "export", "-o", "n.json")
    assert code == 0 and "Wrote 1 note (json)" in out
    assert json.loads((tmp_path / "n.json").read_text())["notes"][0]["text"] == "check warmup"
    code, out, _ = _main(monkeypatch, capsys, "notes", "export", "-o", "n.md")
    assert code == 0 and (tmp_path / "n.md").read_text().lstrip().startswith("#")


def test_export_warns_when_format_and_file_name_disagree(tmp_path, monkeypatch, capsys):
    notes.add("1706.03762", "x")
    monkeypatch.chdir(tmp_path)
    code, _, err = _main(monkeypatch, capsys, "notes", "export", "-f", "md", "-o", "n.json")
    assert code == 0 and "warning:" in err and "-f json" in err


def test_a_file_name_given_as_the_paper_gets_a_hint():
    with pytest.raises(notes.NotesError) as exc:
        notes.select(paper="notes.json")
    assert "-o" in str(exc.value)


def test_answer_renders_in_a_panel_with_a_passage_table(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(output, "console", Console(file=buf, width=120))
    output.reader_answer({"answer": "Three rings [1].", "model": "llama3.1:8b", "local": True,
                          "note": "The answer cites no passage: check it against the passages.",
                          "retrieval": "bm25 over the full text",
                          "passages": [{"n": 1, "page": 4, "text": "Ring 1 scores each document."}]})
    text = buf.getvalue()
    assert "Answer" in text and "model llama3.1:8b" in text and "on this machine" in text
    assert "Passages" in text and "p. 4" in text and "Ring 1 scores" in text
    assert "cites no passage" in text and "keyword search (BM25) over the full text" in text


def test_answer_text_cannot_inject_markup(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(output, "console", Console(file=buf, width=120, force_terminal=True))
    output.reader_answer({"answer": "[red]x[/red] \x1b[2J", "model": "[bold]m[/bold]", "local": True,
                          "passages": [{"n": 1, "page": 1, "text": "[link=http://evil]y[/link]"}]})
    text = buf.getvalue()
    assert "\x1b[2J" not in text and "evil" in text and "[red]x[/red]" in text


def test_option_with_nothing_after_it_gets_an_example(monkeypatch, capsys):
    code, _, err = _main(monkeypatch, capsys, "notes", "export", "-o")
    assert code == 2 and "-o needs a value." in err and "kx notes export -o FILE" in err


def test_dash_h_is_text_not_help_and_equals_form_is_offered():
    assert cli._option_swallows_option(["read", "1706.03762", "--find", "-h"]) is None
    msg = cli._option_swallows_option(["notes", "add", "1706.03762", "x", "--quote", "--json"])
    assert msg and "--quote=--json" in msg[1]


def test_upgrade_url_from_the_server_is_escaped():
    import inspect
    src = inspect.getsource(cli)
    assert "Plans: {output.escape(exc.upgrade_url)}" in src


def test_guard_failure_never_stops_a_command(monkeypatch, capsys):
    import typer
    monkeypatch.setattr(typer.main, "get_command", lambda app: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(cli, "app", lambda: (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setattr(cli.updates, "maybe_print", lambda: None)
    code, _, err = _main(monkeypatch, capsys, "version")
    assert code == 0 and "boom" not in err and "Traceback" not in err


def test_text_starting_with_a_dash_gets_the_double_dash_hint():
    msg = cli._option_swallows_option(["notes", "add", "1706.03762", "-based methods look promising"])
    assert msg and "starts with a dash" in msg[0] and "--" in msg[1]
    assert cli._option_swallows_option(["notes", "add", "1706.03762", "--", "-based methods"]) is None


def test_equals_hint_only_for_text_options():
    msg = cli._option_swallows_option(["search", "lora", "--limit", "--json"])
    assert msg and "=" not in msg[1]
