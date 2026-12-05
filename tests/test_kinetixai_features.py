"""kx 0.3: the kinetixai.ai features (Research Radar, explainer, venues,
researchers, Primers, Atlas, My Paper Lab), the dated feeds behind them,
offline behaviour, exit codes, diagnostics and the update notice.

Every test runs offline: HTTP goes to a mock of kinetixai.ai and OpenAlex.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from typer.testing import CliRunner

from kinetixai import auth, cli, exitcodes, feeds, mcp_server, updates

runner = CliRunner()
NOW = datetime.now(timezone.utc)
TOKEN = "kx_" + "a" * 43


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def envelope(kind: str, data: list, **extra) -> dict:
    out = {"schema": "kx/v1", "kind": kind, "generated_at": iso(NOW), "as_of": iso(NOW - timedelta(hours=3)),
           "refresh_hours": 12, "sources": [{"name": "Test source", "url": "https://example.org", "fetched_at": iso(NOW)}],
           "count": len(data), "data": data}
    out.update(extra)
    return out


PAPERS = envelope("papers", [
    {"arxiv_id": "2612.00001", "title": "Agents that plan with tools", "authors": "A. Author", "abstract": "Tool use.",
     "published": "2026-12-03", "area": "agentic-ai", "area_label": "Agentic AI", "upvotes": 40,
     "arxiv_url": "https://arxiv.org/abs/2612.00001", "hf_url": "https://huggingface.co/papers/2612.00001"},
    {"arxiv_id": "2612.00002", "title": "Faster vision transformers", "authors": "B. Author", "abstract": "ViT.",
     "published": "2026-12-02", "area": "vision", "area_label": "Computer Vision", "upvotes": 12,
     "arxiv_url": "https://arxiv.org/abs/2612.00002", "hf_url": "https://huggingface.co/papers/2612.00002"},
], areas=[{"id": "agentic-ai", "label": "Agentic AI", "desc": "Agents", "count": 1},
          {"id": "vision", "label": "Computer Vision", "desc": "Images", "count": 1}],
   page="https://kinetixai.ai/research/")


def venue(acr, days, rank="A*", tags=("Machine Learning",)):
    nxt = None
    if days is not None:
        due = NOW + timedelta(days=days)
        nxt = {"title": f"{acr} 2027", "submission": due.date().isoformat(), "submission_at": iso(due),
               "timezone": "AoE", "abstract_deadline": None, "start": "2027-07-01", "end": "2027-07-05",
               "location": "Vienna", "cfp_url": f"https://{acr.lower()}.example/cfp", "source": "mlciv ai-deadlines",
               "source_url": "https://mlciv.com/ai-deadlines/"}
    return {"id": acr.lower(), "acronym": acr, "name": f"{acr} conference", "rank": rank, "tags": list(tags),
            "url": f"https://{acr.lower()}.example", "typical_acceptance": 0.25, "submission_months": [1],
            "conference_months": [7], "note": None, "next": nxt}


VENUES = envelope("venues", [venue("ICML", 40), venue("ACL", 10, "A*", ("NLP",)), venue("OLDCONF", -5),
                             venue("NODATE", None, "B")], dated=3)
PRIMERS = envelope("primers", [{"slug": "trifleetrca", "title": "TriFleetRCA", "subtitle": "RCA", "blurb": "Eight pages.",
                                "category": "mlops", "level": "Research", "pages": 8, "free_pages": 2, "price": "₹999",
                                "tags": ["AIOps"], "url": "https://kinetixai.ai/primers/trifleetrca/", "buy_url": None}])
ATLAS = envelope("atlas", [{"slug": "machine-learning", "title": "Machine Learning", "track": "foundations",
                            "track_label": "Foundations", "level": "Core", "pages": 50, "free_pages": 2,
                            "price": "₹1,999", "tags": ["SVM"], "url": "https://kinetixai.ai/atlas/machine-learning/"}],
                 tracks=[{"id": "foundations", "label": "Foundations"}], atlas_pass={"title": "Atlas Pass", "price": "₹9,999"})
FEEDS = {"papers": PAPERS, "venues": VENUES, "primers": PRIMERS, "atlas": ATLAS,
         "index": {"schema": "kx/v1", "kind": "index", "generated_at": iso(NOW), "min_cli": "0.3.0", "feeds": {}}}


def site(extra=None):
    """A handler that serves the feeds (with ETags) and any extra routes."""
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if extra:
            r = extra(req)
            if r is not None:
                return r
        if path.startswith("/data/v1/") and path.endswith(".json"):
            kind = path.rsplit("/", 1)[1][:-5]
            if kind not in FEEDS:
                return httpx.Response(404)
            tag = f'"{kind}-1"'
            if req.headers.get("if-none-match") == tag:
                return httpx.Response(304, headers={"etag": tag})
            return httpx.Response(200, json=FEEDS[kind], headers={"etag": tag})
        return httpx.Response(404)
    return handler


def run(*args):
    return runner.invoke(cli.app, list(args))


# ── feeds: cache, revalidation, offline, schema ──────────────────────────

def test_feed_is_cached_and_revalidated_with_etag(mock_http, monkeypatch):
    seen = mock_http(site())
    a = feeds.get("papers")
    assert a["_kx"]["cached"] is False and a["count"] == 2
    b = feeds.get("papers")  # inside the fresh window: no request at all
    assert b["_kx"]["cached"] is True and len(seen) == 1
    monkeypatch.setattr(feeds, "_now", lambda: datetime.now().timestamp() + feeds.FRESH_SECONDS + 5)
    c = feeds.get("papers")  # stale local copy: revalidated, 304
    assert len(seen) == 2 and seen[-1].headers["if-none-match"] == '"papers-1"' and c["_kx"]["cached"] is True


def test_site_down_uses_the_saved_copy_and_says_so(mock_http):
    mock_http(site())
    feeds.get("venues")
    mock_http(lambda r: httpx.Response(503))
    res = run("venues", "deadlines", "--refresh")
    assert res.exit_code == 0 and "ACL" in res.stdout
    assert "saved on this machine" in res.stderr


def test_offline_without_a_saved_copy_is_a_clear_network_error(mock_http):
    mock_http(site())
    res = run("radar", "--offline")
    assert res.exit_code == exitcodes.NETWORK and "Run it once online" in res.stderr


def test_kx_offline_env_and_flag_use_the_cache(mock_http, monkeypatch):
    seen = mock_http(site())
    assert run("radar").exit_code == 0
    n = len(seen)
    monkeypatch.setenv("KX_OFFLINE", "1")
    assert run("radar", "--refresh").exit_code == 0 and len(seen) == n


def test_old_site_without_feeds_says_what_is_missing(mock_http):
    mock_http(lambda r: httpx.Response(404))
    res = run("primers", "list")
    assert res.exit_code == exitcodes.NOT_FOUND and "/data/v1/primers.json was not found" in res.stderr


def test_a_newer_schema_asks_to_upgrade_instead_of_misreading(mock_http):
    newer = dict(PAPERS, schema="kx/v2")
    mock_http(lambda r: httpx.Response(200, json=newer))
    res = run("radar")
    assert res.exit_code == exitcodes.NETWORK and "pipx upgrade kinetixai" in res.stderr


def test_freshness_flags_data_older_than_twice_the_refresh_period():
    old = dict(PAPERS, as_of=iso(NOW - timedelta(hours=30)))
    assert feeds.freshness(old)["stale"] is True
    assert feeds.freshness(PAPERS)["stale"] is False and 2.5 < feeds.freshness(PAPERS)["age_hours"] < 3.5


def test_min_cli_warning():
    assert feeds.min_cli_warning({"min_cli": "0.3.0"}) is None
    assert "upgrade" in feeds.min_cli_warning({"min_cli": "9.0.0"}).lower()


def test_cache_info_and_clear(mock_http):
    mock_http(site())
    run("atlas", "list")
    info = json.loads(run("cache", "info", "--json").stdout)
    atlas = next(f for f in info["feeds"] if f["feed"] == "atlas")
    assert atlas["cached"] and atlas["count"] == 1
    assert json.loads(run("cache", "clear", "--json").stdout)["removed_files"] >= 2
    assert not next(f for f in json.loads(run("cache", "info", "--json").stdout)["feeds"] if f["feed"] == "atlas")["cached"]


# ── Research Radar ───────────────────────────────────────────────────────

def test_radar_json_is_dated_and_sourced(mock_http):
    mock_http(site())
    out = json.loads(run("radar", "--json").stdout)
    assert out["schema"] == "kx/v1" and out["as_of"] == PAPERS["as_of"] and out["sources"][0]["name"] == "Test source"
    assert [p["arxiv_id"] for p in out["data"]] == ["2612.00001", "2612.00002"]
    assert out["freshness"]["stale"] is False


def test_radar_filters_and_prints_the_date(mock_http):
    mock_http(site())
    res = run("radar", "--area", "vision")
    assert res.exit_code == 0 and "Faster vision" in res.stdout and "Agents that plan" not in res.stdout
    assert "as of" in res.stderr and "source: Test source" in res.stderr
    words = json.loads(run("radar", "tools", "--json").stdout)
    assert [p["arxiv_id"] for p in words["data"]] == ["2612.00001"]


def test_radar_unknown_area_is_a_usage_error(mock_http):
    mock_http(site())
    res = run("radar", "--area", "astrology")
    assert res.exit_code == exitcodes.USAGE and "Areas: agentic-ai, vision" in res.stderr


def test_radar_areas_and_hidden_trending_alias(mock_http):
    mock_http(site())
    assert "agentic-ai" in run("radar", "--areas").stdout
    assert json.loads(run("trending", "--json").stdout)["count"] == 2


# ── Venues ───────────────────────────────────────────────────────────────

def test_deadlines_are_soonest_first_and_skip_passed_and_undated(mock_http):
    mock_http(site())
    out = json.loads(run("venues", "deadlines", "--json").stdout)
    assert [v["acronym"] for v in out["data"]] == ["ACL", "ICML"]
    assert out["data"][0]["status"] == "open" and out["data"][0]["days_left"] in (9, 10)
    assert out["data"][0]["next"]["timezone"] == "AoE" and out["data"][0]["next"]["source"] == "mlciv ai-deadlines"
    within = json.loads(run("venues", "deadlines", "--within", "20", "--json").stdout)
    assert [v["acronym"] for v in within["data"]] == ["ACL"]


def test_venue_list_all_includes_passed_and_undated(mock_http):
    mock_http(site())
    out = json.loads(run("venues", "list", "--all", "--json").stdout)
    status = {v["acronym"]: v["status"] for v in out["data"]}
    assert status == {"ACL": "open", "ICML": "open", "OLDCONF": "passed", "NODATE": "no date yet"}
    assert [v["acronym"] for v in json.loads(run("venues", "list", "nlp", "--json").stdout)["data"]] == ["ACL"]


def test_venue_show_names_the_source_and_unknown_is_6(mock_http):
    mock_http(site())
    res = run("venues", "show", "acl")
    assert res.exit_code == 0 and "mlciv" in res.stdout and "AoE" in res.stdout
    assert run("venues", "show", "nowhere").exit_code == exitcodes.NOT_FOUND


# ── Primers and Atlas ────────────────────────────────────────────────────

def test_primers_and_atlas_catalogues(mock_http):
    mock_http(site())
    assert "trifleetrca" in run("primers", "list").stdout
    show = run("atlas", "show", "machine-learning")
    assert show.exit_code == 0 and "50 pages, first 2 free" in show.stdout and "atlas/machine-learning" in show.stdout
    out = json.loads(run("atlas", "list", "--track", "foundations", "--json").stdout)
    assert out["count"] == 1 and out["atlas_pass"]["title"] == "Atlas Pass"
    assert run("primers", "show", "nope").exit_code == exitcodes.NOT_FOUND


# ── Researchers (OpenAlex, never the ORCID API directly) ─────────────────

AUTHOR = {"id": "https://openalex.org/A5023888391", "display_name": "Ada Researcher",
          "orcid": "https://orcid.org/0000-0002-1825-0097", "works_count": 42, "cited_by_count": 1234,
          "summary_stats": {"h_index": 17}, "last_known_institutions": [{"display_name": "IIT Jodhpur"}],
          "topics": [{"display_name": "Retrieval-augmented generation"}]}


def test_authors_find_by_orcid_goes_through_openalex(mock_http):
    seen = mock_http(lambda r: httpx.Response(200, json={"results": [AUTHOR]}))
    out = json.loads(run("authors", "find", "0000-0002-1825-0097", "--json").stdout)
    r = out["researchers"][0]
    assert r["name"] == "Ada Researcher" and r["h_index"] == 17 and r["orcid"] == "0000-0002-1825-0097"
    assert out["source"] == "OpenAlex" and out["fetched_at"]
    assert all(req.url.host == "api.openalex.org" for req in seen)
    assert seen[0].url.params["filter"] == "orcid:https://orcid.org/0000-0002-1825-0097"


def test_authors_find_by_name_and_works(mock_http):
    def handler(req):
        if req.url.path == "/authors":
            return httpx.Response(200, json={"results": [AUTHOR]})
        assert req.url.params["filter"] == "author.id:A5023888391"
        return httpx.Response(200, json={"results": [{"display_name": "A paper", "publication_year": 2026}]})
    mock_http(handler)
    human = run("authors", "find", "Ada Researcher")
    assert "h-index 17" in human.stdout and "IIT Jodhpur" in human.stdout and "OpenAlex" in human.stderr
    out = json.loads(run("authors", "works", "Ada Researcher", "--json").stdout)
    assert out["works"][0]["title"] == "A paper" and out["researcher"]["openalex_id"] == "A5023888391"


# ── Paper explainer ──────────────────────────────────────────────────────

BRIEF = {"ok": True, "arxivId": "1706.03762", "title": "Attention Is All You Need", "authors": ["A. Vaswani"],
         "published": "2017-06-12", "arxivUrl": "https://arxiv.org/abs/1706.03762",
         "brief": {"one_line": "Attention alone.", "eli5": "Words look at each other.", "problem": "RNNs are slow.",
                   "method": ["Self-attention", "Multi-head"], "results": "BLEU 28.4.", "limitations": ["Quadratic"],
                   "open_questions": ["Long context"], "build_ideas": ["Try it"],
                   "lenses": {k: f"{k} view" for k in ("student", "engineer", "researcher", "teacher", "leader")}},
         "grounding": "abstract", "generatedAt": "2026-11-20T10:00:00.000Z", "cached": True}


def test_explain_shows_the_brief_and_its_grounding(mock_http):
    seen = mock_http(lambda r: httpx.Response(200, json=BRIEF))
    res = run("explain", "https://arxiv.org/abs/1706.03762v7")
    assert res.exit_code == 0 and "Attention alone." in res.stdout and "Quadratic" in res.stdout
    assert "Written from the paper abstract" in res.stderr
    assert seen[0].url.path == "/api/paper/explain" and seen[0].url.params["arxiv"] == "1706.03762"
    out = json.loads(run("explain", "1706.03762", "--for", "engineer", "--json").stdout)
    assert out["brief"]["lenses"] == {"engineer": "engineer view"} and out["grounding"] == "arXiv abstract"


def test_explain_rate_limit_is_exit_4_with_a_wait(mock_http):
    mock_http(lambda r: httpx.Response(429, json={"ok": False, "error": "You've explained a lot.", "code": "rate_limited"},
                                       headers={"retry-after": "3600"}))
    res = run("explain", "1706.03762")
    assert res.exit_code == exitcodes.PLAN and "about 1 h" in res.stderr


def test_explain_bad_input_is_a_usage_error():
    assert run("explain", "not a paper").exit_code == exitcodes.USAGE
    assert run("explain", "1706.03762", "--for", "cat").exit_code == exitcodes.USAGE


# ── My Paper Lab ─────────────────────────────────────────────────────────

def test_lab_needs_a_token(mock_http):
    mock_http(site())
    res = run("lab", "list")
    assert res.exit_code == exitcodes.AUTH and "kx login" in res.stderr


def test_lab_list_add_with_token_and_plan_errors(mock_http):
    auth.save("https://kinetixai.ai", TOKEN)

    def handler(req):
        assert req.headers["authorization"] == f"Bearer {TOKEN}"
        if req.method == "GET":
            return httpx.Response(200, json={"ok": True, "papers": [{"key": "arxiv:1706.03762", "title": "Attention",
                                                                    "addedAt": 1764892800000}],
                                             "access": {"label": "Scholar"}, "quota": {"used": 3, "limit": 75}})
        return httpx.Response(402, json={"ok": False, "error": "My Paper Lab comes with Paper Lab Pass.",
                                         "code": "upgrade_required", "upgradeUrl": "/pricing/#my-paper-lab"})
    seen = mock_http(handler)
    res = run("lab", "list")
    assert res.exit_code == 0 and "arxiv:1706.03762" in res.stdout and "3/75" in res.stderr
    add = run("lab", "add", "https://arxiv.org/abs/2205.14135")
    assert add.exit_code == exitcodes.PLAN and "https://kinetixai.ai/pricing/#my-paper-lab" in add.stderr
    assert json.loads(seen[-1].content) == {"link": "https://arxiv.org/abs/2205.14135"}


# ── exit codes, login without a terminal, diagnostics, updates, MCP ──────

def test_exit_code_mapping():
    assert [exitcodes.for_status(s) for s in (401, 403, 402, 429, 404, 500, None, 400)] == [3, 3, 4, 4, 6, 5, 5, 1]


def test_login_without_a_terminal_and_no_token_is_a_usage_error():
    res = runner.invoke(cli.app, ["login"])  # CliRunner stdin is not a TTY
    assert res.exit_code == exitcodes.USAGE and "--token-stdin" in res.stderr


def test_diagnostics_never_contains_the_token(mock_http):
    auth.save("https://kinetixai.ai", TOKEN)
    mock_http(site())
    res = run("diagnostics", "--offline")
    assert res.exit_code == 0 and "kx diagnostics" in res.stdout and TOKEN not in res.stdout
    out = json.loads(run("diagnostics", "--offline", "--json").stdout)
    assert out["signed_in"] is True and TOKEN not in json.dumps(out) and {f["feed"] for f in out["feeds"]} >= {"papers"}


def test_update_notice_is_daily_and_quiet_when_current(tmp_path, monkeypatch):
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(200, json={"info": {"version": "9.9.9"}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        assert "9.9.9 is available" in updates.notice(c)
        assert "9.9.9 is available" in updates.notice(c)
    assert len(calls) == 1  # cached for a day


def test_update_check_is_off_in_ci(monkeypatch):
    monkeypatch.setenv("CI", "true")
    assert updates.enabled() is False


def test_mcp_lists_the_new_tools():
    info = mcp_server.info()
    for tool in ("trending_papers", "explain_paper", "conference_deadlines", "venue_details", "find_researcher",
                 "list_primers", "list_atlas"):
        assert tool in info["tools"]


def test_mcp_registers_every_listed_tool():
    pytest.importorskip("mcp")
    server = mcp_server.build_server()
    import asyncio
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert set(mcp_server.TOOLS) <= names


def test_help_lists_the_new_command_groups():
    out = run("--help").stdout
    for cmd in ("radar", "explain", "venues", "authors", "primers", "atlas", "lab", "cache", "diagnostics", "open"):
        assert cmd in out


# ── live research data (/api/research/*) ─────────────────────────────────

def refresh_block(feed, status="up_to_date", fetched=None):
    return {"feed": feed, "status": status, "data_fetched_at": fetched, "origin": "snapshot",
            "last_success_at": fetched, "last_attempt_at": fetched, "last_outcome": "ok", "refreshing": False,
            "next_check_after": iso(NOW + timedelta(hours=5)), "every_hours": 6, "delayed_after_hours": 12,
            "provenance": [{"name": "Hugging Face Daily Papers", "url": "https://huggingface.co/papers"}],
            "coordinator": "ok"}


LIVE_AT = iso(NOW - timedelta(minutes=40))
LIVE_FEED = {"ok": True, "origin": "snapshot", "fetched_at": LIVE_AT, "bundled_fetched_at": PAPERS["as_of"],
             "provenance": [{"name": "Hugging Face Daily Papers", "url": "https://huggingface.co/papers"},
                            {"name": "arXiv", "url": "https://export.arxiv.org/api/query"}],
             "categories": [{"id": "agentic-ai", "label": "Agentic AI"}],
             "papers": [{"id": "2612.09999", "title": "A newer agent paper", "authors": "C. Author",
                         "category": "agentic-ai", "upvotes": 77, "published": "2026-12-05"}],
             "refresh_every_hours": 6, "refresh": refresh_block("papers", fetched=LIVE_AT)}
LIVE_CONF = {"ok": True, "origin": "snapshot", "fetched_at": LIVE_AT, "dated": 1,
             "provenance": [{"name": "mlciv ai-deadlines", "url": "https://x", "site": "https://mlciv.com/ai-deadlines/"}],
             "venues": [{"id": "acl", "deadline_at": iso(NOW + timedelta(days=3)), "deadline": "2026-12-08",
                         "tz": "AoE", "cfp": "https://acl.example/new-cfp", "where": "Vienna", "title": "ACL 2027"}],
             "refresh": refresh_block("conferences", fetched=LIVE_AT)}


def live_site(feed=LIVE_FEED, conf=LIVE_CONF, status=None):
    def extra(req):
        path = req.url.path
        if path == "/api/research/feed":
            return httpx.Response(200, json=feed) if feed else httpx.Response(404)
        if path == "/api/research/conferences":
            return httpx.Response(200, json=conf) if conf else httpx.Response(404)
        if path == "/api/research/status":
            return httpx.Response(200, json=status) if status else httpx.Response(404)
        return None
    return site(extra)


def test_radar_uses_the_newer_verified_snapshot_and_the_site_status(mock_http):
    mock_http(live_site())
    res = run("radar")
    assert res.exit_code == 0 and "A newer agent paper" in res.stdout and "Agents that plan" not in res.stdout
    assert "up to date" in res.stderr and "Hugging Face Daily Papers" in res.stderr
    out = json.loads(run("radar", "--json").stdout)
    assert out["as_of"] == LIVE_AT and out["refresh"]["status"] == "up_to_date" and out["refresh_hours"] == 6
    assert out["data"][0]["arxiv_url"] == "https://arxiv.org/abs/2612.09999"


def test_an_older_snapshot_never_replaces_the_build_copy(mock_http):
    old = dict(LIVE_FEED, fetched_at=iso(NOW - timedelta(days=3)), origin="bundled")
    mock_http(live_site(feed=old))
    out = json.loads(run("radar", "--json").stdout)
    assert out["as_of"] == PAPERS["as_of"] and len(out["data"]) == 2 and out["refresh"]["status"] == "up_to_date"


def test_a_delayed_update_is_reported_as_the_site_says(mock_http):
    delayed = dict(LIVE_FEED, refresh=refresh_block("papers", "update_delayed", LIVE_AT))
    mock_http(live_site(feed=delayed))
    res = run("radar")
    assert res.exit_code == 0 and "update delayed" in res.stderr and "kx status" in res.stderr
    assert json.loads(run("radar", "--json").stdout)["freshness"]["stale"] is True


def test_sites_without_the_research_api_keep_the_build_copy(mock_http):
    seen = mock_http(live_site(feed=None, conf=None))
    assert run("radar").exit_code == 0
    n = sum(1 for r in seen if r.url.path == "/api/research/feed")
    assert run("radar").exit_code == 0
    assert sum(1 for r in seen if r.url.path == "/api/research/feed") == n == 1  # the 404 is remembered


def test_deadlines_follow_the_newer_snapshot(mock_http):
    mock_http(live_site())
    out = json.loads(run("venues", "deadlines", "--json").stdout)
    acl = next(v for v in out["data"] if v["acronym"] == "ACL")
    assert acl["next"]["cfp_url"] == "https://acl.example/new-cfp" and acl["days_left"] in (2, 3)
    assert acl["next"]["source"] == "mlciv ai-deadlines" and out["as_of"] == LIVE_AT


def test_kx_status_shows_what_the_site_reports(mock_http):
    status = {"ok": True, "papers": refresh_block("papers", fetched=LIVE_AT),
              "conferences": refresh_block("conferences", "source_temporarily_unavailable", LIVE_AT),
              "live_search": {"arxiv": "on", "depends_on_cached_feed": False}}
    mock_http(live_site(status=status))
    res = run("status")
    assert res.exit_code == 0 and "up to date" in res.stdout and "source temporarily unavailable" in res.stdout
    out = json.loads(run("status", "--json").stdout)
    assert [f["status"] for f in out["feeds"]] == ["up_to_date", "source_temporarily_unavailable"]


def test_kx_status_on_an_older_site_is_not_found(mock_http):
    mock_http(live_site(status=None))
    res = run("status")
    assert res.exit_code == exitcodes.NOT_FOUND and "current kinetixai.ai" in res.stderr
