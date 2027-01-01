"""MCP smoke test used by CI: start `kx mcp` (or the given command), do the
stdio handshake, list tools and call the offline ones (rag_ask both without
and with --private-rag). Raw JSON-RPC, so it does not depend on the server's
SDK version.

    python packaging/mcp_smoke.py kx mcp
    python packaging/mcp_smoke.py ./dist/kx mcp
"""
import json, subprocess, sys, os

cmd = sys.argv[1:] or ["kx", "mcp"]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")

def send(msg):
    p.stdin.write(json.dumps(msg) + "\n"); p.stdin.flush()

def recv(want_id):
    while True:
        line = p.stdout.readline()
        if not line:
            raise SystemExit("server closed stdout; stderr:\n" + p.stderr.read())
        msg = json.loads(line)
        if msg.get("id") == want_id:
            return msg

send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": "kx-e2e", "version": "0"}}})
init = recv(1)
print("initialize ->", init["result"]["serverInfo"], "protocol", init["result"]["protocolVersion"])
# serverInfo.version must be kx's own version (MCP SDK 1.x reported its own unless told).
kx_version = subprocess.run(cmd[:-1] + ["--version"], capture_output=True, text=True,
                            encoding="utf-8").stdout.split()[-1]
if init["result"]["serverInfo"].get("version") != kx_version:
    raise SystemExit(f"serverInfo.version {init['result']['serverInfo'].get('version')!r} != kx {kx_version!r}")
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
tools = recv(2)["result"]["tools"]
print("tools/list ->", [t["name"] for t in tools])
# Off by default: nothing from the user's machine. library_search needs --library-search.
if "library_search" in {t["name"] for t in tools}:
    raise SystemExit("library_search must not be listed without --library-search")
send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "library_search", "arguments": {"query": "attention", "limit": 5}}})
msg = recv(3)
if "error" not in msg and not msg["result"].get("isError"):
    raise SystemExit(f"library_search should be unavailable without --library-search: {msg}")
print("tools/call library_search (default) -> unavailable")
# Off by default: rag_ask is not offered, and calling it is an unknown tool, never passages.
if "rag_ask" in {t["name"] for t in tools}:
    raise SystemExit("rag_ask must not be listed without --private-rag")
send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "rag_ask", "arguments": {"question": "what does LoRA freeze?", "k": 2, "use_llm": False}}})
msg = recv(4)
if "error" not in msg and not msg["result"].get("isError"):
    raise SystemExit(f"rag_ask should be unavailable without --private-rag: {msg}")
print("tools/call rag_ask (default) -> unavailable")
send({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_paper", "arguments": {"id": "not a paper id"}}})
res = recv(5)["result"]
payload = json.loads(res["content"][0]["text"])
if not res.get("isError") or payload.get("ok") is not False:
    raise SystemExit(f"bad input should be a tool error: {res}")
print("tools/call get_paper (bad id) -> isError", res.get("isError"), "ok", payload["ok"])
expected = {"search_papers", "get_paper", "find_code", "find_models", "find_datasets"}
missing = expected - {t["name"] for t in tools}
if missing:
    raise SystemExit(f"missing tools: {sorted(missing)}")
p.stdin.close(); p.wait(timeout=10)

# --library-search: library_search answers, rag_ask is still off.
p = subprocess.Popen(cmd + ["--library-search"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     text=True, encoding="utf-8")
send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": "kx-e2e", "version": "0"}}})
recv(1)
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
names = {t["name"] for t in recv(2)["result"]["tools"]}
if "library_search" not in names or "rag_ask" in names:
    raise SystemExit(f"--library-search should add library_search only: {sorted(names)}")
send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "library_search", "arguments": {"query": "attention", "limit": 5}}})
res = recv(3)["result"]
payload = res.get("structuredContent") or json.loads(res["content"][0]["text"])
print("tools/call library_search (--library-search) ->", [x["key"] for x in payload["papers"]], "isError", res.get("isError"))
p.stdin.close(); p.wait(timeout=10)

# Opted in: rag_ask answers from the local index.
p = subprocess.Popen(cmd + ["--private-rag"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     text=True, encoding="utf-8")
send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": "kx-e2e", "version": "0"}}})
recv(1)
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 9, "method": "tools/list"})
names = {t["name"] for t in recv(9)["result"]["tools"]}
if "rag_ask" not in names or "library_search" in names:
    raise SystemExit(f"--private-rag should add rag_ask only: {sorted(names)}")
send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "rag_ask", "arguments": {"question": "what does LoRA freeze?", "k": 2, "use_llm": False}}})
res = recv(2)["result"]
if res.get("isError"):
    raise SystemExit(f"rag_ask --private-rag failed: {res}")
payload = res.get("structuredContent") or json.loads(res["content"][0]["text"])
print("tools/call rag_ask (--private-rag) ->", [(x["n"], x["key"]) for x in payload["passages"]], "local", payload.get("local"))
p.stdin.close(); p.wait(timeout=10)
print("exit", p.returncode)
sys.exit(0)
