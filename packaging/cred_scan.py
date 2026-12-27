"""Black-box credential canary scan against an installed kx.

Usage: python packaging/cred_scan.py kx   (or: python packaging/cred_scan.py python -m kinetixai)
The kx command to test. Starts a fake KinetixAI API on loopback and a
recording proxy, stores endpoints whose URLs carry canary credentials (in the
password and in the user name), and runs every command (text and --json),
including login --token-stdin, whoami with and without a token, logout.
Fails if any canary appears in stdout or stderr, or the proxy sees a request.
"""
import json, os, subprocess, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
kx = sys.argv[1:] or ["kx"]
CANARIES = ["PWCANARY1", "USERTOKCANARY2", "PWCANARY3", "PWCANARY4", "PWCANARY5", "QSCANARY6", "QSCANARY7", "SLCANARY8", "SLCANARY9", "ATCANARY10", "ENVCANARY11", "ENVCANARY12", "STCANARY13", "STCANARY14"]
TOKEN = "kx_" + "c" * 40
class Api(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _reply(self, code, body):
        d = json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): self.server.hits.append(self.path); self._reply(200, {"user": {"email": "r@example.org", "plan": "free"}})
    def do_POST(self):
        self.server.hits.append(self.path)
        self.rfile.read(int(self.headers.get("Content-Length") or 0)); self._reply(200, {"answer": "ok", "citations": []})
    def do_DELETE(self): self.server.hits.append(self.path); self._reply(200, {"ok": True})
class Px(Api):
    def do_GET(self):
        self.server.seen.append(self.path)
        if self.headers.get("Authorization") or self.headers.get("Proxy-Authorization"):
            self.server.auth.append(self.path)
        self._reply(502, {})
    do_POST = do_DELETE = do_CONNECT = do_GET
api = ThreadingHTTPServer(("127.0.0.1", 0), Api); px = ThreadingHTTPServer(("127.0.0.1", 0), Px); px.seen, px.auth, api.hits = [], [], []
for s in (api, px): threading.Thread(target=s.serve_forever, daemon=True).start()
port = api.server_address[1]
tmp = tempfile.mkdtemp(prefix="kxcred-")
import atexit, shutil
atexit.register(shutil.rmtree, tmp, True)
dead = f"http://127.0.0.1:{px.server_address[1]}"
base = {k: v for k, v in os.environ.items() if "proxy" not in k.lower() and not k.startswith(("KX_", "KINETIXAI", "OLLAMA"))}
base.update(KX_DATA_DIR=f"{tmp}/d", KX_CONFIG_DIR=f"{tmp}/c", KX_NO_KEYRING="1", HTTP_PROXY=dead, HTTPS_PROXY=dead,
            http_proxy=dead, https_proxy=dead, ALL_PROXY=dead, all_proxy=dead)
out = []
def run(args, env=None, stdin=None):
    r = subprocess.run([*kx, *args], env=env or base, input=stdin, capture_output=True, text=True, timeout=60)
    out.append((args, r.stdout + r.stderr))
    return r
for endpoint in (f"http://alice:PWCANARY1@127.0.0.1:{port}", f"http://USERTOKCANARY2@127.0.0.1:{port}"):
    run(["config", "set", "endpoint", endpoint]); run(["config", "set", "endpoint", endpoint, "--json"])
    run(["config", "set", "ollama_url", "http://bob:PWCANARY3@gpu.example:11434"])
    for j in ([], ["--json"]):
        run(["whoami", *j])                                   # no token yet
        run(["login", "--token-stdin", *j], stdin=TOKEN + "\n")
        for a in (["whoami"], ["ask", "q"], ["config", "show"], ["config", "get", "endpoint"],
                  ["config", "get", "ollama_url"], ["doctor"], ["doctor", "--offline"], ["version"],
                  ["rag", "index", "--embeddings"], ["rag", "ask", "LoRA"], ["rag", "status"], ["mcp", "--info"],
                  ["library", "list"]):
            run([*a, *j])
        run(["logout", *j])
        run(["whoami", *j])                                   # after logout
    for j in ([], ["--json"]):  # secrets in query strings are refused and never echoed
        run(["config", "set", "endpoint", f"http://127.0.0.1:{port}/?token=QSCANARY6", *j])
        run(["config", "set", "ollama_url", "http://localhost:11434/#QSCANARY6", *j])
    env = dict(base, KINETIXAI_ENDPOINT="ftp://carol:PWCANARY4@x", OLLAMA_HOST="http://dave:PWCANARY5@bad host")
    qenv = dict(base, KINETIXAI_ENDPOINT="https://h.example.org/?k=QSCANARY7")
    for j in ([], ["--json"]):
        run(["config", "show", *j], env=qenv); run(["doctor", "--offline", *j], env=qenv)
    for j in ([], ["--json"]):
        run(["config", "show", *j], env=env); run(["doctor", "--offline", *j], env=env)
# Scheme-less credentials, '@' inside a password, invalid environment and stored values,
# and the --json error objects they produce.
for j in ([], ["--json"]):
    for key in ("endpoint", "ollama_url"):
        run(["config", "set", key, "u:SLCANARY8@host", *j])
        run(["config", "set", key, "TOKSLCANARY9@h x", *j])
    run(["config", "set", "endpoint", f"http://u:p@ATCANARY10@127.0.0.1:{port}", *j])
    for a in (["config", "show"], ["whoami"], ["doctor", "--offline"]):
        run([*a, *j])
env = dict(base, OLLAMA_HOST="u:ENVCANARY11@host x", KINETIXAI_ENDPOINT="carol:ENVCANARY12@h z")
for j in ([], ["--json"]):
    for a in (["config", "show"], ["doctor", "--offline"], ["whoami"], ["rag", "status"]):
        run([*a, *j], env=env)
cfg_file = os.path.join(base["KX_CONFIG_DIR"], "config.json")
with open(cfg_file, "w") as fh:
    json.dump({"ollama_url": "u:STCANARY13@host x", "endpoint": "bob:STCANARY14@h y"}, fh)
os.chmod(cfg_file, 0o600)
for j in ([], ["--json"]):
    for a in (["config", "show"], ["doctor", "--offline"], ["whoami"], ["config", "get", "endpoint"]):
        run([*a, *j])
# Black-box QA: ambiguous endpoints and Ollama URLs, through every entry point.
AMBIGUOUS = [f"http://localhost.:{port}", f"http://U:AMBCANARY15@X@127.0.0.1:{port}",
             f"http://u:AMBCANARY15@127.0.0.1:{port}", f"http://U:AMBCANARY15@localhost.:{port}",
             f"http://127.000.000.001:{port}", f"http://0x7f.0.0.1:{port}", f"http://127.1:{port}",
             f"http://%6c%6fcalhost:{port}", f"http://127.0.0.%31:{port}", f"http://0.0.0.0:{port}",
             f"http://[::]:{port}", "file:///etc/passwd", f"ftp://127.0.0.1:{port}"]
CANARIES.append("AMBCANARY15")
for url in AMBIGUOUS:
    run(["config", "set", "endpoint", url, "--json"])
    run(["config", "set", "ollama_url", url, "--json"])
    for a in (["login", "--token-stdin", "--endpoint", url], ["whoami", "--json", "--endpoint", url]):
        run(a, stdin=TOKEN + "\n")
    env = dict(base, KINETIXAI_ENDPOINT=url, OLLAMA_HOST=url, KX_TOKEN=TOKEN)
    for a in (["whoami", "--json"], ["ask", "q", "--json"], ["rag", "ask", "LoRA", "--json"], ["doctor", "--json"]):
        run(a, env=env)
# Without a token too: a question must never reach the proxy.
for url in AMBIGUOUS:
    run(["ask", "q", "--json"], env=dict(base, KINETIXAI_ENDPOINT=url))
run(["config", "set", "endpoint", f"HTTP://127.0.0.1:{port}"])
run(["ask", "q", "--json"], env=dict(base, KX_TOKEN=TOKEN))
run(["config", "set", "endpoint", f"http://LOCALHOST:{port}"])
for a in (["whoami", "--json"], ["ask", "q", "--json"]):
    run(a, env=dict(base, KX_TOKEN=TOKEN))
# Refused settings files must fail closed: no request to any endpoint, non-zero exit.
fail_open = []
# Windows has no owner/mode check and no O_NOFOLLOW (documented): only invalid JSON is refused there.
for kind in (("bad-json",) if os.name == "nt" else ("world-writable", "symlink", "bad-json")):
    d = tempfile.mkdtemp(prefix="kxcred-cfg-")
    atexit.register(shutil.rmtree, d, True)
    env = dict(base, KX_CONFIG_DIR=d, KX_TOKEN=TOKEN)
    good = json.dumps({"endpoint": f"http://127.0.0.1:{port}"})
    target = os.path.join(d, "config.json")
    if kind == "symlink":
        real = os.path.join(d, "real.json")
        open(real, "w").write(good); os.chmod(real, 0o600); os.symlink(real, target)
    else:
        open(target, "w").write(good if kind == "world-writable" else good[:-1])
        os.chmod(target, 0o666 if kind == "world-writable" else 0o600)
    for a, stdin in ((["ask", "q", "--json"], None), (["login", "--token-stdin"], TOKEN + "\n"),
                     (["whoami", "--json"], None), (["logout", "--json"], None)):
        before = len(api.hits) + len(px.seen)
        r = run(a, env=env, stdin=stdin)
        if r.returncode == 0 or len(api.hits) + len(px.seen) != before:
            fail_open.append((kind, a))
print("refused-settings runs that sent something or exited 0:", len(fail_open))
# '?', '#' and '/' inside the user info, through every entry point.
CANARIES.append("QFCANARY16")
ODD = [f"https://u:pa?QFCANARY16@h.example", "https://kx_QFCANARY16#@host", "https://u:p/QFCANARY16@h.example/x",
       "u:pa#QFCANARY16@host"]
for url in ODD:
    for key in ("endpoint", "ollama_url"):
        run(["config", "set", key, url]); run(["config", "set", key, url, "--json"])
    env = dict(base, KINETIXAI_ENDPOINT=url, OLLAMA_HOST=url)
    for a in (["config", "show", "--json"], ["doctor", "--offline"], ["whoami", "--json"], ["ask", "q"]):
        run(a, env=env)
    run(["whoami", "--endpoint", url])
# A percent-encoded '@' (%40, %2540) is refused and hidden like a real one, on every path.
CANARIES.append("PCTCANARY17")
PCT = [f"http://127.0.0.1:{port}/u:PCTCANARY17%40evil.example", f"http://127.0.0.1:{port}/u:PCTCANARY17%2540evil.example",
       "http://u:PCTCANARY17%40gpu.example:11434", "https://h.example/PCTCANARY17%40x"]
for url in PCT:
    for key in ("endpoint", "ollama_url"):
        run(["config", "set", key, url]); run(["config", "set", key, url, "--json"])
    env = dict(base, KINETIXAI_ENDPOINT=url, OLLAMA_HOST=url)
    for a in (["config", "show", "--json"], ["doctor", "--offline"], ["whoami", "--json"], ["ask", "q"]):
        run(a, env=env)
    run(["whoami", "--endpoint", url]); run(["login", "--endpoint", url, "--token-stdin"], stdin="kx_" + "c" * 40 + "\n")
print("proxy requests carrying credentials:", len(px.auth))
errors = [t for a, t in out if "--json" in a and '"ok": false' in t]
print("--json error objects checked:", len(errors))
leaks = [(a, c) for a, t in out for c in CANARIES if c in t]
proxied = [p for p in px.seen if str(port) in p]
print(f"commands run: {len(out)}; canary leaks: {len(leaks)}; endpoint requests via proxy: {len(proxied)}")
for a, c in leaks[:10]:
    print("  LEAK", c, "in", a)
masked = sum("***@" in t for _, t in out)
print("outputs showing the masked form:", masked)
sys.exit(1 if leaks or proxied or px.auth or fail_open or not masked else 0)
