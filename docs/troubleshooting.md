# Troubleshooting

Start with:

```bash
kx doctor                 # what is wrong, one line per check
kx doctor --strict        # the same, exit code 1 if anything failed
```

| Symptom | Cause and fix |
|---|---|
| `kx: command not found` | The install folder is not on your PATH. pipx: `pipx ensurepath`, then open a new terminal. venv: use `~/.kx-venv/bin/kx`, or add that folder to PATH. |
| `requires Python >=3.10` | macOS ships 3.9. `brew install python@3.12` and install with `python3.12`. |
| `error: not logged in` (exit 3) | `kx login` with a token from `/account/tokens/`. With `KX_TOKEN`, see the next row. |
| `KX_TOKEN is set but is not sent to this endpoint` | `KX_TOKEN` is only for kinetixai.ai, a loopback endpoint, or the endpoint in `KX_TOKEN_ENDPOINT`. Set that variable to your endpoint if you meant it. |
| `... is not https, so kx will not read feeds from it` | Use an https endpoint: `kx config set endpoint https://kinetixai.ai`. |
| `the feed tried to move to another address` | The site redirected a feed to another host or to http; kx does not follow that. Check the endpoint. |
| `unreachable (ConnectError)` or `(ProxyError)` (exit 5) | No network, or a proxy blocks the host. Check `HTTPS_PROXY`. Saved copies still work: add `--offline`. |
| `your plan or quota does not cover this` (exit 4) | `kx lab add` and some features need a plan; `kx open pricing`. |
| `warning: made ... private (0600)` | kx tightened a file of yours that others could read. Nothing to do. |
| `warning: the folder you chose for kx ... can be read by other users` | You set `KX_DATA_DIR` or `KX_CONFIG_DIR` to a shared folder. `chmod 700` it, or use the default. |
| `settings file ignored` | `config.json` is owned by another user, writable by others, or a link. kx uses defaults. Fix its owner and permissions. |
| `kx hit an unexpected problem` | A bug. Run again with `KX_DEBUG=1` to see the traceback, and report it with `kx diagnostics`. |
| `argument N is longer than 8192 characters` | kx refuses very long arguments. Put long text in a file and pass that. |
| MCP client shows no tools | See [MCP guide, Troubleshooting](mcp.md#troubleshooting). |
| `kx rag ask` gives passages but no answer | Ollama is not running, or the model is not pulled: `ollama pull qwen2.5 && kx config set ollama_model qwen2.5`. |

## A bug report

```bash
kx diagnostics
```

Paste its output with the command you ran and what you expected. It contains no
token and no library contents, and shows your home folder as `~`. Security
problems go to the private channel in [SECURITY.md](../SECURITY.md).
