"""Direct MCP-over-HTTP client for Colab (bypasses broken MCP client layer).
Usage: uv run --no-project python _colab.py <session> <codefile.py> [timeout]
Reads oauth token from devin config, refreshes if expired, posts execute_code,
parses SSE response, prints stdout/stderr/errors."""
import sys, os, json, urllib.request, urllib.parse, time

APPDATA = os.environ.get("APPDATA")
OAUTH = os.path.join(APPDATA, "devin", "mcp", "oauth", "f0ebc51063be8558.json")
MCPCFG = os.path.join(APPDATA, "devin", "mcp_config.json")
URL = "https://colaboratory.googleapis.com/mcp"


def load_token():
    with open(OAUTH, encoding="utf-8-sig") as f:
        return json.load(f)


def refresh(oj):
    with open(MCPCFG, encoding="utf-8") as f:
        mc = json.load(f)
    cc = mc["mcpServers"]["colab-cloud"]
    body = urllib.parse.urlencode({
        "client_id": cc["oauthClientId"],
        "client_secret": cc["oauthClientSecret"],
        "refresh_token": oj["refresh_token"],
        "grant_type": "refresh_token",
    }).encode()
    req = urllib.request.Request("https://oauth2.googleapis.com/token", data=body)
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.load(r)
    oj["access_token"] = resp["access_token"]
    oj["expires_at"] = int(time.time()) + resp.get("expires_in", 3600) - 60
    with open(OAUTH, "w", encoding="utf-8") as f:
        json.dump(oj, f)
    return oj


def main():
    timeout = 120
    if sys.argv[1] == "tool":
        # generic mode: tool <toolname> <json-args-file> [timeout]
        toolname = sys.argv[2]
        with open(sys.argv[3], encoding="utf-8") as f:
            args = json.load(f)
        timeout = int(sys.argv[4]) if len(sys.argv) > 4 else 120
    else:
        session, codefile = sys.argv[1], sys.argv[2]
        timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 120
        with open(codefile, encoding="utf-8") as f:
            code = f.read()
        toolname = "execute_code"
        args = {"session": session, "code": code}
    oj = load_token()
    if oj.get("expires_at", 0) < time.time() + 60:
        oj = refresh(oj)
    rpc = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": toolname, "arguments": args},
    }).encode()
    req = urllib.request.Request(URL, data=rpc, headers={
        "Authorization": "Bearer " + oj["access_token"],
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    })
    raw = b""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                raw += chunk
                if (b'"result"' in raw or b'"error"' in raw) and raw.rstrip().endswith(b'}'):
                    # heuristics: full json received (stream may stay open afterwards)
                    try:
                        last_data = raw.rstrip().split(b'data: ')[-1]
                        json.loads(last_data)
                        break
                    except Exception:
                        pass
    except Exception as e:
        # partial data may still be usable
        if not raw:
            print(f"HTTP-ERR: {e}")
            sys.exit(1)
    text = raw.decode("utf-8", errors="replace")
    stdout_all = []
    for line in text.split("\n"):
        if not line.startswith("data: "):
            continue
        try:
            msg = json.loads(line[6:])
        except Exception:
            continue
        if "result" in msg:
            sc = msg["result"].get("structuredContent") or {}
            if sc.get("stdout"):
                stdout_all.append(sc["stdout"])
            if sc.get("stderr"):
                stdout_all.append("[stderr] " + sc["stderr"])
            if sc.get("executionError"):
                stdout_all.append("[error] " + json.dumps(sc["executionError"])[:800])
            if not sc:
                for c in msg["result"].get("content", []):
                    if c.get("type") == "text":
                        try:
                            inner = json.loads(c["text"])
                            if inner.get("stdout"):
                                stdout_all.append(inner["stdout"])
                            if inner.get("executionError"):
                                stdout_all.append("[error] " + json.dumps(inner["executionError"])[:800])
                        except Exception:
                            stdout_all.append(c["text"])
        elif "error" in msg:
            stdout_all.append("[rpc-error] " + json.dumps(msg["error"])[:500])
        elif msg.get("method") == "notifications/progress":
            p = msg.get("params", {})
            if p.get("message"):
                stdout_all.append(p["message"])
    out = "".join(stdout_all) if stdout_all else ("NO-RESULT. raw tail: " + text[-600:])
    sys.stdout.buffer.write(out.encode("utf-8", errors="replace") + b"\n")


if __name__ == "__main__":
    import urllib.parse  # ensure available for refresh
    main()
