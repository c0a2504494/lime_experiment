"""Round-2 continuation gist seeded with strict_x 250k final + strict demos. Prints ONLY gist id."""
import json, base64, subprocess, urllib.request

def get_token():
    p = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line[9:]
    raise RuntimeError("no github token")

tok = get_token()
req = urllib.request.Request("https://api.github.com/gists/00bb2a58aaf676765ca1f6cd1f193c69",
    headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"})
meta = json.loads(urllib.request.urlopen(req, timeout=30).read())
f = meta["files"]["demos_npz.b64"]
demos = f.get("content")
if f.get("truncated") or not demos:
    req = urllib.request.Request(f["raw_url"], headers={"Authorization": "Bearer " + tok})
    demos = urllib.request.urlopen(req, timeout=120).read().decode()

ck = base64.b64encode(open("artifacts_render/ckpt_strict_x.zip", "rb").read()).decode()
payload = {
    "description": "lime stack_strict_x round2 continuation (seeded x-250k; placement precision focus)",
    "public": False,
    "files": {
        "init.txt": {"content": "round2: continue strict_x from 250k — target: first-try placement success"},
        "ckpt_latest_zip.b64": {"content": ck},
        "ckpt_latest.txt": {"content": "sac_250000.zip"},
        "demos_npz.b64": {"content": demos},
    },
}
req = urllib.request.Request("https://api.github.com/gists",
    data=json.dumps(payload).encode(), method="POST",
    headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"})
r = json.loads(urllib.request.urlopen(req, timeout=120).read())
print(r["id"])
