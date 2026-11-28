"""Create expansion-round gist seeded with strict-200k ckpt + strict demos. Prints ONLY gist id."""
import json, base64, subprocess, urllib.request

def get_token():
    p = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line[9:]
    raise RuntimeError("no github token")

tok = get_token()
# demos from strict gist
req = urllib.request.Request("https://api.github.com/gists/96a81834af731445f624fea3ea205153",
    headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"})
meta = json.loads(urllib.request.urlopen(req, timeout=30).read())
f = meta["files"]["demos_npz.b64"]
demos = f.get("content")
if f.get("truncated") or not demos:
    req = urllib.request.Request(f["raw_url"], headers={"Authorization": "Bearer " + tok})
    demos = urllib.request.urlopen(req, timeout=120).read().decode()

ck = base64.b64encode(open("artifacts_render/ckpt_strict.zip", "rb").read()).decode()
payload = {
    "description": "lime stack_strict_x expansion-round artifacts (seeded with strict 200k)",
    "public": False,
    "files": {
        "init.txt": {"content": "expansion gist: seeded strict-200k; task=stack_strict_x polar+yaw+diverse_init"},
        "ckpt_latest_zip.b64": {"content": ck},
        "ckpt_latest.txt": {"content": "sac_200000.zip"},
        "demos_npz.b64": {"content": demos},
    },
}
req = urllib.request.Request("https://api.github.com/gists",
    data=json.dumps(payload).encode(), method="POST",
    headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"})
r = json.loads(urllib.request.urlopen(req, timeout=120).read())
print(r["id"])
