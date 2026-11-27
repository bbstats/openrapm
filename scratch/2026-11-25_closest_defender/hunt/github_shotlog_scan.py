"""Scan GitHub repositories that mention the shot log's columns for large shot files.

For each repository: list its files (GitHub API, through the logged-in `gh`), keep data files over 5 MB, and read the
first 2 KB of each (an HTTP range request: the header row and a few rows, never the file) to see its columns and the
game ids or dates in it. Answers are cached in ./github_scan/ so nothing is asked twice.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/hunt/github_shotlog_scan.py
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
CACHE = HERE / "github_scan"
CACHE.mkdir(exist_ok=True)

repos = set()
for name in ["gh_code_CLOSE_DEF_DIST.txt", "gh_code_extra_repos.txt"]:
    p = HERE / name
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                repos.add(line.split()[0])


def gh_json(args, cache_name):
    path = CACHE / cache_name
    if not path.exists():
        r = subprocess.run(["gh", "api", *args], capture_output=True, text=True, encoding="utf-8")
        path.write_text(r.stdout if r.returncode == 0 else json.dumps({"error": r.stderr}), encoding="utf-8")
        time.sleep(0.5)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def head_bytes(repo, branch, fpath, n=2000):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{repo}__{fpath}")
    path = CACHE / f"head_{safe}.txt"
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{repo}/{branch}/{urllib.request.quote(fpath)}"
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                path.write_bytes(r.read(n))
        except Exception as e:  # noqa: BLE001
            path.write_text(f"ERROR {e}", encoding="utf-8")
        time.sleep(0.5)
    return path.read_text(encoding="utf-8", errors="replace")


rows = []
for repo in sorted(repos):
    meta = gh_json([f"repos/{repo}"], f"meta_{repo.replace('/', '__')}.json")
    branch = meta.get("default_branch", "master")
    lic = (meta.get("license") or {}).get("spdx_id")
    tree = gh_json([f"repos/{repo}/git/trees/{branch}?recursive=1"], f"tree_{repo.replace('/', '__')}.json")
    for item in tree.get("tree", []):
        if item.get("type") != "blob" or item.get("size", 0) < 5_000_000:
            continue
        if not re.search(r"\.(csv|tsv|txt|json)$", item["path"], re.I):
            continue
        head = head_bytes(repo, branch, item["path"])
        first = head.splitlines()[0][:300] if head else ""
        seasons = sorted(set(re.findall(r"002(1[3-9])\d{5}", head)))
        dates = sorted(set(re.findall(r"(?:JAN|FEB|MAR|APR|OCT|NOV|DEC) \d{2}, 20(1[3-7])", head)))
        rows.append({"repo": repo, "license": lic, "path": item["path"], "bytes": item["size"],
                     "has_defender": ("CLOSE_DEF" in head or "CLOSEST_DEF" in head),
                     "game_id_seasons_in_head": seasons, "years_in_head": dates, "header": first})

rows.sort(key=lambda r: (not r["has_defender"], -r["bytes"]))
(HERE / "github_shot_files.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
for r in rows:
    if r["has_defender"]:
        print(f"{r['bytes']:>11,} {r['repo']}/{r['path']} lic={r['license']} ids={r['game_id_seasons_in_head']} "
              f"years={r['years_in_head']}")
print("files over 5 MB:", len(rows), "with defender columns:", sum(r["has_defender"] for r in rows))
