import json
import time

import httpx

BASE = "http://localhost:8000"

# Each question: (text, checks). Questions in one case share a session, so order matters.
# checks: any=[...] (one must appear), all=[...] (all must appear), notfound=bool,
#         expand=bool (was the deeper-search status shown?), source="substring", max_s=seconds
CASES = [
    ("https://www.w3schools.com/aws/index.php", [
        ("What is AWS?", dict(any=["cloud", "amazon"], expand=False)),
        ("What is AWS Lambda?", dict(any=["serverless", "function", "code"], expand=True, source="lambda")),
        ("How does its pricing work?", dict(any=["pay", "pric", "free", "request", "cost"])),
        ("What is the difference between EC2 and Lambda?", dict(all=["ec2", "lambda"])),
        ("waht is amazon s3 bukcet", dict(any=["storage", "object", "bucket"])),
        ("Who won the 2018 World Cup?", dict(notfound=True, max_s=90)),
    ]),
    ("https://en.wikipedia.org/wiki/Kingfisher", [
        ("What bird is this page about?", dict(any=["kingfisher"], expand=False)),
        ("Which family do they belong to?", dict(any=["alcedinidae"])),
        ("Which country has the most species?", dict(any=["country", "gambia", "species"])),
        ("Who won the 2018 World Cup?", dict(notfound=True, max_s=90)),
    ]),
    ("https://docs.python.org/3/tutorial/index.html", [
        ("What is this tutorial about?", dict(any=["python"])),
        ("How do I define a function?", dict(any=["def"], expand=True)),
        ("What is a list comprehension?", dict(any=["comprehension"])),
    ]),
]


def run(client, path, body):
    out = {"text": "", "statuses": [], "sources": [], "error": None}
    with client.stream("POST", BASE + path, json=body, timeout=180) as r:
        if r.status_code != 200:
            out["error"] = f"HTTP {r.status_code}: {r.read().decode()[:200]}"
            return out
        for line in r.iter_lines():
            if not line.strip():
                continue
            m = json.loads(line)
            t = m["type"]
            if t == "status":
                out["statuses"].append(m["text"])
            elif t == "text":
                out["text"] += m["text"]
            elif t == "sources":
                out["sources"] = [p["url"] + " " + p["title"] for p in m["pages"]]
            elif t == "done":
                out["sid"] = m["session_id"]
            elif t == "error":
                out["error"] = m["text"]
    return out


def check(res, c, secs):
    fails, text = [], res["text"].lower().replace("\u2019", "'")
    if res["error"]:
        return [f"error: {res['error']}"]
    if "any" in c and not any(k in text for k in c["any"]):
        fails.append(f"none of {c['any']} in answer")
    if "all" in c and not all(k in text for k in c["all"]):
        fails.append(f"not all of {c['all']} in answer")
    if "notfound" in c and text.strip().startswith("i couldn't find") != c["notfound"]:
        fails.append(f"notfound should be {c['notfound']}")
    if "expand" in c and any("deeper" in s or "not found in" in s.lower() for s in res["statuses"]) != c["expand"]:
        fails.append(f"deeper search should be {c['expand']}")
    if "source" in c and not any(c["source"] in s.lower() for s in res["sources"]):
        fails.append(f"no source containing '{c['source']}'")
    if "max_s" in c and secs > c["max_s"]:
        fails.append(f"took {secs:.0f}s (limit {c['max_s']}s)")
    return fails


total = passed = 0
with httpx.Client() as client:
    for url, questions in CASES:
        print(f"\n=== {url}")
        res = run(client, "/api/process", {"url": url})
        sid = res.get("sid")
        if not sid:
            print("  PROCESS FAILED:", res["error"])
            continue
        for q, c in questions:
            time.sleep(3)
            t0 = time.time()
            res = run(client, "/api/chat", {"session_id": sid, "question": q})
            secs = time.time() - t0
            fails = check(res, c, secs)
            total += 1
            passed += not fails
            print(f"\n  [{'PASS' if not fails else 'FAIL'}] {q}  ({secs:.1f}s)")
            print("    answer :", res["text"].strip()[:200].replace("\n", " "))
            print("    status :", " | ".join(res["statuses"]) or "-")
            print("    sources:", ", ".join(s.split(' ', 1)[1] for s in res["sources"]) or "-")
            for f in fails:
                print("    ->", f)
print(f"\n{passed}/{total} passed")