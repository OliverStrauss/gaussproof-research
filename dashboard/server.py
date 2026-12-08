"""Local experiment dashboard: tune configs, launch runs, stream per-trajectory scores.

Run from the repository root:  .venv/bin/python dashboard/server.py  then open
http://127.0.0.1:8790. New runs go to runs/dashboard/<name>; nothing else under
runs/ is ever written.
"""
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "dashboard"
HERE = Path(__file__).resolve().parent
KINDS = {
    "holdout": dict(module="gaussproof.canary_holdout", config="configs/canary_holdout.json"),
    "q_sensitivity": dict(module="gaussproof.canary_q_sensitivity", config="configs/canary_q_sensitivity.json"),
}
SPLIT_LINE = re.compile(r"sigma=([\d.e+-]+), split=(\w+)")
jobs = {}


def default_config(kind):
    return json.loads((ROOT / KINDS[kind]["config"]).read_text())


def check_config(kind, cfg):
    base = default_config(kind)
    if set(cfg) != set(base):
        raise ValueError(f"Config keys must be exactly: {sorted(base)}")
    for key, value in base.items():
        given = cfg[key]
        if isinstance(value, list):
            if not given or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in given):
                raise ValueError(f"{key} must be a non-empty list of numbers")
        elif isinstance(value, int) and not isinstance(given, int):
            raise ValueError(f"{key} must be an integer")
        elif not isinstance(given, (int, float)) or isinstance(given, bool):
            raise ValueError(f"{key} must be a number")
    if kind == "q_sensitivity" and not all(0 < q <= 1 for q in cfg["q_values"]):
        raise ValueError("q_values must be in (0, 1]")


def total_trajectories(kind, cfg):
    if kind == "holdout":
        return len(cfg["sigmas"]) * (cfg["calibration_canaries"] + cfg["test_canaries"]) * 2 * cfg["sequences_per_canary"]
    return len(cfg["q_values"]) * 10 * cfg["identities_per_class"] * 2 * cfg["sequences_per_identity"]


def inside_runs(path):
    resolved = (ROOT / path).resolve()
    if RUNS.resolve() not in resolved.parents and resolved != RUNS.resolve():
        raise ValueError("Path must be inside runs/")
    return resolved


def run_kind(path):
    if (path / "sequences.csv").exists():
        return "holdout"
    if (path / "trajectory_vs_endpoint.csv").exists():
        return "q_sensitivity"
    return None


def completed_runs():
    found = []
    for completion in sorted(RUNS.glob("**/completion.json")):
        kind = run_kind(completion.parent)
        if kind:
            found.append(dict(dir=str(completion.parent.relative_to(ROOT)), kind=kind,
                              source_ok=(completion.parent / "public_initial_cnn.pt").exists(),
                              mtime=completion.stat().st_mtime))
    return found


def read_csv(path):
    with path.open() as stream:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def _num(value):
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else None


def result(directory):
    path = inside_runs(directory)
    kind = run_kind(path)
    data = dict(kind=kind, dir=directory, config=json.loads((path / "config.json").read_text()),
                completion=json.loads((path / "completion.json").read_text()),
                summary=read_csv(path / "summary.csv"))
    if kind == "q_sensitivity":
        data["comparison"] = read_csv(path / "trajectory_vs_endpoint.csv")
    data["figure"] = next((str(p.relative_to(ROOT)) for p in path.glob("*.png")), None)
    return data


def launch(body):
    kind, cfg, name = body["kind"], body["config"], body["name"]
    if kind not in KINDS:
        raise ValueError("Unknown experiment")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Run name: letters, digits, - and _ only")
    check_config(kind, cfg)
    output = OUT / name
    if output.exists() or name in jobs:
        raise ValueError(f"runs/dashboard/{name} already exists; pick a new name")
    data = ROOT / body.get("data", "data/mnist_train.csv")
    if not data.is_file():
        raise ValueError(f"Data file not found: {data}")
    config_path = OUT / "_configs" / f"{name}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg, indent=2))
    args = [sys.executable, "-u", str(HERE / "probe.py"), kind, "--data", str(data),
            "--config", str(config_path), "--output", str(output)]
    if kind == "q_sensitivity":
        source = inside_runs(body["source"])
        if not (source / "completion.json").exists() or not (source / "public_initial_cnn.pt").exists():
            raise ValueError("Source must be a completed holdout run")
        args += ["--source", str(source)]
    log_path = OUT / "_logs" / f"{name}.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLCONFIGDIR=str(ROOT / ".cache" / "matplotlib"))
    process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    job = dict(id=name, kind=kind, config=cfg, source=body.get("source"),
               output=str(output.relative_to(ROOT)), total=total_trajectories(kind, cfg),
               started=time.time(), ended=None, status="running", returncode=None,
               events=[], process=process)
    jobs[name] = job
    threading.Thread(target=pump, args=(job, log_path), daemon=True).start()
    return public(job)


def pump(job, log_path):
    split = None
    with log_path.open("w") as log:
        for line in job["process"].stdout:
            log.write(line); log.flush()
            line = line.rstrip("\n")
            t = round(time.time() - job["started"], 3)
            if line.startswith("@@GP "):
                event = json.loads(line[5:])
                if event["type"] == "trajectory" and split:
                    event["split"] = split
            else:
                match = SPLIT_LINE.match(line)
                if match:
                    split = match.group(2)
                event = dict(type="log", text=line)
            event["t"] = t
            job["events"].append(event)
    code = job["process"].wait()
    job.update(ended=time.time(), returncode=code,
               status=job["status"] if job["status"] == "stopped" else ("done" if code == 0 else "failed"))


def public(job, since=0):
    return {k: v for k, v in job.items() if k not in ("process", "events")} | dict(
        events=job["events"][since:], event_count=len(job["events"]), now=time.time())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, status=200, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.send((HERE / "index.html").read_bytes(), content_type="text/html; charset=utf-8")
            if url.path == "/api/state":
                return self.send(dict(
                    configs={k: default_config(k) for k in KINDS},
                    runs=completed_runs(),
                    jobs=[public(j, len(j["events"])) for j in jobs.values()]))
            if url.path == "/api/job":
                return self.send(public(jobs[query["id"]], int(query.get("since", 0))))
            if url.path == "/api/result":
                return self.send(result(query["dir"]))
            if url.path.startswith("/runs/") and url.path.endswith(".png"):
                return self.send(inside_runs(url.path[1:]).read_bytes(), content_type="image/png")
            self.send({"error": "not found"}, 404)
        except (KeyError, ValueError, FileNotFoundError) as error:
            self.send({"error": str(error)}, 400)

    def do_POST(self):
        # Same-origin and DNS-rebinding guard: only pages served from this local server may launch runs.
        origin, host = self.headers.get("Origin"), self.headers.get("Host", "")
        if host.split(":")[0] not in ("127.0.0.1", "localhost") or (origin and urlparse(origin).netloc != host):
            return self.send({"error": "cross-origin request refused"}, 403)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/launch":
                return self.send(launch(body))
            if self.path == "/api/stop":
                job = jobs[body["id"]]
                if job["status"] == "running":
                    job["status"] = "stopped"
                    job["process"].terminate()
                return self.send(public(job, len(job["events"])))
            self.send({"error": "not found"}, 404)
        except (KeyError, ValueError, json.JSONDecodeError) as error:
            self.send({"error": str(error)}, 400)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8790))
    print(f"GAUSSPROOF dashboard on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
