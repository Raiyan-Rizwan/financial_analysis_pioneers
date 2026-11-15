"""Live training monitor. Serves a dashboard at http://localhost:8765 that polls /status every 2 seconds.

Reads results/accuracy/progress/events.jsonl (written by run.py) and plan.json (which methods are expected), and
checks which prediction files exist.

    .venv/bin/python experiments/accuracy/monitor/server.py
"""

import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "results" / "accuracy"
EVENTS = RES / "progress" / "events.jsonl"
PLAN = RES / "progress" / "plan.json"
PORT = 8765


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_events():
    if not EVENTS.exists():
        return []
    out = []
    with open(EVENTS) as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line being written right now
    return out


def pred_path(target, horizon, method):
    suffix = ("" if horizon == 5 else f"_h{horizon}") + ("" if target == "up" else f"_{target}")
    return RES / f"preds{suffix}" / f"{method}.npy"


def method_status(name, target, horizon, events, now):
    ev = [e for e in events if e.get("method") == name and e.get("target") == target and e.get("horizon") == horizon]
    starts = [i for i, e in enumerate(ev) if e["kind"] == "method_start"]
    done_file = pred_path(target, horizon, name).exists()
    st = {"name": name, "state": "queued"}
    if not starts:
        if done_file:
            st["state"] = "done"
        return st
    run = ev[starts[-1]:]
    start = run[0]
    end = next((e for e in run if e["kind"] == "method_end"), None)
    n_folds, n_seeds, n_train = start["n_folds"], start.get("n_seeds", 0), start["n_train"]
    per_fold = max(n_seeds, 1)
    seed_ends = [e for e in run if e["kind"] == "seed_end"]
    fold_ends = [e for e in run if e["kind"] == "fold_end"]
    epochs = [e for e in run if e["kind"] == "epoch"]
    seed_starts = [e for e in run if e["kind"] == "seed_start"]
    runs_done = len(seed_ends) if n_seeds else len(fold_ends)
    runs_total = n_folds * per_fold
    images_done = sum(e["images"] for e in epochs)
    last = run[-1]
    elapsed = (end["t"] if end else now) - start["t"]
    st.update(n_folds=n_folds, n_seeds=n_seeds, runs_done=runs_done, runs_total=runs_total,
              images_done=images_done, elapsed=elapsed, started=start["t"],
              params=seed_starts[-1]["params"] if seed_starts else None)
    if end:
        st.update(state="done", accuracy=end.get("accuracy"), runs_done=runs_total)
        return st
    if not alive(start["pid"]):
        st["state"] = "stopped"
        return st
    st["state"] = "running"
    fold = last.get("fold", 0)
    in_fold = [e for e in seed_starts if e.get("fold") == fold]
    cur_seed_start = in_fold[-1] if in_fold else None  # None right after a fold starts, before its first seed
    cur_epochs = [e for e in epochs if cur_seed_start and e["t"] >= cur_seed_start["t"]]
    seeds_in_fold = len(in_fold)
    max_ep = (cur_seed_start or (seed_starts[-1] if seed_starts else {})).get("max_epochs", 15)
    # epochs per completed run, to estimate how long runs that haven't happened yet will be
    avg_ep = (sum(e["epochs"] for e in seed_ends) / len(seed_ends)) if seed_ends else max_ep * 0.6
    remaining = 0.0
    if n_seeds:
        if cur_seed_start:
            remaining += max(avg_ep - len(cur_epochs), 1) * n_train[fold]                  # current run
        remaining += (n_seeds - seeds_in_fold) * avg_ep * n_train[fold]                     # rest of this fold
        remaining += sum(n_train[k] for k in range(fold + 1, n_folds)) * n_seeds * avg_ep  # later folds
    rate = images_done / elapsed if elapsed > 0 and images_done else None
    st.update(fold=fold, seed_index=seeds_in_fold, epoch=len(cur_epochs),
              max_epochs=max_ep,
              n_train=n_train[fold], val_losses=[round(e["val_loss"], 4) for e in cur_epochs],
              images_left=int(remaining), images_per_sec=rate,
              eta=(remaining / rate) if rate else None, last_event=now - last["t"],
              updates_left=int(remaining / 32))
    return st


def processes():
    try:
        out = subprocess.run(["ps", "-eo", "pid,etime,time,%cpu,command"], capture_output=True, text=True).stdout
    except OSError:
        return []
    rows = []
    for line in out.splitlines()[1:]:
        if "accuracy/run.py" in line and "grep" not in line:
            pid, etime, cpu_time, cpu, *cmd = line.split()
            cmd = " ".join(cmd)
            rows.append(dict(pid=int(pid), elapsed=etime, cpu_time=cpu_time, cpu=float(cpu),
                             methods=cmd.split("--methods", 1)[-1].strip() if "--methods" in cmd else cmd))
    return rows


def status():
    now = time.time()
    events = read_events()
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else []
    jobs = []
    for job in plan:
        ms = [method_status(m, job.get("target", "up"), job.get("horizon", 5), events, now) for m in job["methods"]]
        known = job.get("accuracy", {})  # accuracies of runs that finished before progress logging existed
        for m, label in zip(ms, job.get("labels", job["methods"])):
            m["label"] = label
            if m["state"] == "done" and m.get("accuracy") is None and m["name"] in known:
                m["accuracy"] = known[m["name"]]
        jobs.append(dict(title=job["title"], question=job.get("question", ""), methods=ms))
    return dict(now=now, jobs=jobs, processes=processes())


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/status"):
            body, ctype = json.dumps(status()).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Training monitor on http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
