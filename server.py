#!/usr/bin/env python3
"""Loopback web service for the mirror-quintic research workspace (Python 3.10+)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import mimetypes
import os
import re
import secrets
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent
STAGES = [
    {"id": "geometry", "title": "Geometry", "description": "Identify the mirror-quintic polytope, phase and Kähler ray."},
    {"id": "proposal", "title": "Proposal", "description": "Generate integer flux assignments and select target hits and controls."},
    {"id": "flux", "title": "Flux", "description": "Solve both complex F-terms and match the forecast local branch."},
    {"id": "stability", "title": "Stability", "description": "Compare radial wells at tree and first order, then challenge surviving solutions at quartic period order."},
    {"id": "review", "title": "Review", "description": "Collect conditional results and open calculations."},
]
STAGE_IDS = {s["id"] for s in STAGES}
MODE = {"id": "deterministic", "label": "Local deterministic pipeline", "llm_enabled": False}
SEED_ID = "reference-mirror-quintic"
PUBLIC_STATIC = {".html", ".js", ".mjs", ".css", ".png", ".jpg", ".jpeg", ".webp", ".avif", ".gif", ".svg", ".ico", ".woff", ".woff2", ".ttf"}
SCOPE = "Finite-order flux solutions and a two-field radial restriction on one mirror-quintic phase. Global and transverse stability remain open."


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(file.read()).hexdigest()


def save_report(path, obj):
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as file:
            json.dump(obj, file, allow_nan=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class APIError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def run_parameters(data):
    fields = {"target_w0", "max_g_s", "batch", "rounds"}
    if not isinstance(data, dict) or set(data) != fields:
        raise APIError(400, "Supply target_w0, max_g_s, batch and rounds.")
    window = data["target_w0"]
    def finite(v):
        return type(v) in (int, float) and abs(v) < 1e300 and math.isfinite(v)
    if not isinstance(window, list) or len(window) != 2 or not all(finite(v) for v in window) or not 0 <= window[0] < window[1]:
        raise APIError(400, "The |W₀| window needs two finite, increasing numbers at or above zero.")
    if not finite(data["max_g_s"]) or data["max_g_s"] <= 0:
        raise APIError(400, "The coupling limit must be positive and finite.")
    for key, lo, hi in (("batch", 2, 24), ("rounds", 1, 8)):
        if type(data[key]) is not int or not lo <= data[key] <= hi:
            raise APIError(400, f"{key.capitalize()} must be an integer between {lo} and {hi} for this interactive run.")
    return dict(data)


def slim_candidate(raw, round_number):
    flux = raw["checked_flux"]
    q4 = raw.get("period_order_4", {})
    passed = q4.get("joint_endpoint_preserved") if raw.get("checked_joint_pass") else raw.get("checked_joint_pass")
    criteria = raw.get("criteria", {})
    fails = [k for k,v in criteria.items() if v is False]
    if passed is True:
        reason = "The joint endpoint survived the quartic-period check on the specified ray."
    elif passed is None:
        reason = "Unresolved local flux or period branch."
    elif fails:
        reason = "Failed " + ", ".join(k.replace("_", " ") for k in fails) + "."
    else:
        reason = raw["status"].replace("_", " ") + "."
    return {"id": raw["id"], "round": round_number, "predicted_w0": raw.get("predicted_w0"),
            "measured_w0": raw.get("measured_w0"), "g_s": raw.get("measured_g_s"),
            "predicted_g_s": raw.get("forecast_g_s"), "passed": passed,
            "predicted_pass": raw.get("predicts_joint_pass"), "cubic_pass": raw.get("checked_joint_pass"),
            "quartic_pass": q4.get("joint_endpoint_preserved"), "status": raw["status"],
            "criteria": criteria, "reason": reason, "stage_id": "stability" if "orders" in raw else "flux",
            "stage": "stability" if "orders" in raw else "flux",
            "flux_charge": raw["n_flux_cover"], "rr_flux": flux["rr_flux"], "ns_flux": flux["ns_flux"],
            "gauge": "X0=1", "frozen_D": raw.get("frozen_D"), "required_abs_C": raw.get("required_abs_C"),
            "shortest_string_area": raw.get("shortest_listed_toric_curve_string"),
            "quartic_delta_w0": q4.get("deltas", {}).get("w0_abs")}


def new_run(id_, name, created, params, provenance):
    stages = [{**item, "status": "pending", "detail": "", "updated_at": None} for item in STAGES]
    return {"id": id_, "name": name, "created_at": created, "started_at": None, "finished_at": None,
            "status": "queued", "parameters": params, "stages": stages, "events": [], "candidates": [],
            "results": {"integer_pairs": None, "checked": 0, "passed": 0, "advanced": 0, "unresolved": 0, "rejected": 0},
            "scope": SCOPE, "provenance": provenance, "agent_mode": MODE["id"], "report_url": None}


def log_event(run, stage_id, message, **extra):
    timestamp = now()
    run["events"].append({"sequence": len(run["events"])+1, "at": timestamp, "timestamp": timestamp,
                          "stage_id": stage_id, "message": message, **extra})
    return timestamp


def counts(rows):
    return {"checked": len(rows), "advanced": sum(c["passed"] is True for c in rows),
            "passed": sum(c["passed"] is True for c in rows), "unresolved": sum(c["passed"] is None for c in rows),
            "rejected": sum(c["passed"] is False for c in rows)}


def finish(run, report, *, imported=False):
    rows = [slim_candidate(c, r["round"]) for r in report["rounds"] for c in r["checked"]]
    summary = report["summary"]
    run["candidates"] = rows
    run["results"] = {**summary, **counts(rows), "rounds_completed": len(report["rounds"]),
                      "next_order_queue": report["next_order_queue"], "next_calculations": report["next_calculations"],
                      "geometry_id": report["geometry_id"], "kappa_ray": report["kappa_ray"]}
    run["scope"] = report["scope"]
    run["status"] = "completed"
    run["report_url"] = "/api/runs/" + run["id"] + "/report"
    if not imported:
        run["finished_at"] = now()
    details = {"geometry": f"Matched {report['geometry_id']} and the stored toric phase.",
               "proposal": f"{summary['integer_pairs']} integer assignments in the search pool.",
               "flux": f"{sum(c['measured_w0'] is not None for c in rows)} of {len(rows)} checked assignments matched a local branch.",
               "stability": f"{sum(c['passed'] is True for c in rows)} passed the finite-order tests and quartic-period challenge.",
               "review": f"{len(report['next_order_queue'])} assignments in the follow-up queue."}
    for stage in run["stages"]:
        stage.update(status="completed", detail=details[stage["id"]])
        if not imported:
            stage["updated_at"] = run["finished_at"]


class Lab:
    def __init__(self, data_dir, pipeline_dir, runner=None):
        self.dir = Path(data_dir).resolve()
        self.pipeline = Path(pipeline_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.reports = self.dir / "reports"
        self.reports.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.worker = None
        self.runner = runner
        self.db = sqlite3.connect(self.dir / "lab.sqlite3", check_same_thread=False)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS suggestions (id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id), body TEXT NOT NULL);
        """)
        self.spec = json.loads((self.pipeline / "models/inverse_quintic.json").read_text())
        self.stamp = {"pipeline": "ds_search.inverse.run_inverse", "geometry_id": self.spec["geometry_id"],
                      "config_sha256": digest(self.pipeline / "models/inverse_quintic.json"),
                      "code_sha256": digest(self.pipeline / "ds_search/inverse.py"),
                      "data_sha256": {file: digest(self.pipeline / "data" / file) for file in ("mirror_quintic_ray.json","v05.gz")},
                      "local_only": True, "llm_enabled": False}
        with self.db:
            for (body,) in self.db.execute("SELECT body FROM runs"):
                run = json.loads(body)
                if run["status"] in ("running", "queued"):
                    self._failure(run, "Server stopped before the run finished.", "interrupted")
            if not self.db.execute("SELECT 1 FROM runs WHERE id=?", (SEED_ID,)).fetchone():
                source = self.pipeline / "results/inverse_search.json"
                report = json.loads(source.read_text())
                params = {k:report["spec"][k] for k in ("target_w0","max_g_s","batch","rounds")}
                timestamp = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                seed = new_run(SEED_ID, "Mirror quintic reference", timestamp, params,
                               {"source": "pipeline/results/inverse_search.json", "source_sha256": digest(source),
                                "created_at_basis": "Bundled report file modification time; execution time unavailable.",
                                "event_timing": "The archive contains outcomes without recorded stage timings.",
                                "geometry_id": report["geometry_id"], "kind": "imported_reference"})
                finish(seed, report, imported=True)
                log_event(seed, "review", "Imported the saved research report and reconstructed its stage summaries.")
                save_report(self.reports / (SEED_ID + ".json"), report)
                self._save(seed)

    def _save(self, run):
        self.db.execute("INSERT INTO runs (id,body) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
                        (run["id"], encode(run)))

    def _get(self, id_):
        row = self.db.execute("SELECT body FROM runs WHERE id=?", (id_,)).fetchone()
        if row is None:
            raise APIError(404, "Run not found.")
        return json.loads(row[0])

    def state(self):
        with self.lock:
            runs = [json.loads(b) for (b,) in self.db.execute("SELECT body FROM runs ORDER BY rowid DESC")]
            suggestions = [json.loads(b) for (b,) in self.db.execute("SELECT body FROM suggestions ORDER BY rowid DESC")]
            return {"runs": runs, "suggestions": suggestions, "stage_definitions": STAGES, "mode": MODE,
                    "active_run_id": next((r["id"] for r in runs if r["status"] in ("queued","running")), runs[0]["id"]),
                    "defaults": {k:self.spec[k] for k in ("target_w0","max_g_s","batch","rounds")}}

    def start(self, payload):
        params = run_parameters(payload)
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise APIError(409, "A run is already in progress.")
            id_ = "run-" + secrets.token_hex(8)
            spec = {**self.spec, **params}
            run = new_run(id_, f"Mirror quintic run {self.db.execute('SELECT COUNT(*) FROM runs').fetchone()[0]:02d}",
                          now(), params, {**self.stamp, "kind": "live_local_run", "spec_sha256": hashlib.sha256(encode(spec).encode()).hexdigest()})
            log_event(run, "geometry", "Queued a local deterministic search.")
            with self.db:
                self._save(run)
            self.worker = threading.Thread(target=self._execute, args=(id_,spec), daemon=False)
            self.worker.start()
            return run

    def _failure(self, run, message, status="failed"):
        run.update(status=status, finished_at=now(), error=message)
        active = [s for s in run["stages"] if s["status"] == "running"]
        for stage in active:
            stage.update(status="failed", detail=message)
        log_event(run, active[-1]["id"] if active else "review", message)
        self._save(run)

    def _execute(self, id_, spec):
        try:
            with self.lock, self.db:
                run = self._get(id_)
                run.update(status="running", started_at=now())
                self._save(run)
            def progress(event):
                with self.lock, self.db:
                    run = self._get(id_)
                    sid, msg = event["stage_id"], event["message"]
                    extra = {k:event[k] for k in ("round", "candidate_id", "integer_pairs", "selected", "checked") if k in event}
                    if "candidate" in event:
                        candidate = slim_candidate(event["candidate"], event["round"])
                        run["candidates"].append(candidate)
                        extra["candidate_id"] = candidate["id"]
                        run["results"].update(counts(run["candidates"]))
                    if "integer_pairs" in event:
                        run["results"]["integer_pairs"] = event["integer_pairs"]
                    # The search alternates proposal, flux and stability work across active rounds.
                    for stage in run["stages"]:
                        if stage["id"] == sid:
                            stage.update(status="completed" if event.get("complete") else "running", detail=msg, updated_at=now())
                        elif stage["status"] == "running":
                            stage["status"] = "completed"
                    log_event(run, sid, msg, **extra)
                    self._save(run)
            runner = self.runner
            if runner is None:
                if str(self.pipeline) not in sys.path:
                    sys.path.insert(0, str(self.pipeline))
                from ds_search.inverse import run_inverse
                runner = run_inverse
            report = runner(spec, model=None, on_progress=progress)
            save_report(self.reports / (id_+".json"), report)
            with self.lock, self.db:
                run = self._get(id_)
                finish(run, report)
                run["provenance"]["report_sha256"] = digest(self.reports / (id_+".json"))
                log_event(run, "review", "Saved the full research report and the follow-up queue.")
                self._save(run)
        except Exception as exc:
            with self.lock, self.db:
                self._failure(self._get(id_), f"Research run failed: {type(exc).__name__}: {exc}")

    def suggestion(self, data):
        if not isinstance(data,dict) or set(data) != {"run_id","stage_id","text"}:
            raise APIError(400, "Supply the run, stage and suggestion text.")
        if not isinstance(data["run_id"],str) or not isinstance(data["stage_id"],str) or data["stage_id"] not in (STAGE_IDS | {"run"}):
            raise APIError(400, "Choose an existing run and stage.")
        if not isinstance(data["text"],str) or not 1 <= len(data["text"].strip()) <= 4000:
            raise APIError(400, "Suggestions need between 1 and 4,000 characters.")
        with self.lock, self.db:
            self._get(data["run_id"])
            item = {**data, "text":data["text"].strip(), "id":"note-"+secrets.token_hex(8),
                    "status":"open", "created_at":now(), "updated_at":None}
            self.db.execute("INSERT INTO suggestions VALUES (?,?,?)", (item["id"],item["run_id"],encode(item)))
            return item

    def disposition(self, id_, payload):
        if not isinstance(payload,dict) or set(payload)!={"status"} or payload["status"] not in ("open","reviewed"):
            raise APIError(400, "Status must be open or reviewed.")
        with self.lock, self.db:
            row = self.db.execute("SELECT body FROM suggestions WHERE id=?", (id_,)).fetchone()
            if not row:
                raise APIError(404, "Suggestion not found.")
            item = {**json.loads(row[0]), "status":payload["status"], "updated_at":now()}
            self.db.execute("UPDATE suggestions SET body=? WHERE id=?", (encode(item),id_))
            return item

    def close(self):
        if self.worker:
            self.worker.join()
        self.db.close()


class Handler(BaseHTTPRequestHandler):
    server_version = "VacuumLab/1"
    def _check_local(self):
        hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.server.server_port == 80:
            hosts |= {"127.0.0.1","localhost"}
        host = self.headers.get("Host","").lower()
        origin = self.headers.get("Origin")
        if host not in hosts or (origin and origin != "http://" + host):
            raise APIError(403, "Only requests from this local workspace are accepted.")
        if self.command in ("POST","PATCH") and self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise APIError(403, "Cross-site updates are unavailable.")

    def _body(self):
        if self.headers.get_content_type() != "application/json":
            raise APIError(415, "Use application/json.")
        try:
            length = int(self.headers.get("Content-Length","-1"))
        except ValueError:
            length = -1
        if not 1 <= length <= 32768:
            raise APIError(413, "Invalid request body length.")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise APIError(400, "Invalid JSON.") from exc

    def _bytes(self, status, body, mime, *, attachment=False):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        if attachment:
            self.send_header("Content-Disposition",'attachment; filename="inverse-search-report.json"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, data):
        self._bytes(status,encode(data).encode(),"application/json; charset=utf-8")

    def _route(self):
        self._check_local()
        path = unquote(urlsplit(self.path).path)
        lab = self.server.lab
        if self.command in ("GET","HEAD"):
            if path == "/api/state":
                return self._json(200,lab.state())
            m = re.fullmatch(r"/api/runs/([a-zA-Z0-9_-]{1,80})/report",path)
            if m:
                report = lab.reports / (m[1]+".json")
                if not report.is_file():
                    raise APIError(404,"No completed report is available for this run.")
                return self._bytes(200,report.read_bytes(),"application/json",attachment=True)
            if path == "/": path = "/index.html"
            if any(part.startswith(".") or part in ("pipeline","tests","__pycache__") for part in path.split("/")) or not path.startswith("/"):
                raise APIError(404,"Not found.")
            root = self.server.static_root
            file = (root / path.lstrip("/")).resolve()
            if not file.is_relative_to(root) or file.suffix.lower() not in PUBLIC_STATIC or not file.is_file():
                raise APIError(404,"Not found.")
            return self._bytes(200,file.read_bytes(),mimetypes.guess_type(file.name)[0] or "application/octet-stream")
        if self.command == "POST" and path == "/api/runs":
            run = lab.start(self._body())
            return self._json(202,{"id":run["id"],"run":run})
        if self.command == "POST" and path == "/api/suggestions":
            item = lab.suggestion(self._body())
            return self._json(201,{"id":item["id"],"suggestion":item})
        m = re.fullmatch(r"/api/suggestions/([a-zA-Z0-9_-]{1,80})",path)
        if self.command == "PATCH" and m:
            item = lab.disposition(m[1],self._body())
            return self._json(200,{"id":item["id"],"suggestion":item})
        raise APIError(404,"Not found.")

    def handle_http(self):
        try:
            return self._route()
        except APIError as exc:
            self._json(exc.status,{"error":str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.log_error("Failed while handling request")
            self._json(500,{"error":"The workspace could not complete the request."})
    do_GET = do_HEAD = do_POST = do_PATCH = handle_http


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port, lab, static_root):
        self.lab = lab
        self.static_root = Path(static_root).resolve()
        super().__init__(("127.0.0.1",port),Handler)
    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(10)
        return sock, addr


def main():
    import fcntl
    parser = argparse.ArgumentParser(description="Serve the local de Sitter research workspace.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".lab-data")
    parser.add_argument("--pipeline-dir", type=Path, default=ROOT / "pipeline")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    static = ROOT / "static" if (ROOT / "static/index.html").exists() else ROOT
    with (args.data_dir / ".server.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "This local workspace is already open in another server.\n")
        with contextlib.closing(Lab(args.data_dir, args.pipeline_dir)) as lab:
            with LocalServer(args.port,lab,static) as server:
                print(f"Vacuum Lab is ready at http://127.0.0.1:{server.server_port}",flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass


if __name__ == "__main__":
    main()
