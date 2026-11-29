"""Live training dashboard server for PRNT.

Pure Python stdlib HTTP server reading `runs/*/config.json` and `runs/*/metrics.jsonl`
safely while training is actively appending.

Usage:
    uv run python -m prnt.dashboard --port 8770 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from prnt.replay import WatchManager, resolve_checkpoint_path

STATIC_DIR = Path(__file__).resolve().parent / "dashboard_static"
LIVE_THRESHOLD_SECONDS = 180.0
SYSTEM_CACHE_TTL_SECONDS = 2.0
MAX_POST_BODY_BYTES = 65_536

STATIC_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return None


def is_safe_run_name(name: str) -> bool:
    """Validate that a run name is a single safe directory component."""
    if not name or name in (".", ".."):
        return False
    if name.startswith(".") or ".." in name:
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    return True


def resolve_run_dir(runs_dir: Path, name: str) -> Path | None:
    """Resolve `runs_dir / name` strictly inside `runs_dir`."""
    if not is_safe_run_name(name):
        return None
    try:
        base = runs_dir.resolve()
        candidate = (base / name).resolve()
    except OSError:
        return None
    if candidate.parent != base or not candidate.is_dir():
        return None
    return candidate


def _has_run_artifacts(run_dir: Path) -> bool:
    return (run_dir / "config.json").is_file() or (run_dir / "metrics.jsonl").is_file()


class MetricsCache:
    """Thread-safe mtime/size cache for parsed `config.json` and `metrics.jsonl`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._config_cache: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}
        self._metrics_cache: dict[Path, tuple[tuple[int, int], list[dict[str, Any]], int]] = {}

    def read_config(self, run_dir: Path) -> dict[str, Any]:
        path = run_dir / "config.json"
        try:
            st = path.stat()
        except OSError:
            return {}
        sig = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._config_cache.get(path)
            if hit is not None and hit[0] == sig:
                return hit[1]
        try:
            parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return {}
        if not isinstance(parsed, dict):
            return {}
        clean = _sanitize_json_value(parsed)
        with self._lock:
            self._config_cache[path] = (sig, clean)
        return clean

    def read_metrics(self, run_dir: Path) -> tuple[list[dict[str, Any]], int]:
        path = run_dir / "metrics.jsonl"
        try:
            st = path.stat()
        except OSError:
            return [], 0
        sig = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._metrics_cache.get(path)
            if hit is not None and hit[0] == sig:
                return hit[1], hit[2]

        rows: list[dict[str, Any]] = []
        skipped = 0
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except ValueError:
                        skipped += 1
                        continue
                    if not isinstance(parsed, dict):
                        skipped += 1
                        continue
                    rows.append(_sanitize_json_value(parsed))
        except OSError:
            return [], 0

        with self._lock:
            self._metrics_cache[path] = (sig, rows, skipped)
        return rows, skipped


def _run_timestamps(run_dir: Path) -> tuple[float, float]:
    """Return `(updated_at, started_at)` from known run files."""
    mtimes: list[float] = []
    for fname in ("metrics.jsonl", "config.json", "latest.pt", "best.pt"):
        try:
            mtimes.append((run_dir / fname).stat().st_mtime)
        except OSError:
            continue
    if not mtimes:
        try:
            mt = run_dir.stat().st_mtime
            return mt, mt
        except OSError:
            return 0.0, 0.0
    return max(mtimes), min(mtimes)


def summarize_run(
    run_dir: Path,
    cache: MetricsCache,
    *,
    now: float | None = None,
    live_threshold_s: float = LIVE_THRESHOLD_SECONDS,
) -> dict[str, Any]:
    """Build summary metadata for one run directory."""
    now_ts = time.time() if now is None else now
    config = cache.read_config(run_dir)
    metrics, skipped = cache.read_metrics(run_dir)
    updated_at, started_at = _run_timestamps(run_dir)

    latest = metrics[-1] if metrics else {}
    latest_step = _to_float(latest.get("step"))
    total_steps_raw = _to_float(config.get("total_steps"))
    total_steps = (
        int(total_steps_raw) if total_steps_raw is not None and total_steps_raw > 0 else None
    )

    progress_pct: float | None = None
    if latest_step is not None and total_steps is not None and total_steps > 0:
        progress_pct = min(100.0, max(0.0, 100.0 * latest_step / total_steps))

    is_done = (
        latest_step is not None and total_steps is not None and latest_step >= float(total_steps)
    )
    age_s = max(0.0, now_ts - updated_at) if updated_at > 0 else float("inf")
    if is_done:
        status = "done"
    elif updated_at > 0 and age_s <= live_threshold_s:
        status = "live"
    else:
        status = "idle"

    latest_sps = _to_float(latest.get("sps"))
    recent_sps_vals = [
        v for row in metrics[-10:] if (v := _to_float(row.get("sps"))) is not None and v > 0
    ]
    mean_recent_sps = sum(recent_sps_vals) / len(recent_sps_vals) if recent_sps_vals else latest_sps

    eta_seconds: float | None = None
    if (
        status == "live"
        and total_steps is not None
        and latest_step is not None
        and mean_recent_sps is not None
        and mean_recent_sps > 0
    ):
        remaining = max(0.0, float(total_steps) - latest_step)
        eta_seconds = remaining / mean_recent_sps

    best_eval_win_rate: float | None = None
    latest_eval_win_rate: float | None = None
    latest_eval_mean_ante: float | None = None
    latest_eval_mean_rounds: float | None = None
    for row in metrics:
        ev_wr = _to_float(row.get("eval_win_rate"))
        if ev_wr is not None:
            latest_eval_win_rate = ev_wr
            if best_eval_win_rate is None or ev_wr > best_eval_win_rate:
                best_eval_win_rate = ev_wr
        ev_ante = _to_float(row.get("eval_mean_ante"))
        if ev_ante is not None:
            latest_eval_mean_ante = ev_ante
        ev_rnd = _to_float(row.get("eval_mean_rounds"))
        if ev_rnd is not None:
            latest_eval_mean_rounds = ev_rnd

    return {
        "name": run_dir.name,
        "status": status,
        "updated_at": updated_at,
        "started_at": started_at,
        "num_updates": len(metrics),
        "skipped_lines": skipped,
        "latest_update": _to_float(latest.get("update")),
        "latest_step": latest_step,
        "total_steps": total_steps,
        "progress_pct": progress_pct,
        "latest_sps": latest_sps,
        "mean_recent_sps": mean_recent_sps,
        "eta_seconds": eta_seconds,
        "best_eval_win_rate": best_eval_win_rate,
        "latest_eval_win_rate": latest_eval_win_rate,
        "latest_train_win_rate": _to_float(latest.get("train_win_rate")),
        "latest_train_mean_ante": _to_float(latest.get("train_mean_ante")),
        "latest_train_mean_rounds": _to_float(latest.get("train_mean_rounds")),
        "latest_eval_mean_ante": latest_eval_mean_ante,
        "latest_eval_mean_rounds": latest_eval_mean_rounds,
        "config": config,
    }


def list_runs(
    runs_dir: Path,
    cache: MetricsCache,
    *,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Discover and summarize all run subdirectories sorted by newest activity first."""
    if not runs_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    try:
        with os.scandir(runs_dir) as it:
            entries = list(it)
    except OSError:
        return []

    for entry in entries:
        if not entry.is_dir():
            continue
        if not is_safe_run_name(entry.name):
            continue
        run_path = Path(entry.path)
        if not _has_run_artifacts(run_path):
            continue
        summaries.append(summarize_run(run_path, cache, now=now))

    summaries.sort(key=lambda r: (-float(r["updated_at"]), str(r["name"])))
    return summaries


def get_run_detail(
    runs_dir: Path,
    name: str,
    cache: MetricsCache,
    *,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return full config, metrics list, and summary for one run."""
    run_dir = resolve_run_dir(runs_dir, name)
    if run_dir is None or not _has_run_artifacts(run_dir):
        return None
    config = cache.read_config(run_dir)
    metrics, skipped = cache.read_metrics(run_dir)
    summary = summarize_run(run_dir, cache, now=now)
    return {
        "name": name,
        "summary": summary,
        "config": config,
        "metrics": metrics,
        "skipped_lines": skipped,
    }


def query_nvidia_smi() -> dict[str, Any] | None:
    """Query primary GPU stats via `nvidia-smi`; returns None if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 5:
        return None

    def _parse_num(raw: str) -> float | None:
        try:
            val = float(raw)
            return val if math.isfinite(val) else None
        except ValueError:
            return None

    return {
        "name": parts[0],
        "utilization_pct": _parse_num(parts[1]),
        "memory_used_mb": _parse_num(parts[2]),
        "memory_total_mb": _parse_num(parts[3]),
        "temperature_c": _parse_num(parts[4]),
    }


class SystemMonitor:
    """TTL-cached GPU monitor."""

    def __init__(self, ttl_seconds: float = SYSTEM_CACHE_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._cached_payload: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self._cached_payload is not None and (now - self._cached_at) < self._ttl:
                return self._cached_payload
        gpu = query_nvidia_smi()
        payload = {"gpu": gpu, "timestamp": time.time()}
        with self._lock:
            self._cached_payload = payload
            self._cached_at = time.monotonic()
        return payload


class DashboardState:
    """Shared state attached to `DashboardServer`."""

    def __init__(
        self,
        runs_dir: Path,
        *,
        static_dir: Path = STATIC_DIR,
        verbose: bool = False,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.static_dir = Path(static_dir)
        self.cache = MetricsCache()
        self.system_monitor = SystemMonitor()
        self.watch_manager = WatchManager(self.runs_dir)
        self.verbose = verbose


class DashboardServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        state: DashboardState,
    ) -> None:
        self.state = state
        super().__init__(server_address, DashboardHandler)


class DashboardHandler(http.server.BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._serve_static_file("index.html")
            return

        if path.startswith("/static/"):
            rel = urllib.parse.unquote(path.removeprefix("/static/"))
            self._serve_static_file(rel)
            return

        if path == "/api/runs":
            runs = list_runs(self.server.state.runs_dir, self.server.state.cache)
            self._send_json(runs)
            return

        if path.startswith("/api/runs/"):
            raw_name = path.removeprefix("/api/runs/")
            name = urllib.parse.unquote(raw_name)
            if not is_safe_run_name(name):
                self._send_json({"error": "invalid run name"}, status=400)
                return
            detail = get_run_detail(self.server.state.runs_dir, name, self.server.state.cache)
            if detail is None:
                self._send_json({"error": "run not found"}, status=404)
                return
            self._send_json(detail)
            return

        if path == "/api/system":
            payload = self.server.state.system_monitor.snapshot()
            self._send_json(payload)
            return

        if path == "/api/checkpoints":
            checkpoints = self.server.state.watch_manager.list_checkpoints()
            self._send_json(_sanitize_json_value(checkpoints))
            return

        if path == "/api/watch/options":
            self._send_json(self.server.state.watch_manager.options_payload())
            return

        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/watch/start":
            body = self._read_json_body()
            if body is None:
                return
            checkpoint = body.get("checkpoint")
            if checkpoint is not None and not isinstance(checkpoint, str):
                self._send_json({"error": "checkpoint must be a string or null"}, status=400)
                return
            if isinstance(checkpoint, str) and checkpoint.strip():
                ckpt_clean = checkpoint.strip()
                parts = ckpt_clean.split("/")
                if (
                    len(parts) != 2
                    or not is_safe_run_name(parts[0])
                    or not is_safe_run_name(parts[1])
                    or not parts[1].endswith(".pt")
                ):
                    self._send_json({"error": "invalid checkpoint path"}, status=400)
                    return
                if resolve_checkpoint_path(self.server.state.runs_dir, ckpt_clean) is None:
                    self._send_json({"error": "checkpoint not found"}, status=404)
                    return

            seed = body.get("seed")
            if seed is not None and not isinstance(seed, str):
                self._send_json({"error": "seed must be a string or null"}, status=400)
                return
            back = body.get("back", "b_red")
            if not isinstance(back, str):
                self._send_json({"error": "back must be a string"}, status=400)
                return
            stake = body.get("stake", 1)
            if isinstance(stake, bool) or not isinstance(stake, int):
                self._send_json({"error": "stake must be an integer (1..8)"}, status=400)
                return
            greedy = body.get("greedy", True)
            if not isinstance(greedy, bool):
                self._send_json({"error": "greedy must be a boolean"}, status=400)
                return

            try:
                payload = self.server.state.watch_manager.start_session(
                    checkpoint=checkpoint,
                    seed=seed,
                    back=back,
                    stake=stake,
                    greedy=greedy,
                )
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
                return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            except Exception as exc:
                self._send_json({"error": f"failed to start watch session: {exc}"}, status=500)
                return

            self._send_json(_sanitize_json_value(payload))
            return

        if path == "/api/watch/step":
            body = self._read_json_body()
            if body is None:
                return
            session_id = body.get("session_id")
            if not isinstance(session_id, str) or not session_id.strip():
                self._send_json({"error": "session_id is required"}, status=400)
                return
            steps = body.get("steps", 1)
            if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= 10):
                self._send_json({"error": "steps must be an integer between 1 and 10"}, status=400)
                return
            try:
                payload = self.server.state.watch_manager.step_session(
                    session_id.strip(), steps=steps
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
                return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            except Exception as exc:
                self._send_json({"error": f"failed to step watch session: {exc}"}, status=500)
                return

            self._send_json(_sanitize_json_value(payload))
            return

        self._send_json({"error": "not found"}, status=404)

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json({"error": "invalid Content-Length"}, status=400)
            return None
        if length < 0 or length > MAX_POST_BODY_BYTES:
            self._send_json({"error": "request body too large"}, status=413)
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json({"error": "invalid JSON body"}, status=400)
            return None
        if not isinstance(parsed, dict):
            self._send_json({"error": "JSON body must be an object"}, status=400)
            return None
        return parsed

    def _serve_static_file(self, rel_name: str) -> None:
        if (
            not rel_name
            or "/" in rel_name
            or "\\" in rel_name
            or ".." in rel_name
            or rel_name.startswith(".")
        ):
            self._send_json({"error": "invalid asset path"}, status=400)
            return
        static_root = self.server.state.static_dir.resolve()
        candidate = (static_root / rel_name).resolve()
        if candidate.parent != static_root or not candidate.is_file():
            self._send_json({"error": "asset not found"}, status=404)
            return
        content_type = STATIC_CONTENT_TYPES.get(
            candidate.suffix.lower(), "application/octet-stream"
        )
        body = candidate.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, *, status: int = 200) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if self.server.state.verbose:
            super().log_message(format, *args)


def create_server(
    runs_dir: Path | str = "runs",
    host: str = "127.0.0.1",
    port: int = 8770,
    *,
    verbose: bool = False,
) -> DashboardServer:
    """Create a configured `DashboardServer` instance without starting its loop."""
    state = DashboardState(Path(runs_dir), verbose=verbose)
    return DashboardServer((host, port), state)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live training dashboard for Balatro RL.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8770, help="Port to listen on (default: 8770)")
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory containing training run subdirectories (default: runs)",
    )
    parser.add_argument("--verbose", action="store_true", help="Log every HTTP request")
    args = parser.parse_args(argv)

    server = create_server(args.runs_dir, host=args.host, port=args.port, verbose=args.verbose)
    display_host = "localhost" if args.host in ("0.0.0.0", "127.0.0.1") else args.host
    print(
        f"Balatro RL dashboard: http://{display_host}:{args.port} "
        f"(bound to {args.host}, runs={Path(args.runs_dir).resolve()})  [Ctrl+C to stop]",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
