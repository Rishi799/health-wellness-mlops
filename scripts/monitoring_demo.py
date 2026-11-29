"""One-command launcher for the Docker Compose monitoring stack.

Checks prerequisites, starts the stack, verifies all services, warms up the
dashboard with traffic, and optionally runs the drift demo or tears everything
down.

    python -m scripts.monitoring_demo              # start + warm-up + open browser
    python -m scripts.monitoring_demo --drift      # also run drift scenarios
    python -m scripts.monitoring_demo --stop       # tear down (preserve volumes)
    python -m scripts.monitoring_demo --no-browser # skip opening the browser
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import webbrowser
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]

PLACEHOLDER_PASSWORDS = {"CHANGE_ME_BEFORE_RUNNING", ""}

API_URL = "http://localhost:8000"
PROMETHEUS_URL = "http://localhost:9090"
GRAFANA_URL = "http://localhost:3000"
DASHBOARD_UID = "health-wellness-api"
DASHBOARD_URL = f"{GRAFANA_URL}/d/{DASHBOARD_UID}?refresh=5s&from=now-15m&to=now"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
HEALTH_TIMEOUT = 180


# ── helpers ─────────────────────────────────────────────────────────────────


def _print_step(msg: str) -> None:
    print(f"\n{'─' * 60}\n  ▸ {msg}\n{'─' * 60}")


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _read_env_password(env_path: Path) -> str | None:
    """Return the GRAFANA_ADMIN_PASSWORD value from a .env file, or None."""
    if not env_path.is_file():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        if key.strip() == "GRAFANA_ADMIN_PASSWORD":
            return value.strip()
    return None


def _http_get_json(url: str, *, timeout: float = 5) -> dict:
    with urlopen(url, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read())


# ── preflight checks ───────────────────────────────────────────────────────


def check_docker() -> None:
    """Verify Docker daemon is reachable."""
    _print_step("Checking Docker availability")
    result = _run(["docker", "info"], check=False)
    if result.returncode != 0:
        print("ERROR: Docker is not running or not installed.", file=sys.stderr)
        print("Please start Docker Desktop / the Docker daemon and retry.", file=sys.stderr)
        raise SystemExit(2)
    print("  Docker is available ✓")


def check_env_password() -> None:
    """Validate that .env has a non-placeholder Grafana password."""
    _print_step("Validating .env Grafana password")
    env_path = ROOT / ".env"
    password = _read_env_password(env_path)
    if password is None:
        print(f"ERROR: GRAFANA_ADMIN_PASSWORD not found in {env_path}", file=sys.stderr)
        print("Copy .env.example to .env and set a real password.", file=sys.stderr)
        raise SystemExit(2)
    if password in PLACEHOLDER_PASSWORDS:
        print(f"ERROR: GRAFANA_ADMIN_PASSWORD in {env_path} is still a placeholder.",
              file=sys.stderr)
        print("Replace it with a real password before running.", file=sys.stderr)
        raise SystemExit(2)
    print("  Grafana password is set (not printed) ✓")


# ── stack lifecycle ─────────────────────────────────────────────────────────


def start_stack() -> None:
    _print_step("Starting Docker Compose stack")
    result = _run(
        ["docker", "compose", "up", "-d", "--build", "--wait"],
        check=False,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        print("ERROR: docker compose up failed.", file=sys.stderr)
        raise SystemExit(1)
    print("  Stack started ✓")


def stop_stack() -> None:
    _print_step("Stopping Docker Compose stack (preserving named volumes)")
    result = _run(["docker", "compose", "down"], check=False)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        print("ERROR: docker compose down failed.", file=sys.stderr)
        raise SystemExit(result.returncode or 1)
    print("  Stack stopped ✓")


# ── health polling ──────────────────────────────────────────────────────────


def wait_for_api(timeout: int = HEALTH_TIMEOUT) -> None:
    _print_step(f"Polling API health ({API_URL}/health) for up to {timeout}s")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            data = _http_get_json(f"{API_URL}/health")
            if data.get("status") == "healthy":
                print(f"  API healthy: {json.dumps(data)}")
                return
        except (OSError, URLError, ValueError):
            pass
        time.sleep(2)
    print("ERROR: API did not become healthy within the timeout.", file=sys.stderr)
    raise SystemExit(1)


def verify_prometheus() -> None:
    _print_step("Verifying Prometheus target")
    try:
        data = _http_get_json(f"{PROMETHEUS_URL}/api/v1/targets")
    except (OSError, URLError, HTTPException, ValueError) as exc:
        print(f"ERROR: Could not reach Prometheus — {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    inner = data.get("data") if isinstance(data, dict) else None
    targets = inner.get("activeTargets") if isinstance(inner, dict) else None
    matching_healths: list[object] = []
    if isinstance(targets, list):
        for target in targets:
            if not isinstance(target, dict):
                continue
            labels = target.get("labels")
            if isinstance(labels, dict) and labels.get("job") == "health-wellness-api":
                health = target.get("health")
                if health == "up":
                    print(f"  Prometheus target '{labels['job']}' is UP ✓")
                    return
                matching_healths.append(health)

    if matching_healths:
        print(
            f"ERROR: Prometheus target 'health-wellness-api' is not up (health={matching_healths!r}).",
            file=sys.stderr,
        )
    else:
        print(
            "ERROR: Prometheus target 'health-wellness-api' not found in activeTargets.",
            file=sys.stderr,
        )
    raise SystemExit(1)


def verify_grafana() -> None:
    _print_step("Verifying Grafana health")
    try:
        data = _http_get_json(f"{GRAFANA_URL}/api/health")
    except (OSError, URLError, HTTPException, ValueError) as exc:
        print(f"ERROR: Could not reach Grafana — {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if isinstance(data, dict) and data.get("database") == "ok":
        print("  Grafana is healthy ✓")
        return

    print(f"ERROR: Grafana health check failed: {data}", file=sys.stderr)
    raise SystemExit(1)


# ── warm-up traffic ─────────────────────────────────────────────────────────


def warm_up() -> None:
    _print_step("Warming up dashboard (150 rows @ 10 req/s + 5 invalid)")
    import pandas as pd
    from scripts.simulate_traffic import replay_batch

    frame = pd.read_csv(TEST_CSV)
    summary = replay_batch(frame, API_URL, rate=10, limit=150, bad=5)
    print(f"  Traffic summary: {json.dumps(summary, indent=2)}")


# ── browser + info ──────────────────────────────────────────────────────────


def open_browser() -> None:
    _print_step("Opening Grafana dashboard in browser")
    webbrowser.open(DASHBOARD_URL)
    print(f"  Opened: {DASHBOARD_URL}")


def print_urls() -> None:
    _print_step("Service URLs")
    print(f"  API docs:            {API_URL}/docs")
    print(f"  Prometheus targets:  {PROMETHEUS_URL}/targets")
    print(f"  Grafana dashboard:   {DASHBOARD_URL}")
    print(f"\n  Next: run the drift demo with:")
    print(f"    python -m scripts.drift_demo")


# ── drift ───────────────────────────────────────────────────────────────────


def run_drift() -> int:
    """Run the drift demo subprocess and return its exit code."""
    _print_step("Running drift demo (python -m scripts.drift_demo)")
    result = subprocess.run([sys.executable, "-m", "scripts.drift_demo"], check=False)
    if result.returncode != 0:
        print(f"WARNING: drift demo exited with code {result.returncode}", file=sys.stderr)
    return result.returncode


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stop", action="store_true",
        help="Tear down the stack (docker compose down, preserving named volumes) and exit.",
    )
    parser.add_argument(
        "--drift", action="store_true",
        help="Run the drift demo (python -m scripts.drift_demo) after warm-up.",
    )
    parser.add_argument(
        "--no-browser", action="store_true",
        help="Skip opening the Grafana dashboard in the browser.",
    )
    args = parser.parse_args(argv)

    # ── stop mode ───────────────────────────────────────────────────────
    if args.stop:
        stop_stack()
        return 0

    # ── preflight ───────────────────────────────────────────────────────
    check_docker()
    check_env_password()

    # ── start + verify ──────────────────────────────────────────────────
    start_stack()
    wait_for_api()
    verify_prometheus()
    verify_grafana()

    # ── warm-up ─────────────────────────────────────────────────────────
    warm_up()

    # ── browser + info ──────────────────────────────────────────────────
    if not args.no_browser:
        open_browser()
    print_urls()

    # ── optional drift ──────────────────────────────────────────────────
    if args.drift:
        return run_drift()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
