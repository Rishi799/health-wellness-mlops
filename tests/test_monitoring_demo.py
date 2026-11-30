"""Tests for the one-command monitoring stack launcher (scripts/monitoring_demo.py).

All Docker, HTTP, and browser operations are mocked — no containers, network,
or real browser activity needed.
"""

from __future__ import annotations

import json
import subprocess
from io import BytesIO
from pathlib import Path
from unittest import mock
from urllib.error import URLError

import pytest

from scripts import monitoring_demo as demo


# ── helpers ─────────────────────────────────────────────────────────────────


def _write_env(tmp_path: Path, password: str = "s3cret") -> Path:
    env = tmp_path / ".env"
    env.write_text(
        f"MLFLOW_TRACKING_URI=https://example.com\n"
        f"GRAFANA_ADMIN_PASSWORD={password}\n",
        encoding="utf-8",
    )
    return env


def _fake_urlopen(data: dict, status: int = 200):
    """Return a context-manager that yields a file-like response with *data*."""
    body = json.dumps(data).encode()
    resp = BytesIO(body)
    resp.status = status
    return mock.MagicMock(__enter__=mock.MagicMock(return_value=resp),
                         __exit__=mock.MagicMock(return_value=False))


# ── Docker availability ────────────────────────────────────────────────────


class TestCheckDocker:
    def test_missing_docker_exits_2(self):
        with mock.patch.object(demo, "_run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=["docker", "info"], returncode=1, stdout="", stderr="err",
            )
            with pytest.raises(SystemExit) as exc_info:
                demo.check_docker()
            assert exc_info.value.code == 2

    def test_docker_available_succeeds(self):
        with mock.patch.object(demo, "_run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=["docker", "info"], returncode=0, stdout="ok", stderr="",
            )
            demo.check_docker()  # should not raise
            run.assert_called_once_with(["docker", "info"], check=False)


# ── .env password validation ───────────────────────────────────────────────


class TestCheckEnvPassword:
    def test_placeholder_password_exits_2(self, tmp_path):
        _write_env(tmp_path, password="CHANGE_ME_BEFORE_RUNNING")
        with mock.patch.object(demo, "ROOT", tmp_path):
            with pytest.raises(SystemExit) as exc_info:
                demo.check_env_password()
            assert exc_info.value.code == 2

    def test_empty_password_exits_2(self, tmp_path):
        _write_env(tmp_path, password="")
        with mock.patch.object(demo, "ROOT", tmp_path):
            with pytest.raises(SystemExit) as exc_info:
                demo.check_env_password()
            assert exc_info.value.code == 2

    def test_missing_env_file_exits_2(self, tmp_path):
        with mock.patch.object(demo, "ROOT", tmp_path):
            with pytest.raises(SystemExit) as exc_info:
                demo.check_env_password()
            assert exc_info.value.code == 2

    def test_valid_password_succeeds(self, tmp_path):
        _write_env(tmp_path, password="good_password_123")
        with mock.patch.object(demo, "ROOT", tmp_path):
            demo.check_env_password()  # should not raise


# ── API health polling with retries ────────────────────────────────────────


class TestWaitForApi:
    def test_retries_until_healthy(self):
        """Simulate two failures then a healthy response."""
        responses = [
            OSError("connection refused"),
            OSError("connection refused"),
            _fake_urlopen({"status": "healthy"}),
        ]
        call_count = [0]

        def fake_urlopen(url, timeout=5):
            idx = call_count[0]
            call_count[0] += 1
            resp = responses[idx]
            if isinstance(resp, Exception):
                raise resp
            return resp

        with mock.patch.object(demo, "time") as mock_time, \
             mock.patch("scripts.monitoring_demo.urlopen", side_effect=fake_urlopen):
            # monotonic returns increasing values, well within timeout
            mock_time.monotonic = mock.MagicMock(side_effect=[0, 0, 2, 2, 4, 4])
            mock_time.sleep = mock.MagicMock()
            demo.wait_for_api(timeout=180)

        assert call_count[0] == 3

    def test_timeout_exits_1(self):
        with mock.patch.object(demo, "time") as mock_time, \
             mock.patch("scripts.monitoring_demo.urlopen", side_effect=OSError("refused")):
            # first call: start, then immediately past deadline
            mock_time.monotonic = mock.MagicMock(side_effect=[0, 999])
            mock_time.sleep = mock.MagicMock()
            with pytest.raises(SystemExit) as exc_info:
                demo.wait_for_api(timeout=10)
            assert exc_info.value.code == 1


# ── stop behaviour ──────────────────────────────────────────────────────────


class TestStopStack:
    def test_stop_runs_docker_compose_down(self):
        with mock.patch.object(demo, "_run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=["docker", "compose", "down"], returncode=0, stdout="", stderr="",
            )
            demo.stop_stack()
            run.assert_called_once_with(["docker", "compose", "down"], check=False)

    def test_stop_flag_skips_start(self, tmp_path):
        """--stop should run stop_stack and return 0 without starting."""
        with mock.patch.object(demo, "stop_stack") as stop, \
             mock.patch.object(demo, "check_docker") as chk_d, \
             mock.patch.object(demo, "start_stack") as start:
            result = demo.main(["--stop"])
            stop.assert_called_once()
            chk_d.assert_not_called()
            start.assert_not_called()
            assert result == 0

    @pytest.mark.parametrize("returncode", [1, 2])
    def test_stop_failure_exits_nonzero(self, returncode):
        with mock.patch.object(demo, "_run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=["docker", "compose", "down"],
                returncode=returncode,
                stdout="",
                stderr="compose down error",
            )
            with pytest.raises(SystemExit) as exc_info:
                demo.stop_stack()
            assert exc_info.value.code == returncode

    @pytest.mark.parametrize("returncode", [1, 2])
    def test_stop_flag_propagates_failure(self, returncode):
        with mock.patch.object(demo, "_run") as run, \
             mock.patch.object(demo, "check_docker") as chk_d, \
             mock.patch.object(demo, "start_stack") as start:
            run.return_value = subprocess.CompletedProcess(
                args=["docker", "compose", "down"],
                returncode=returncode,
                stdout="",
                stderr="compose down error",
            )
            with pytest.raises(SystemExit) as exc_info:
                demo.main(["--stop"])
            assert exc_info.value.code == returncode
            run.assert_called_once_with(["docker", "compose", "down"], check=False)
            chk_d.assert_not_called()
            start.assert_not_called()


# ── drift command construction ──────────────────────────────────────────────


class TestDriftCommand:
    def test_drift_flag_runs_drift_demo(self):
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "verify_prometheus"), \
             mock.patch.object(demo, "verify_grafana"), \
             mock.patch.object(demo, "warm_up"), \
             mock.patch.object(demo, "open_browser"), \
             mock.patch.object(demo, "print_urls"), \
             mock.patch.object(demo, "run_drift") as drift:
            demo.main(["--drift"])
            drift.assert_called_once()

    def test_no_drift_flag_skips_drift(self):
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "verify_prometheus"), \
             mock.patch.object(demo, "verify_grafana"), \
             mock.patch.object(demo, "warm_up"), \
             mock.patch.object(demo, "open_browser"), \
             mock.patch.object(demo, "print_urls"), \
             mock.patch.object(demo, "run_drift") as drift:
            demo.main([])
            drift.assert_not_called()


# ── browser flag ────────────────────────────────────────────────────────────


class TestBrowserFlag:
    def test_no_browser_flag_skips_open(self):
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "verify_prometheus"), \
             mock.patch.object(demo, "verify_grafana"), \
             mock.patch.object(demo, "warm_up"), \
             mock.patch.object(demo, "open_browser") as browser, \
             mock.patch.object(demo, "print_urls"):
            demo.main(["--no-browser"])
            browser.assert_not_called()


# ── _read_env_password edge cases ───────────────────────────────────────────


class TestReadEnvPassword:
    def test_comment_lines_are_skipped(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("# GRAFANA_ADMIN_PASSWORD=skip\nGRAFANA_ADMIN_PASSWORD=real\n")
        assert demo._read_env_password(env) == "real"

    def test_missing_file_returns_none(self, tmp_path):
        assert demo._read_env_password(tmp_path / "nope") is None

    def test_missing_key_returns_none(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("OTHER_KEY=value\n")
        assert demo._read_env_password(env) is None


# ── Prometheus / Grafana verification ───────────────────────────────────────


class TestVerifyPrometheus:
    def test_prints_up_when_target_found(self, capsys):
        prom_data = {
            "data": {
                "activeTargets": [
                    {"labels": {"job": "health-wellness-api"}, "health": "up"},
                ]
            }
        }
        with mock.patch.object(demo, "_http_get_json", return_value=prom_data):
            demo.verify_prometheus()
        assert "UP" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "exc",
        [URLError("connection refused"), OSError("network unreachable"), ValueError("bad json")],
    )
    def test_unreachable_exits_1(self, exc):
        with mock.patch("scripts.monitoring_demo.urlopen", side_effect=exc):
            with pytest.raises(SystemExit) as exc_info:
                demo.verify_prometheus()
            assert exc_info.value.code == 1

    @pytest.mark.parametrize(
        "prom_data",
        [
            {"data": {"activeTargets": []}},
            {"data": {"activeTargets": [{"labels": {"job": "prometheus"}, "health": "up"}]}},
            {},
            {"data": None},
        ],
    )
    def test_missing_job_exits_1(self, prom_data):
        with mock.patch.object(demo, "_http_get_json", return_value=prom_data):
            with pytest.raises(SystemExit) as exc_info:
                demo.verify_prometheus()
            assert exc_info.value.code == 1

    @pytest.mark.parametrize("health", ["down", "unknown", None])
    def test_target_not_up_exits_1(self, health):
        target = {"labels": {"job": "health-wellness-api"}}
        if health is not None:
            target["health"] = health
        prom_data = {"data": {"activeTargets": [target]}}
        with mock.patch.object(demo, "_http_get_json", return_value=prom_data):
            with pytest.raises(SystemExit) as exc_info:
                demo.verify_prometheus()
            assert exc_info.value.code == 1


class TestVerifyGrafana:
    def test_prints_healthy_when_ok(self, capsys):
        with mock.patch.object(demo, "_http_get_json", return_value={"database": "ok"}):
            demo.verify_grafana()
        assert "healthy" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "exc",
        [URLError("connection refused"), OSError("network unreachable"), ValueError("bad json")],
    )
    def test_unreachable_exits_1(self, exc):
        with mock.patch("scripts.monitoring_demo.urlopen", side_effect=exc):
            with pytest.raises(SystemExit) as exc_info:
                demo.verify_grafana()
            assert exc_info.value.code == 1

    @pytest.mark.parametrize(
        "payload",
        [
            {"database": "error"},
            {"database": "failing"},
            {"database": None},
            {},
            {"status": "ok"},
            None,
        ],
    )
    def test_non_ok_database_exits_1(self, payload):
        with mock.patch.object(demo, "_http_get_json", return_value=payload):
            with pytest.raises(SystemExit) as exc_info:
                demo.verify_grafana()
            assert exc_info.value.code == 1


class TestMainVerificationFailures:
    def test_main_aborts_when_prometheus_fails(self):
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "_http_get_json", side_effect=URLError("refused")), \
             mock.patch.object(demo, "warm_up") as warm_up:
            with pytest.raises(SystemExit) as exc_info:
                demo.main(["--no-browser"])
            assert exc_info.value.code == 1
            warm_up.assert_not_called()

    def test_main_aborts_when_grafana_fails(self):
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "verify_prometheus"), \
             mock.patch.object(demo, "_http_get_json", return_value={"database": "error"}), \
             mock.patch.object(demo, "warm_up") as warm_up:
            with pytest.raises(SystemExit) as exc_info:
                demo.main(["--no-browser"])
            assert exc_info.value.code == 1
            warm_up.assert_not_called()


# ── run_drift subprocess construction ───────────────────────────────────────


class TestRunDrift:
    def test_runs_correct_command(self):
        with mock.patch("scripts.monitoring_demo.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
            demo.run_drift()
            args = run.call_args[0][0]
            assert args[1:] == ["-m", "scripts.drift_demo"]

    def test_returns_subprocess_exit_code(self):
        with mock.patch("scripts.monitoring_demo.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
            assert demo.run_drift() == 0

    @pytest.mark.parametrize("returncode", [1, 2, 42])
    def test_returns_nonzero_exit_code(self, returncode):
        with mock.patch("scripts.monitoring_demo.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(args=[], returncode=returncode)
            assert demo.run_drift() == returncode

    def test_main_propagates_drift_failure(self):
        """--drift should make main() return the drift subprocess exit code."""
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "verify_prometheus"), \
             mock.patch.object(demo, "verify_grafana"), \
             mock.patch.object(demo, "warm_up"), \
             mock.patch.object(demo, "open_browser"), \
             mock.patch.object(demo, "print_urls"), \
             mock.patch("scripts.monitoring_demo.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(args=[], returncode=1)
            result = demo.main(["--drift"])
            assert result == 1

    def test_main_returns_zero_on_drift_success(self):
        """--drift should return 0 when drift demo succeeds."""
        with mock.patch.object(demo, "check_docker"), \
             mock.patch.object(demo, "check_env_password"), \
             mock.patch.object(demo, "start_stack"), \
             mock.patch.object(demo, "wait_for_api"), \
             mock.patch.object(demo, "verify_prometheus"), \
             mock.patch.object(demo, "verify_grafana"), \
             mock.patch.object(demo, "warm_up"), \
             mock.patch.object(demo, "open_browser"), \
             mock.patch.object(demo, "print_urls"), \
             mock.patch("scripts.monitoring_demo.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
            result = demo.main(["--drift"])
            assert result == 0


# ── start_stack failure ─────────────────────────────────────────────────────


class TestStartStack:
    def test_compose_up_failure_exits_1(self):
        with mock.patch.object(demo, "_run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="build failed",
            )
            with pytest.raises(SystemExit) as exc_info:
                demo.start_stack()
            assert exc_info.value.code == 1
