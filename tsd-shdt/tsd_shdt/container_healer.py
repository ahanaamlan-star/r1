"""Container micro-healing and health monitoring for TSD-SHDT.

SECURITY NOTE:
When Docker socket healing is enabled in Docker Compose, mounting `/var/run/docker.sock`
grants powerful host control. To minimize risk in this demonstrator:
1. Actions are strictly restricted to `ALLOWED_CONTAINERS = frozenset({"tsd-dt-worker"})`.
2. Arbitrary container selection or arbitrary command execution (`exec`) is NOT exposed.
3. Only `inspect`, `stop`, `start`, and `restart` on the allowlisted DT worker container
   are permitted via raw HTTP-over-Unix-socket calls.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple

from tsd_shdt.dt_worker_core import DTWorkerCore

ALLOWED_CONTAINERS = frozenset({"tsd-dt-worker"})


class WorkerControlDriver(Protocol):
    def is_healthy(self) -> Tuple[bool, Dict[str, Any]]: ...
    def is_ready(self) -> Tuple[bool, Dict[str, Any]]: ...
    def stop_worker(self) -> Tuple[bool, str]: ...
    def restart_worker(self) -> Tuple[bool, str]: ...
    def get_worker_state(self) -> Dict[str, Any]: ...


class UnixSocketHTTPConnection(http.client.HTTPConnection):
    """Minimal HTTP/1.1 client over a Unix domain socket (for /var/run/docker.sock)."""

    def __init__(self, socket_path: str, timeout: float = 10.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


class DockerSocketWorkerDriver:
    """Controls ONLY the allowlisted `tsd-dt-worker` container via Docker Engine API."""

    def __init__(
        self,
        container_name: str = "tsd-dt-worker",
        worker_url: str = "http://dt-worker:8001",
        docker_sock: str = "/var/run/docker.sock",
    ) -> None:
        if container_name not in ALLOWED_CONTAINERS:
            raise ValueError(
                f"Container '{container_name}' is not in ALLOWED_CONTAINERS={sorted(ALLOWED_CONTAINERS)}"
            )
        self.container_name = container_name
        self.worker_url = worker_url.rstrip("/")
        self.docker_sock = docker_sock

    def _docker_api(self, method: str, path: str) -> Tuple[int, str]:
        if not os.path.exists(self.docker_sock):
            return 503, "DOCKER_SOCK_UNAVAILABLE"
        conn = UnixSocketHTTPConnection(self.docker_sock, timeout=15.0)
        try:
            conn.request(method, path, headers={"Host": "docker"})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
        finally:
            conn.close()

    def _http_worker(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        import urllib.error
        import urllib.request

        url = f"{self.worker_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            return e.code, {"error": str(e)}
        except Exception as exc:
            return 503, {"error": str(exc)}

    def is_healthy(self) -> Tuple[bool, Dict[str, Any]]:
        code, body = self._http_worker("GET", "/health")
        return code == 200 and bool(body.get("alive", False)), body

    def is_ready(self) -> Tuple[bool, Dict[str, Any]]:
        code, body = self._http_worker("GET", "/ready")
        return code == 200 and bool(body.get("ready", False)), body

    def stop_worker(self) -> Tuple[bool, str]:
        if self.container_name not in ALLOWED_CONTAINERS:
            return False, "FORBIDDEN_CONTAINER"
        status, body = self._docker_api("POST", f"/containers/{self.container_name}/stop?t=2")
        if status in (204, 304):
            return True, "CONTAINER_STOPPED"
        return False, f"DOCKER_STOP_HTTP_{status}:{body[:120]}"

    def restart_worker(self) -> Tuple[bool, str]:
        if self.container_name not in ALLOWED_CONTAINERS:
            return False, "FORBIDDEN_CONTAINER"
        status, body = self._docker_api("POST", f"/containers/{self.container_name}/restart?t=2")
        if status in (204,):
            return True, "CONTAINER_RESTARTED"
        return False, f"DOCKER_RESTART_HTTP_{status}:{body[:120]}"

    def get_worker_state(self) -> Dict[str, Any]:
        code, body = self._http_worker("GET", "/state")
        if code == 200:
            return body
        return {"alive": False, "ready": False, "error": body.get("error", "UNREACHABLE")}


class InProcessWorkerDriver:
    """Fallback driver controlling an in-process DTWorkerCore when Docker is unavailable."""

    def __init__(self, core: DTWorkerCore) -> None:
        self.core = core

    def is_healthy(self) -> Tuple[bool, Dict[str, Any]]:
        return self.core.alive, {
            "alive": self.core.alive,
            "health_score": self.core.container_health_score(),
            "cpu_util": self.core.cpu_util,
            "mem_util": self.core.mem_util,
        }

    def is_ready(self) -> Tuple[bool, Dict[str, Any]]:
        return self.core.alive and self.core.ready, {"ready": self.core.alive and self.core.ready}

    def stop_worker(self) -> Tuple[bool, str]:
        self.core.simulate_crash()
        return True, "INPROCESS_WORKER_STOPPED"

    def restart_worker(self) -> Tuple[bool, str]:
        self.core.restart(preserve_memory=False)
        return True, "INPROCESS_WORKER_RESTARTED"

    def get_worker_state(self) -> Dict[str, Any]:
        return {
            "alive": self.core.alive,
            "ready": self.core.ready,
            "health_score": self.core.container_health_score(),
            "restart_count": self.core.restart_count,
            "degradation_level": int(self.core.degradation_level.value),
            "analytics_mode": self.core.analytics_mode,
            **self.core.export_state(),
        }


@dataclass
class HealerConfig:
    health_threshold: float = 0.45
    max_restarts: int = 2
    readiness_timeout_s: float = 15.0
    readiness_poll_s: float = 0.25


class ContainerHealer:
    """Monitors DT worker health, restarts allowlisted container, checks readiness, and escalates."""

    def __init__(
        self,
        driver: WorkerControlDriver,
        config: Optional[HealerConfig] = None,
    ) -> None:
        self.driver = driver
        self.config = config or HealerConfig()
        self.consecutive_restarts: int = 0
        self.escalated: bool = False
        self.traffic_isolated: bool = False

    def isolate_traffic(self) -> None:
        self.traffic_isolated = True

    def resume_traffic(self) -> None:
        self.traffic_isolated = False

    def heal_worker(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Execute bounded micro-healing restart and readiness verification."""
        if self.consecutive_restarts >= self.config.max_restarts:
            self.escalated = True
            return (
                False,
                "HEALER_ESCALATED_MAX_RETRIES",
                {"consecutive_restarts": self.consecutive_restarts, "escalated": True},
            )

        t0 = time.perf_counter()
        ok, msg = self.driver.restart_worker()
        self.consecutive_restarts += 1
        if not ok:
            if self.consecutive_restarts >= self.config.max_restarts:
                self.escalated = True
            return False, f"RESTART_FAILED:{msg}", {"consecutive_restarts": self.consecutive_restarts}

        # Wait for readiness probe
        deadline = time.time() + self.config.readiness_timeout_s
        ready = False
        last_probe: Dict[str, Any] = {}
        while time.time() <= deadline:
            ready, last_probe = self.driver.is_ready()
            if ready:
                break
            time.sleep(self.config.readiness_poll_s)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not ready:
            return (
                False,
                "READINESS_TIMEOUT",
                {"elapsed_ms": round(elapsed_ms, 2), "last_probe": last_probe},
            )

        return (
            True,
            "HEALED_AND_READY",
            {
                "elapsed_ms": round(elapsed_ms, 2),
                "restart_attempt": self.consecutive_restarts,
                "probe": last_probe,
            },
        )

    def reset_counters(self) -> None:
        self.consecutive_restarts = 0
        self.escalated = False


def detect_criu_support() -> Dict[str, Any]:
    """Detect whether CRIU checkpoint/restore is genuinely supported on this host."""
    criu_bin = shutil.which("criu")
    if not criu_bin:
        return {
            "supported": False,
            "reason": "CRIU_UNSUPPORTED: 'criu' binary not found on host; skipping CRIU baseline.",
        }
    try:
        proc = subprocess.run(
            [criu_bin, "check"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0:
            return {"supported": True, "reason": "CRIU check passed."}
        return {
            "supported": False,
            "reason": f"CRIU_UNSUPPORTED: 'criu check' exited with {proc.returncode}: {proc.stderr.strip()[:200]}",
        }
    except Exception as exc:
        return {
            "supported": False,
            "reason": f"CRIU_UNSUPPORTED: failed to run 'criu check': {exc}",
        }
