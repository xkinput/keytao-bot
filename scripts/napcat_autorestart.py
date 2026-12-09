#!/usr/bin/env python3
"""Restart the napcat container once when the QQ account has been offline for 10 minutes.

Runs on the docker host from cron once a minute (see README). It never talks to
NapCat or reads its logs: keytao-bot's qq_watchdog writes data/qq_status.json,
this script only reads that file, keeps its restart budget under
/var/lib/napcat-autorestart (outside the bot's mount), and drops alert events
into data/napcat_autorestart/events/ for the watchdog to send to Telegram.
Standard library only, so the host's system python3 can run it.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

OFFLINE_AFTER = 600   # seconds the account must be confirmed offline before a restart
STALE_AFTER = 180     # watchdog heartbeat is every 60 s; older status means keytao-bot is down
COOLDOWN = 600        # seconds after a restart before the next decision
DAILY_LIMIT = 2       # restarts per Asia/Shanghai calendar day
FUTURE_TOLERANCE = 5  # seconds a timestamp may lead our clock; more means the clock stepped back
CONTAINER = "napcat"
DOCKER_TIMEOUT = 120
SHANGHAI = timezone(timedelta(hours=8))  # Asia/Shanghai has had no DST since 1991


class Config:
    def __init__(self, data_dir: Path, state_dir: Path, docker: str):
        self.status_file = data_dir / "qq_status.json"
        self.events_dir = data_dir / "napcat_autorestart" / "events"
        self.state_file = state_dir / "state.json"
        self.lock_file = state_dir / "lock"
        self.docker = docker

    @classmethod
    def from_env(cls) -> "Config":
        repo = Path(__file__).resolve().parents[1]
        return cls(
            Path(os.environ.get("NAPCAT_AUTORESTART_DATA_DIR", repo / "data")),
            Path(os.environ.get("NAPCAT_AUTORESTART_STATE_DIR", "/var/lib/napcat-autorestart")),
            os.environ.get("NAPCAT_AUTORESTART_DOCKER", "docker"),
        )


def _log(now: float, message: str) -> None:
    print(f"{datetime.fromtimestamp(now, SHANGHAI):%Y-%m-%d %H:%M:%S} {message}", flush=True)


def _number(value):
    """A finite timestamp, else None (json.loads accepts NaN and Infinity)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:  # an int too large for a float
        return None


def _day(timestamp: float):
    return datetime.fromtimestamp(timestamp, SHANGHAI).date()


def _read_json(path: Path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def _emit(cfg: Config, now: float, kind: str, **fields) -> None:
    _write_json(cfg.events_dir / f"{int(now * 1000)}-{kind}.json", {"kind": kind, "at": now, **fields})


def _docker_restart(cfg: Config) -> int:
    try:
        return subprocess.run([cfg.docker, "restart", CONTAINER], timeout=DOCKER_TIMEOUT).returncode
    except (OSError, subprocess.TimeoutExpired):
        return -1


def decide(cfg: Config, state: dict, now: float) -> str:
    """Apply one decision; may restart napcat and emit events. Mutates state, returns a log note."""
    status = _read_json(cfg.status_file)
    heartbeat = _number(status.get("heartbeat_at")) if status else None
    if heartbeat is None:
        return "no usable qq_status.json, not restarting"
    if now - heartbeat > STALE_AFTER:
        return "qq_status.json heartbeat is stale (keytao-bot down?), not restarting"
    if heartbeat > now + FUTURE_TOLERANCE:
        return "qq_status.json heartbeat is in the future (clock stepped back?), not restarting"
    online = status.get("online")
    since = _number(status.get("offline_since"))

    last = state.get("last_restart") if isinstance(state.get("last_restart"), dict) else None
    last_at = _number(last.get("at")) if last else None
    if last and last_at is not None and not last.get("verified") and now - last_at >= COOLDOWN:
        last["verified"] = True
        recovered = online is True or (online is False and since != last.get("offline_since"))
        if not recovered:
            _emit(cfg, now, "still_offline", offline_since=last.get("offline_since"))
            return "still offline 10 min after the restart, alerted"

    if online is not False:
        return "online" if online is True else "status unknown, not restarting"
    if since is None:
        return "offline without offline_since, not restarting"
    if now - since < OFFLINE_AFTER:
        return "offline for less than 10 min"
    if last_at is not None and now - last_at < COOLDOWN:
        return "cooling down after the last restart"
    if state.get("handled_offline_since") == since:
        return "this outage was already handled"

    restarts = [t for t in state.get("restarts", []) if now - t < 2 * 86400]  # validated in run_once
    today = sum(1 for t in restarts if _day(t) == _day(now))
    state["handled_offline_since"] = since
    if today >= DAILY_LIMIT:
        _emit(cfg, now, "budget_exhausted", offline_since=since, restarts_today=today, daily_limit=DAILY_LIMIT)
        return "daily restart budget used up, alerted"

    state["restarts"] = restarts + [now]
    state["last_restart"] = {"at": now, "offline_since": since, "verified": False}
    _write_json(cfg.state_file, state)  # record the attempt before acting so a crash cannot double-restart
    code = _docker_restart(cfg)
    if code != 0:
        state["last_restart"]["verified"] = True
        _emit(cfg, now, "restart_failed", offline_since=since, exit_code=code)
        return f"docker restart {CONTAINER} failed with exit code {code}, alerted"
    _emit(cfg, now, "restarted", offline_since=since, restarts_today=today + 1, daily_limit=DAILY_LIMIT)
    return f"restarted {CONTAINER}"


def _valid_restarts(restarts, now: float) -> bool:
    """A restart in the future would hide from today's count, so it makes the budget unreadable."""
    return isinstance(restarts, list) and all(
        _number(t) is not None and t <= now for t in restarts)  # we wrote them with this clock


def run_once(cfg: Config, now: float | None = None) -> str:
    now = time.time() if now is None else now
    cfg.lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.lock_file, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _log(now, "another run holds the lock, skipping")
            return "locked"
        state = _read_json(cfg.state_file) if cfg.state_file.exists() else {}
        if state is not None and not _valid_restarts(state.get("restarts", []), now):
            state = None
        if state is None:  # fail closed: without the budget we must not restart
            _log(now, f"{cfg.state_file} is unreadable, not restarting")
            return "state unreadable"
        note = decide(cfg, state, now)
        if note != state.get("last_note") or "alerted" in note or note.startswith("restarted"):
            _log(now, note)
        state["last_note"] = note
        _write_json(cfg.state_file, state)
        return note


if __name__ == "__main__":
    run_once(Config.from_env())
