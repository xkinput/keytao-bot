"""Decision rules of the host cron that restarts napcat after a confirmed QQ outage."""
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "napcat_autorestart.py"
_spec = importlib.util.spec_from_file_location("napcat_autorestart", SCRIPT)
autorestart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(autorestart)


def _shanghai(*args) -> float:
    return datetime(*args, tzinfo=autorestart.SHANGHAI).timestamp()


class NapcatAutorestartTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.calls = root / "docker-calls"
        fake_docker = root / "docker"
        # Slow enough that two concurrent cron runs overlap.
        fake_docker.write_text(f'#!/bin/sh\necho "$@" >> "{self.calls}"\nsleep 0.3\n')
        fake_docker.chmod(0o755)
        self.cfg = autorestart.Config(root / "data", root / "host-state", str(fake_docker))

    def status(self, online, offline_since, heartbeat_at):
        self.cfg.status_file.parent.mkdir(parents=True, exist_ok=True)
        self.cfg.status_file.write_text(json.dumps(
            {"online": online, "offline_since": offline_since, "heartbeat_at": heartbeat_at}))

    def run_at(self, now, online=False, offline_since=None, heartbeat_at=None):
        self.status(online, offline_since, now if heartbeat_at is None else heartbeat_at)
        return autorestart.run_once(self.cfg, now=now)

    def restarts(self) -> int:
        return len(self.calls.read_text().splitlines()) if self.calls.exists() else 0

    def events(self) -> list:
        return [json.loads(p.read_text())["kind"] for p in sorted(self.cfg.events_dir.glob("*.json"))]

    def test_offline_under_ten_minutes_does_not_restart(self):
        since = _shanghai(2026, 12, 10, 3, 0)
        self.run_at(since + 599, offline_since=since)
        self.assertEqual(self.restarts(), 0)
        self.assertEqual(self.events(), [])

    def test_ten_minutes_offline_restarts_once_and_alerts(self):
        since = _shanghai(2026, 12, 10, 3, 0)
        self.run_at(since + 600, offline_since=since)
        self.assertEqual(self.calls.read_text(), "restart napcat\n")
        self.assertEqual(self.events(), ["restarted"])

    def test_same_outage_is_never_restarted_twice(self):
        since = _shanghai(2026, 12, 10, 3, 0)
        for minute in range(10, 40):  # still offline for half an hour after the restart
            self.run_at(since + minute * 60, offline_since=since)
        self.assertEqual(self.restarts(), 1)
        self.assertEqual(self.events(), ["restarted", "still_offline"])

    def outage(self, start, recover_after=20):
        self.run_at(start + 600, offline_since=start)
        self.run_at(start + recover_after * 60, online=True)

    def test_third_outage_of_the_day_is_not_restarted_and_alerts(self):
        self.outage(_shanghai(2026, 12, 10, 1, 0))
        self.outage(_shanghai(2026, 12, 10, 3, 0))
        third = _shanghai(2026, 12, 10, 23, 0)
        for minute in range(10, 15):
            self.run_at(third + minute * 60, offline_since=third)
        self.assertEqual(self.restarts(), 2)
        self.assertEqual(self.events(), ["restarted", "restarted", "budget_exhausted"])

    def test_stale_heartbeat_does_not_restart(self):
        since = _shanghai(2026, 12, 10, 3, 0)
        now = since + 30 * 60
        self.run_at(now, offline_since=since, heartbeat_at=now - autorestart.STALE_AFTER - 1)
        self.assertEqual(self.restarts(), 0)
        self.assertEqual(self.events(), [])

    def test_concurrent_runs_restart_only_once(self):
        now = time.time()
        self.status(False, now - 700, now)
        env = dict(os.environ, NAPCAT_AUTORESTART_DATA_DIR=str(self.cfg.status_file.parent),
                   NAPCAT_AUTORESTART_STATE_DIR=str(self.cfg.state_file.parent),
                   NAPCAT_AUTORESTART_DOCKER=self.cfg.docker)

        def start():
            return subprocess.Popen([sys.executable, str(SCRIPT)], env=env, stdout=subprocess.PIPE, text=True)

        self.cfg.lock_file.parent.mkdir(parents=True)
        with open(self.cfg.lock_file, "a") as held:  # another run is mid-restart
            fcntl.flock(held, fcntl.LOCK_EX)
            blocked = start()
            self.assertIn("lock", blocked.communicate(timeout=30)[0])
        self.assertEqual(self.restarts(), 0)

        runs = [start() for _ in range(3)]
        outputs = [run.communicate(timeout=30)[0] for run in runs]
        self.assertEqual([run.returncode for run in runs], [0, 0, 0])
        self.assertEqual(self.restarts(), 1, outputs)
        self.assertEqual(self.events(), ["restarted"])

    def test_budget_resets_on_the_next_shanghai_day(self):
        # All three restarts fall on Dec 10 in UTC; only the Shanghai calendar resets the budget.
        self.outage(_shanghai(2026, 12, 10, 20, 0))
        self.outage(_shanghai(2026, 12, 10, 22, 0))
        next_day = _shanghai(2026, 12, 11, 0, 5)
        self.run_at(next_day + 600, offline_since=next_day)
        self.assertEqual(self.restarts(), 3)
        self.assertEqual(self.events(), ["restarted", "restarted", "restarted"])


if __name__ == "__main__":
    unittest.main()
