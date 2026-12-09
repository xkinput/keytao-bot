"""Intent-rule gate: golden routing lock (private data) and gate contract."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "routing" / "golden_intent_gate.py"
SNAPSHOT = ROOT / "eval" / "routing" / "private" / "golden_intent_gate.v1.jsonl"


class GoldenRoutingTests(unittest.TestCase):
    @unittest.skipUnless(SNAPSHOT.exists(), "private golden snapshot not present")
    def test_every_golden_turn_routes_exactly_as_recorded(self):
        # Own process: the replay installs a permanent no-disk-write audit hook.
        run = subprocess.run([sys.executable, str(GOLDEN), "check"], cwd=ROOT,
                             capture_output=True, text=True, timeout=900)
        self.assertEqual(run.returncode, 0, run.stdout[-4000:] + run.stderr[-2000:])
        self.assertIn("mismatched=0", run.stdout)


if __name__ == "__main__":
    unittest.main()
