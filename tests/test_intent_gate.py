"""Intent-rule gate: golden routing lock (private data) and gate contract."""

import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from keytao_bot.utils import intent_gate as gate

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


def _source_rule_literals():
    found = {}
    for path in (ROOT / "keytao_bot").rglob("*.py"):
        if path.name == "intent_gate.py":
            continue
        for rule in re.findall(r'"((?:G|W)\d+\.[a-z_]+)"', path.read_text(encoding="utf-8")):
            found.setdefault(rule, set()).add(path.relative_to(ROOT).as_posix())
    return found


class GateContractTests(unittest.TestCase):
    def test_every_registered_rule_is_routed_and_every_routed_rule_is_registered(self):
        found = _source_rule_literals()
        self.assertEqual(set(found), set(gate.RULE_IDS))
        self.assertEqual({rule.split(".")[0] for rule in gate.RULE_IDS}, set(gate.INTENT_RULES))

    def test_write_safety_guards_never_pass_through_the_intent_gate(self):
        self.assertFalse(set(gate.WRITE_SAFETY_GUARDS) & set(gate.INTENT_RULES))
        self.assertFalse([rule for rule in _source_rule_literals() if rule.startswith("W")])
        with self.assertRaises(ValueError):
            gate.intent_gate("x", None, None, rule="W1.owner", outcome="veto")

    def test_decision_keeps_the_rule_outcome_and_logs_no_message_text(self):
        with patch.object(gate, "_logger") as logger:
            for outcome in ("veto", "rewrite", "pass"):
                decision = gate.intent_gate("SECRET-MESSAGE uid-123", object(), None,
                                            rule="G1.question", outcome=outcome)
                self.assertEqual(decision, gate.Decision("G1.question", outcome))
        lines = [call.args[0] for call in logger.info.call_args_list]
        self.assertEqual(lines, [f"[rule_usage] rule=G1.question outcome={o}" for o in ("veto", "rewrite", "pass")])
        self.assertFalse(any("SECRET" in line or "uid-123" in line for line in lines))
        with self.assertRaises(ValueError):
            gate.intent_gate("x", None, None, rule="G1.question", outcome="maybe")

    def test_gated_helpers_return_exactly_what_the_bare_regex_returns(self):
        compiled = re.compile(r"(?:不要|别)")
        pattern = gate.GatedPattern("G5.negative_modal", compiled)
        def shape(match):
            return (match.span(), match.group(0)) if match else None

        for text in ("不要加", "加吧", "别删了"):
            self.assertEqual(shape(pattern.search(text)), shape(compiled.search(text)))
            self.assertEqual(shape(pattern.match(text)), shape(compiled.match(text)))
            self.assertEqual(gate.veto_on_match("G3.assent_quote", r"[“”]", text), bool(re.search(r"[“”]", text)))
        self.assertEqual(pattern.pattern, compiled.pattern)


if __name__ == "__main__":
    unittest.main()
