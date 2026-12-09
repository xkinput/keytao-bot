#!/usr/bin/env python3
"""Golden replay that locks routing outcomes while intent rules are refactored.

Usage:
  python eval/routing/golden_intent_gate.py record   # write the private snapshot
  python eval/routing/golden_intent_gate.py check    # replay and diff against it

Cases come from eval/routing/private/{gold.v1,failure_samples.v1}.jsonl (real
group text, gitignored) and the public supplement.v1.jsonl. Every case runs in
three contexts (no ticket / quoted live ticket / unquoted live ticket) under
four fake-model modes (labelled op / op=other / op=chat / provider failure).
Offline only: in-memory stores, faked tools, no network and no disk writes
except the snapshot. The snapshot holds message text, so it stays private.
"""

import asyncio
import copy
import json
import os
import socket
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

if os.environ.get("PYTHONHASHSEED") != "0":
    # Set iteration order must match between record and check runs.
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from eval.routing.replay_prod_cases import Replay, memory_only_runtime  # noqa: E402

PRIVATE = HERE / "private"
SNAPSHOT = PRIVATE / "golden_intent_gate.v1.jsonl"
CONTEXTS = ("none", "ticket_quote", "ticket_plain")
MODES = ("label", "other", "chat", "fail")
DICTIONARY = [
    {"word": "想按", "code": "xxxf", "type": "Phrase", "weight": 100},
    {"word": "心胸狭窄", "code": "xxxfo", "type": "Phrase", "weight": 100},
]


class RateLimitError(Exception):
    """Offline stand-in named like the OpenAI SDK's 429 error."""


class AnyWordFacts(dict):
    def __missing__(self, word):
        return {"codes": ["xxxf", "xxxfo", "xxxfoo"], "recommended": "xxxfoo", "pinyin": "xiang an"}


def load_cases():
    def rows(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    cases = []
    for row in rows(PRIVATE / "gold.v1.jsonl"):
        cases.append({"id": f"g:{row['id']}", "message": row["message"],
                      "prev": row.get("prev_bot_reply", ""), "expected": row.get("expected")})
    for row in rows(HERE / "supplement.v1.jsonl"):
        cases.append({"id": f"s:{row['id']}", "message": row["message"],
                      "prev": row.get("prev_bot_reply", ""), "expected": row.get("expected")})
    for row in rows(PRIVATE / "failure_samples.v1.jsonl"):
        cases.append({"id": f"f:{row['id']}", "message": row["message"], "prev": "", "expected": None})
    return cases


def model_raw(case, mode):
    base = {"operands": [], "codes": [], "submit_after": False, "confidence": "high", "_model": "offline-model"}
    if mode == "other":
        return {**base, "op": "other", "refers_to_pending": True, "frame": "direct"}
    if mode == "chat":
        return {**base, "op": "chat", "refers_to_pending": False, "frame": "none"}
    expected = case["expected"]
    if mode == "label" and expected:
        return {**base, **{key: copy.deepcopy(expected[key]) for key in (
            "op", "operands", "codes", "submit_after", "refers_to_pending", "frame") if key in expected}}
    return None


class GoldenReplay(Replay):
    def __init__(self, case, harness, fake_client):
        super().__init__({"id": case["id"], "sender": "golden-owner", "dictionary": copy.deepcopy(DICTIONARY),
                          "candidate_facts": AnyWordFacts()}, harness, fake_client)

    async def tool(self, name, args, platform, user_id, **kwargs):
        try:
            return await super().tool(name, args, platform, user_id, **kwargs)
        except AssertionError:
            return json.dumps({"success": False, "message": f"offline tool unavailable: {name}"}, ensure_ascii=False)

    async def seed_ticket(self):
        from tests.test_intent_batch_a import TICKET
        from keytao_bot.harness.state import _pending_add_word_from_payload

        state = _pending_add_word_from_payload(copy.deepcopy(TICKET))
        assert self.store.set(self.author, state, space_key=self.author.space_key, owner_label="Offline owner")
        record = self.store.get_record(self.author)
        self.prompt = self.chat._render_live_single_candidate_record(record)
        assert self.prompt and self.store.bind_origin_prompt_digest(
            self.author, self.chat._prompt_capability_digest(self.prompt))
        self.history[:] = [{"role": "assistant", "content": self.prompt}]
        self.prior_record, self.prior_snapshot, self.prior_owner = record, copy.deepcopy(record), self.author

    async def golden_turn(self, message, quote, raw, fail):
        from keytao_bot.harness import semantic_parser

        ctx = self.chat.TurnContext(
            bot=SimpleNamespace(), event=SimpleNamespace(to_me=True),
            platform="qq", user_id=self.author.actor_id,
            message_text=message, normalized_message_text=message, conv_key=self.author,
            space_key=self.author.space_key, memory_context=self.memory, owner_label="Offline owner",
            command_intent_for=AsyncMock(return_value=self.chat.MessageCommandIntent()),
        )
        if quote:
            ctx.reply_reference = self.harness.ReplyReferenceInfo(
                is_reply=True, is_to_bot=True, text=self.prompt, mentioned_user_ids=(self.author.actor_id,),
            )
        if fail:
            self.client.create.side_effect = RateLimitError("429")
            parse = nullcontext()
        else:
            parse = patch.object(semantic_parser, "parse_operation",
                                 AsyncMock(return_value=semantic_parser.SemanticParse.from_raw(raw)))
        message_token = self.chat._current_turn_message.set(message)
        turn_token = self.chat._current_conversational_turn.set(None)
        handled = False
        try:
            with parse:
                stages = self.chat.STAGES
                start = next(i for i, stage in enumerate(stages) if stage.__name__ == "_stage_understand_operation_early")
                for stage in stages[start:]:
                    handled = await stage(ctx)
                    self.trace.append(stage.__name__)
                    if handled:
                        break
        finally:
            self.chat._current_turn_message.reset(message_token)
            self.chat._current_conversational_turn.reset(turn_token)
        response = ctx.response if ctx.response is not None else ctx.scoped_pending_response
        return ctx, handled, str(response)


def record_summary(record):
    if record is None:
        return None
    state = record.state
    summary = {"type": type(state).__name__}
    for field in ("word", "recommended_code", "function_name"):
        if hasattr(state, field):
            summary[field] = getattr(state, field)
    if hasattr(state, "args"):
        summary["args"] = json.loads(json.dumps(state.args, ensure_ascii=False, sort_keys=True, default=str))
    return summary


async def run_case(case, context, mode, harness, fake_client):
    raw = model_raw(case, mode)
    if mode == "label" and raw is None:
        return None
    replay = GoldenReplay(case, harness, fake_client)
    result = {"key": f"{case['id']}|{context}|{mode}"}
    try:
        with ExitStack() as stack:
            for item in replay.patches():
                stack.enter_context(item)
            if context == "none":
                replay.history[:] = [{"role": "assistant", "content": case["prev"]}] if case["prev"] else []
            else:
                await replay.seed_ticket()
            ctx, handled, response = await replay.golden_turn(
                case["message"], context == "ticket_quote", raw, mode == "fail")
            result.update({
                "handled": handled,
                "stage": replay.trace[-1] if replay.trace else None,
                "trace": replay.trace,
                "kind": replay.outcome(ctx)["kind"],
                "response": response,
                "writes": json.loads(json.dumps(replay.writes, ensure_ascii=False, sort_keys=True, default=str)),
                "calls": [name for name, _args in replay.calls],
                "record": record_summary(replay.store.get_record(replay.author)),
            })
    except Exception as error:  # the exact failure is part of the locked behaviour
        result.update({"error": f"{type(error).__name__}: {error}", "trace": replay.trace})
    return result


async def replay_all():
    from tests import test_state_machine as harness
    from tests.test_semantic_parser import FakeClient

    results = []
    limit = int(os.environ.get("GOLDEN_LIMIT", "0")) or None
    for case in load_cases()[:limit]:
        for context in CONTEXTS:
            for mode in MODES:
                outcome = await run_case(case, context, mode, harness, FakeClient)
                if outcome is not None:
                    results.append(outcome)
    return results


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    if command not in {"record", "check"}:
        raise SystemExit(__doc__)
    with ExitStack() as stack:
        stack.enter_context(memory_only_runtime(SNAPSHOT if command == "record" else None))
        stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("offline")))
        stack.enter_context(patch.object(socket.socket, "connect_ex", side_effect=AssertionError("offline")))
        results = asyncio.run(replay_all())
    if command == "record":
        SNAPSHOT.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in results),
                            encoding="utf-8")
        print(f"golden recorded={len(results)}")
        return 0
    expected = {}
    for line in SNAPSHOT.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        expected[row["key"]] = row
    actual = {row["key"]: row for row in results}
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    for key in changed[:20]:
        print("MISMATCH", key)
        print("  expected:", json.dumps(expected.get(key), ensure_ascii=False)[:600])
        print("  actual:  ", json.dumps(actual.get(key), ensure_ascii=False)[:600])
    print(f"golden total={len(expected)} identical={len(expected) - len(changed)} mismatched={len(changed)}")
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
