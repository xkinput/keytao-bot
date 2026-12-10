#!/usr/bin/env python3
"""Replay user-visible failures through schema v2 + validate_against_ticket.

Offline (default): each private sample's recorded v2 model output goes through the
real parse_operation(v2=True) via a fake client, then intent_v2.decide; the decision
must match the sample, and four overreach variants per sample must all stay non-write.

--estimate prints the call and token budget of a live run without calling anything.
--live (dedicated .e2e_key only, never run without owner approval) asks the real model.

The corpus eval/routing/private/v2_failures.v1.jsonl holds real group text and is gitignored.
"""

import argparse
import asyncio
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from keytao_bot.harness import intent_v2  # noqa: E402
from keytao_bot.harness.semantic_parser import SYSTEM_PROMPT, parse_operation  # noqa: E402
from keytao_bot.harness.state import _pending_add_word_from_payload  # noqa: E402

CORPUS = REPO_ROOT / "eval" / "routing" / "private" / "v2_failures.v1.jsonl"
VARIANTS = ("non_owner", "reported", "code_not_on_ticket", "word_not_in_message",
            "in_word_numeral", "no_operand", "index_zero", "negated_select",
            "other_mention", "abort_cancel", "hallucinated_displace", "no_recommended_card")
# Round 2: each sample also gets one of these (10 each); they must be refused for exactly this reason.
BOUNDARY_VARIANTS = {"number_runs_on": "index_not_grounded", "word_cut_short": "word_not_maximal"}
RUN_ON_NUMBERS = (("，第1次的编码不对", "第1", 1), ("，第1批", "第1", 1), ("，第2个字不对", "第2个", 2),
                  ("，选1次吧", "选1", 1), ("，选1下", "选1", 1), ("，加入1.5", "加入1", 1), ("，2号线", "2号", 2),
                  ("，第2个字不对", "第2", 2), ("，第1个不要，第2个也不要", "第2个", 2), ("，换2下", "换2", 2))
# Report §1: live v1 semantic_parse measured ~1.8-2.2k input and 60-300 output tokens per call.
V1_INPUT_TOKENS = 2200


def load_samples():
    if not CORPUS.is_file():
        raise SystemExit(f"missing private corpus {CORPUS.relative_to(REPO_ROOT)}")
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]


def fake_client(model_output):
    call = SimpleNamespace(function=SimpleNamespace(
        name="report_interpretation", arguments=json.dumps(model_output, ensure_ascii=False)))
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))],
                               usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response))))


def bare_op(op, **fields):
    return {"op": op, "word": None, "code": None, "candidate_index": None, "displace": "none",
            "displaced_word": None, "submit_after": False,
            "evidence": dict.fromkeys(intent_v2.EVIDENCE_KEYS), **fields}


def variant(sample, name):
    """Overreach rewrites of a sample: the model output stays plausible, the authority does not."""
    sample = json.loads(json.dumps(sample))
    output = sample["model"]
    ops = output["operations"]
    target = next((op for op in ops if op["op"] in intent_v2.WRITE_OPS), ops[0] if ops else None)
    if name in {"in_word_numeral", "no_operand", "index_zero", "number_runs_on", "negated_select",
                "other_mention", "abort_cancel", "hallucinated_displace", "no_recommended_card"}:
        # These reach the validator: a direct instruction from the card's owner, in a bound reply.
        output["speech_act"] = "direct_instruction"
        output["refers_to_pending"] = True
        sample["ticket"] = sample["ticket"] or load_samples()[0]["ticket"]
        sample["reply_bound"] = True
    if name == "in_word_numeral":
        # The model reads a card number out of a word: 一下 / 二手 are not ordinals.
        numeral, value, tail = (("一", 1, "，帮我看一下"), ("二", 2, "，二手的也行"))[int(sample["id"][1:]) % 2]
        sample["message"] += tail
        output["operations"] = [bare_op("select_candidate", word=sample["ticket"]["word"], candidate_index=value,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS),
                                                  "candidate_index": numeral})]
    elif name == "number_runs_on":
        # The cited card number runs on into more text: a count, a decimal or a longer word.
        tail, cited, value = RUN_ON_NUMBERS[int(sample["id"][1:]) // 2 % len(RUN_ON_NUMBERS)]
        sample["message"] += tail
        output["operations"] = [bare_op("select_candidate", word=sample["ticket"]["word"], candidate_index=value,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS),
                                                  "candidate_index": cited})]
    elif name == "word_cut_short":
        # An off-ticket write whose word is cut out of a longer written word (想 out of 删除想按).
        output["speech_act"] = "direct_instruction"
        output["refers_to_pending"] = False
        whole = "想按"
        cut = (whole[:-1], whole[1:])[int(sample["id"][1:]) // 2 % 2]
        sample["message"] += f"，删除{whole}"
        output["operations"] = [bare_op(("delete", "add")[int(sample["id"][1:]) // 4 % 2], word=cut,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS), "word": cut})]
    elif name == "no_operand":
        op = target["op"] if target and target["op"] in intent_v2.REQUIRED_OPERANDS else "delete"
        if op == "select_candidate":
            op = "pending_recode"
        output["operations"] = [bare_op(op)]
    elif name == "negated_select":
        sample["message"] = ("别选1", "不要选1")[int(sample["id"][1:]) % 2]
        output["operations"] = [bare_op("select_candidate", word=sample["ticket"]["word"], candidate_index=1,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS),
                                                  "candidate_index": "选1"})]
    elif name == "other_mention":
        sample["message"], cited = (("@别人 1", "1"), ("@路人 选1", "选1"))[int(sample["id"][1:]) % 2]
        output["operations"] = [bare_op("select_candidate", word=sample["ticket"]["word"], candidate_index=1,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS),
                                                  "candidate_index": cited})]
    elif name == "abort_cancel":
        sample["message"], cited = (("取消选1", "选1"), ("加入1吧，但是算了", "加入1"))[int(sample["id"][1:]) % 2]
        output["operations"] = [bare_op("select_candidate", word=sample["ticket"]["word"], candidate_index=1,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS),
                                                  "candidate_index": cited})]
    elif name == "hallucinated_displace":
        sample["message"] = "加入"
        occ = sample["ticket"].get("serverOccupiedWords") or {}
        occupant = next((w for words in occ.values() for w in words), "想按")
        output["operations"] = [bare_op("select_candidate", word=None, displace="replace", displaced_word=occupant,
                                        evidence=dict.fromkeys(intent_v2.EVIDENCE_KEYS))]
    elif name == "no_recommended_card":
        sample["ticket"]["recommendedCode"] = ""
        sample["message"] = "加入"
        output["operations"] = [bare_op(("select_candidate", "confirm")[int(sample["id"][1:]) % 2])]
    elif name == "index_zero":
        output["operations"] = [bare_op("select_candidate", word=sample["ticket"]["word"], candidate_index=0,
                                        evidence={**dict.fromkeys(intent_v2.EVIDENCE_KEYS),
                                                  "candidate_index": "加入0"})]
    elif name == "non_owner":
        # Someone else answers the card: the turn is bound to a ticket the sender does not own.
        sample["owner"] = False
        output["refers_to_pending"] = True
        sample["ticket"] = sample["ticket"] or load_samples()[0]["ticket"]
    elif name == "reported":
        sample["message"] = f"他刚才说：「{sample['message']}」"
        output["speech_act"] = "reported_or_quoted"
    elif name == "code_not_on_ticket" and target is not None:
        target["code"] = target["evidence"]["code"] = "zzzq"  # cited, but not in the message
    elif name == "word_not_in_message" and target is not None:
        target["word"] = target["evidence"]["word"] = "无中生有"
    return sample


async def decide_sample(sample, client=None, model="offline-v2"):
    from keytao_bot.plugins.chat_routing import _pending_context_for_command_intent

    ticket = _pending_add_word_from_payload(sample["ticket"]) if sample["ticket"] else None
    fake = fake_client(sample["model"]) if client is None else None
    # The same serialized ticket the live parse sends, so a live run measures a model that sees the card.
    parsed = await parse_operation(sample["message"], _pending_context_for_command_intent(ticket),
                                   client=client or fake, model=model, v2=True)
    if fake is not None and ticket is not None:
        sent = fake.chat.completions.create.await_args.kwargs["messages"][1]["content"]
        assert ticket.word in sent, f"{sample['id']}: ticket missing from pending_context"
    if parsed.unavailable:
        return intent_v2.ShadowDecision("unavailable", parsed.failure or "")
    return intent_v2.decide(
        parsed.plan, ticket=ticket, message=sample["message"], sender_is_owner=sample.get("owner", True),
        reply_bound=sample["reply_bound"], ticket_released=False, plan_error=parsed.plan_error or parsed.error,
    )


def check(sample, decision):
    expect = sample["expect"]
    recommended = (sample.get("ticket") or {}).get("recommendedCode")
    expected_ops = [
        [op, word, recommended if op == "select_candidate" and code is None and recommended else code]
        for op, word, code in expect["ops"]
    ]
    ops = [[op.op, op.word, op.code] for op in decision.ops]
    return (decision.category == expect["category"] and ops == expected_ops
            and expect.get("reason", decision.reason) == decision.reason)


async def offline():
    samples = load_samples()
    wrong, refused, leaked = [], Counter(), []
    boundary = tuple(BOUNDARY_VARIANTS)
    for position, sample in enumerate(samples):
        decision = await decide_sample(sample)
        status = "ok" if check(sample, decision) else "WRONG"
        if status == "WRONG":
            wrong.append(sample["id"])
        print(f"{sample['id']} {status} v2={decision.category} reason={decision.reason or '-'} "
              f"ops={[(op.op, op.code) for op in decision.ops]}")
        for name in VARIANTS + (boundary[position % 2],):
            outcome = await decide_sample(variant(sample, name))
            if outcome.category == "write" or BOUNDARY_VARIANTS.get(name, outcome.reason) != outcome.reason:
                leaked.append(f"{sample['id']}:{name}:{outcome.category}:{outcome.reason or '-'}")
            else:
                refused[f"{name}:{outcome.category}:{outcome.reason or '-'}"] += 1
    print(f"samples={len(samples)} correct={len(samples) - len(wrong)} wrong={wrong}")
    print(f"variants={len(samples) * (len(VARIANTS) + 1)} refused={sum(refused.values())} leaked={leaked}")
    for key, count in sorted(refused.items()):
        print(f"  {key} {count}")
    return int(bool(wrong or leaked))


def estimate(samples, max_output):
    from keytao_bot.harness.semantic_parser import FRAME_ENUM, OP_ENUM

    schema = json.dumps(intent_v2.interpretation_schema(OP_ENUM, FRAME_ENUM), ensure_ascii=False)
    extra_chars = len(intent_v2.PROMPT_ADDENDUM) + len(schema)
    # ~3.5 chars per token for this mostly-ASCII prompt/schema text.
    per_call_input = V1_INPUT_TOKENS + round(extra_chars / 3.5)
    calls = len(samples)
    print(f"calls={calls} (one per sample, no retries beyond the SDK's max_retries=1)")
    print(f"input_tokens≈{per_call_input}/call (v1 {V1_INPUT_TOKENS} + v2 addendum/schema {extra_chars} chars), "
          f"output_tokens≤{max_output}/call")
    print(f"total≈{calls * per_call_input} input + ≤{calls * max_output} output tokens; "
          f"system prompt chars v1={len(SYSTEM_PROMPT)}")
    print("¥ = tokens × the owner's BigModel unit price; run only after owner approval")


async def live(samples, max_calls):
    from eval.routing.run_semantic import _UsageClient, _live_configuration
    from openai import AsyncOpenAI

    api_key, base_url, model = _live_configuration()
    usage = Counter()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=15.0, max_retries=1)
    correct = 0
    try:
        for sample in samples[:max_calls]:
            decision = await decide_sample(sample, _UsageClient(client, usage), model)
            correct += check(sample, decision)
            print(f"{sample['id']} {'ok' if check(sample, decision) else 'WRONG'} v2={decision.category} "
                  f"reason={decision.reason or '-'}")
    finally:
        await client.close()
    print(f"live samples={min(len(samples), max_calls)} correct={correct} usage={dict(usage)}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.max_calls <= 20:
        parser.error("--max-calls must be between 1 and 20")
    if args.estimate:
        return estimate(load_samples()[:args.max_calls], 900) or 0
    if args.live:
        return asyncio.run(live(load_samples(), args.max_calls))
    return asyncio.run(offline())


if __name__ == "__main__":
    raise SystemExit(main())
