"""Offline regressions for production baseline 7f59306 recent-chat-grounding release."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from eval.routing.replay_prod_cases import Replay
from tests import test_state_machine as harness
from tests.test_semantic_parser import FakeClient, raw_operation


class _AnyWordFacts(dict):
    def __missing__(self, word):
        return {"codes": ["xxxf", "xxxfo", "xxxfoo"], "recommended": "xxxfoo", "pinyin": "er e ying"}


class RecentChatGroundingTests(unittest.IsolatedAsyncioTestCase):
    async def _run_turn(
        self,
        message,
        *,
        raw=None,
        to_me=True,
        platform="qq",
        dictionary=None,
        live_ticket=None,
        execution_in_flight=False,
        model_error=None,
        env=None,
        tool_override=None,
    ):
        row = {
            "id": "recent-grounding-release",
            "sender": "grounding-owner",
            "dictionary": dictionary or [],
            "candidate_facts": _AnyWordFacts(),
        }
        if live_ticket:
            row["live_ticket"] = live_ticket
        replay = Replay(row, harness, FakeClient)
        turn_raw = raw if raw is not None else raw_operation(op="chat", operands=[], codes=[], frame="none")
        with ExitStack() as stack:
            for context in replay.patches():
                stack.enter_context(context)
            stack.enter_context(patch.dict(os.environ, {"KEYTAO_AI_PRIMARY_ROUTING": "0"}))
            if env:
                stack.enter_context(patch.dict(os.environ, env))
            if tool_override is not None:
                stack.enter_context(
                    patch.object(replay.commands, "call_tool_function", side_effect=tool_override)
                )
            await replay.seed()
            if execution_in_flight:
                self.assertTrue(replay.store.begin_execution(replay.prior_record))
            if model_error is not None:
                replay.client.create.side_effect = model_error
                ctx = replay.chat.TurnContext(
                    bot=SimpleNamespace(),
                    event=SimpleNamespace(to_me=to_me),
                    platform=platform,
                    user_id=replay.author.actor_id,
                    message_text=message,
                    normalized_message_text=message,
                    conv_key=replay.author,
                    space_key=replay.author.space_key,
                    memory_context=replay.memory,
                    owner_label="Offline owner",
                    command_intent_for=AsyncMock(return_value=replay.chat.MessageCommandIntent()),
                )
                msg_tok = replay.chat._current_turn_message.set(message)
                turn_tok = replay.chat._current_conversational_turn.set(None)
                try:
                    stages = replay.chat.STAGES
                    start = next(
                        i for i, stage in enumerate(stages)
                        if stage.__name__ == "_stage_understand_operation_early"
                    )
                    for stage in stages[start:]:
                        if await stage(ctx):
                            break
                finally:
                    replay.chat._current_turn_message.reset(msg_tok)
                    replay.chat._current_conversational_turn.reset(turn_tok)
                replay.last_response = str(
                    ctx.response if ctx.response is not None else ctx.scoped_pending_response
                )
                outcome = replay.outcome(ctx)
            else:
                outcome = await replay.turn({"message": message, "to_me": to_me}, turn_raw)
            generate = replay.chat.get_ai_response_core
        return replay, outcome, generate

    async def test_ext_cjk_explicit_lookup_runs_without_model_and_preserves_old_card(self):
        """Explicit lookup for 二𫫇英 / 肥𬪩甘脆 calls dictionary tool directly with raw Unicode."""
        for word in ("二\U0002bac7英", "肥\U0002caa9甘脆"):
            # 1) Existing entry -> direct read-only lookup, 0 model calls, 0 writes
            with self.subTest(case="explicit_existing", word=word):
                replay, outcome, gen = await self._run_turn(
                    f"喵喵 查词：{word}",
                    raw=raw_operation(op="chat", operands=[], codes=[], frame="none"),
                    dictionary=[{"word": word, "code": "erwy", "type": "Phrase", "weight": 100}],
                )
                self.assertEqual(replay.calls, [("keytao_lookup_by_word", {"word": word})])
                self.assertEqual(replay.client.create.await_count, 0)
                gen.assert_not_awaited()
                self.assertIn(word, replay.last_response)
                self.assertIn("erwy", replay.last_response)
                self.assertEqual(outcome["write_count"], 0)

            # 2) Parser unavailable -> still hits dictionary tool with exact word
            with self.subTest(case="explicit_parser_down", word=word):
                replay, outcome, gen = await self._run_turn(
                    f"查词：{word}",
                    model_error=RuntimeError("429"),
                    dictionary=[{"word": word, "code": "erwy", "type": "Phrase", "weight": 100}],
                )
                self.assertEqual(replay.calls, [("keytao_lookup_by_word", {"word": word})])
                self.assertEqual(replay.client.create.await_count, 0)
                gen.assert_not_awaited()
                self.assertEqual(outcome["write_count"], 0)

            # 3) Live card preserved during explicit lookup (read-only encode supplement, no card overwrite)
            with self.subTest(case="preserves_live_card", word=word):
                async def encode_valid(name, args, *_a, **_kw):
                    if name == "keytao_lookup_by_word":
                        return json.dumps({"success": True, "word": args["word"], "phrases": []})
                    if name == "keytao_encode":
                        return json.dumps({
                            "success": True,
                            "word": args["word"],
                            "codes": ["erwy"],
                            "candidateCodes": ["erwy"],
                            "occupancyChecked": True,
                            "candidateStatuses": [{"code": "erwy", "occupied": False, "label": "空位"}],
                        })
                    raise AssertionError(f"unexpected tool {name}")

                replay, outcome, gen = await self._run_turn(
                    f"查词：{word}",
                    raw=raw_operation(op="chat", operands=[], codes=[], frame="none"),
                    live_ticket={
                        "type": "add",
                        "word": "翔安",
                        "recommended": "xgan",
                        "codes": ["xgan", "xgano"],
                    },
                    tool_override=encode_valid,
                )
                self.assertEqual(replay.client.create.await_count, 0)
                gen.assert_not_awaited()
                rec = replay.store.get_record(replay.author)
                self.assertIsNotNone(rec)
                self.assertEqual(rec.state.word, "翔安")
                self.assertIn(f"「{word}」未在词库中找到", replay.last_response)
                self.assertIn("erwy（空位）", replay.last_response)
                self.assertEqual(outcome["write_count"], 0)

            # 4) Bare-word semantic query still uses normal AI intent route & raw Unicode
            with self.subTest(case="bare_semantic_query", word=word):
                replay, outcome, _gen = await self._run_turn(
                    word,
                    raw=raw_operation(op="query", operands=[word], codes=[], frame="none"),
                    dictionary=[{"word": word, "code": "erwy", "type": "Phrase", "weight": 100}],
                )
                self.assertIn(("keytao_lookup_by_word", {"word": word}), replay.calls)
                self.assertIn("erwy", replay.last_response)
                self.assertEqual(outcome["write_count"], 0)

    async def test_common_bmp_and_multiword_lookup_preserved(self):
        """BMP single-word and extended-CJK multi-word explicit lookups work normally."""
        replay, outcome, gen = await self._run_turn(
            "喵喵 查词：肥醲甘脆",
            raw=raw_operation(op="chat", operands=[], codes=[], frame="none"),
            dictionary=[{"word": "肥醲甘脆", "code": "fngc", "type": "Phrase", "weight": 100}],
        )
        self.assertEqual(replay.calls, [("keytao_lookup_by_word", {"word": "肥醲甘脆"})])
        self.assertEqual(replay.client.create.await_count, 0)
        gen.assert_not_awaited()
        self.assertEqual(outcome["write_count"], 0)

        replay_multi, _outcome_multi, _gen_multi = await self._run_turn(
            "喵喵 查词：二\U0002bac7英 肥\U0002caa9甘脆",
            raw=raw_operation(op="chat", operands=[], codes=[], frame="none"),
        )
        self.assertIn(
            ("keytao_lookup_by_words_batch", {"words": ["二\U0002bac7英", "肥\U0002caa9甘脆"]}),
            replay_multi.calls,
        )

        # Multi-word not-found + empty encode preserves BOTH verified facts in summary
        async def multi_encode_empty(name, args, *_a, **_kw):
            if name == "keytao_lookup_by_words_batch":
                return json.dumps({
                    "success": True,
                    "results": [{"word": w, "phrases": []} for w in args["words"]],
                }, ensure_ascii=False)
            if name == "keytao_pending_items_by_words":
                return json.dumps({"success": True, "complete": True, "items": []})
            if name == "keytao_prepare_reviewed_add":
                return json.dumps({
                    "success": False,
                    "word": args["word"],
                    "message": "编码服务未返回有效结果",
                    "codes": [],
                }, ensure_ascii=False)
            raise AssertionError(f"unexpected tool {name}")

        replay_multi_empty, out_multi_empty, _gen_me = await self._run_turn(
            "喵喵 查词：二\U0002bac7英 肥\U0002caa9甘脆",
            tool_override=multi_encode_empty,
        )
        for w in ("二\U0002bac7英", "肥\U0002caa9甘脆"):
            self.assertIn(f"「{w}」未在词库中找到", replay_multi_empty.last_response)
        self.assertIn("编码服务未返回有效结果", replay_multi_empty.last_response)
        self.assertIsNone(replay_multi_empty.store.get_record(replay_multi_empty.author))
        self.assertEqual(out_multi_empty["write_count"], 0)

        # Extended CJK code-appendix query extraction
        from keytao_bot.plugins import chat_commands

        self.assertEqual(
            chat_commands._extract_code_appendix_query_words("二\U0002bac7英的编码是什么"),
            ("二\U0002bac7英",),
        )
        self.assertEqual(
            chat_commands._extract_code_appendix_query_words("肥\U0002caa9甘脆怎么查编码"),
            ("肥\U0002caa9甘脆",),
        )

    async def test_multi_character_lookup_reports_unpublished_words_and_missing_shape_codes(self):
        from keytao_bot.utils.keytao_single_char import single_character_encoding

        facts = {"佢": ("qú", "ql", "区"), "嘅": ("kǎi", "kh", "开")}

        async def tool(name, args, *_args, **_kwargs):
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "phrases": []})
            if name == "keytao_lookup_by_words_batch":
                return json.dumps({
                    "success": True,
                    "results": [{"word": word, "phrases": []} for word in args["words"]],
                })
            if name == "keytao_pending_items_by_words":
                return json.dumps({"success": True, "complete": True, "items": []})
            if name == "keytao_prepare_reviewed_add":
                word = args["word"]
                pinyin, code, occupant = facts[word]
                review = single_character_encoding(word, {
                    "type": "单字", "codes": [code],
                    "chars": [{
                        "char": word, "pinyin": pinyin, "pinyins": [pinyin],
                        "phoneticCode": code, "shapeCode": None,
                    }],
                })
                review["pronunciations"][0]["candidateStatuses"] = [
                    {"code": code, "occupied": True, "words": [occupant]},
                ]
                return json.dumps(review, ensure_ascii=False)
            raise AssertionError(f"Unexpected tool: {name}")

        active_ticket = {"type": "add", "word": "翔安", "codes": ["xgan"], "recommended": "xgan"}
        submit_ticket = {
            "type": "tool", "function_name": "keytao_submit_batch",
            "args": {"batch_id": "offline-batch"}, "prompt": "回复「提交」即可提审。",
        }
        for ticket, executing, route_ops in (
            (None, False, None),
            (active_ticket, False, None),
            ({**active_ticket, "legacy": True}, False, None),
            (active_ticket, True, None),
            (submit_ticket, True, ""),
        ):
            with self.subTest(ticket=ticket, executing=executing, route_ops=route_ops):
                replay, outcome, generate = await self._run_turn(
                    "佢 嘅",
                    raw=raw_operation(
                        op="query", operands=list(facts), codes=[], frame="none", query_mode="discovery",
                    ),
                    live_ticket=ticket, execution_in_flight=executing, tool_override=tool,
                    env={"KEYTAO_SEMANTIC_ROUTE_OPS": route_ops} if route_ops is not None else None,
                )
                self.assertIn("未在词库中找到：「佢」、「嘅」", replay.last_response)
                self.assertEqual(replay.last_response.count("未提供该字的拆分形码"), len(facts))
                self.assertIn("ql — 区", replay.last_response)
                self.assertIn("kh — 开", replay.last_response)
                self.assertIn("推荐编码：暂无", replay.last_response)
                self.assertNotIn("✅推荐", replay.last_response)
                self.assertNotIn("+形码", replay.last_response)
                self.assertEqual(outcome["write_count"], 0)
                generate.assert_not_awaited()
                if ticket:
                    self.assertNotIn("回复「取消」", replay.last_response)
                    self.assertIs(replay.store.get_record(replay.author), replay.prior_record)

    async def test_three_way_separation_not_found_vs_tool_failure_vs_encode_empty(self):
        """Distinguish lookup tool failure, verified not-found + encode empty, and encode outage."""
        word = "二\U0002bac7英"

        # Regime A: Lookup tool call failed -> stop, do NOT claim not-found, do NOT call review/LLM
        calls_a = []

        async def lookup_fail(name, args, *_a, **_kw):
            calls_a.append((name, args))
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": False, "word": args["word"], "error": "timeout", "phrases": []})
            raise AssertionError(f"must not call {name} after lookup failure")

        replay_a, _out_a, gen_a = await self._run_turn(
            f"查词：{word}",
            tool_override=lookup_fail,
        )
        self.assertEqual(calls_a, [("keytao_lookup_by_word", {"word": word})])
        self.assertEqual(replay_a.client.create.await_count, 0)
        gen_a.assert_not_awaited()
        self.assertIn("暂时无法查询", replay_a.last_response)
        self.assertNotIn("未在词库中找到", replay_a.last_response)
        self.assertNotIn("未收录", replay_a.last_response)

        # Regime B: Verified not-found + encode returned empty / unsupported codes (read-only, no review, no card)
        calls_b = []

        async def encode_no_result(name, args, *_a, **_kw):
            calls_b.append((name, args))
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": args["word"], "phrases": []})
            if name == "keytao_encode":
                return json.dumps({
                    "success": False,
                    "word": args["word"],
                    "codeSource": "none",
                    "codes": [],
                    "candidateCodes": [],
                    "chars": [],
                    "message": "编码服务未能返回有效候选编码",
                })
            raise AssertionError(f"must not call {name} on read-only explicit lookup")

        replay_b, out_b, gen_b = await self._run_turn(
            f"查词：{word}",
            tool_override=encode_no_result,
        )
        self.assertEqual(calls_b, [
            ("keytao_lookup_by_word", {"word": word}),
            ("keytao_encode", {"word": word}),
        ])
        self.assertEqual(replay_b.client.create.await_count, 0)
        gen_b.assert_not_awaited()
        self.assertIn(f"「{word}」未在词库中找到", replay_b.last_response)
        self.assertIn("编码服务未返回有效编码", replay_b.last_response)
        self.assertNotIn("无法离线核实", replay_b.last_response)
        self.assertNotIn("没法离线核实", replay_b.last_response)
        self.assertEqual(out_b["write_count"], 0)
        self.assertIsNone(replay_b.store.get_record(replay_b.author))

        # Regime C: Verified not-found + encode service unavailable (transient outage, read-only, no card)
        calls_c = []

        async def encode_down(name, args, *_a, **_kw):
            calls_c.append((name, args))
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": args["word"], "phrases": []})
            if name == "keytao_encode":
                return json.dumps({
                    "success": False,
                    "message": "编码服务暂时不可用；暂未取得服务端候选",
                })
            raise AssertionError(f"must not call {name} on read-only explicit lookup")

        replay_c, out_c, gen_c = await self._run_turn(
            f"查词：{word}",
            tool_override=encode_down,
        )
        self.assertEqual(calls_c, [
            ("keytao_lookup_by_word", {"word": word}),
            ("keytao_encode", {"word": word}),
        ])
        self.assertEqual(replay_c.client.create.await_count, 0)
        gen_c.assert_not_awaited()
        self.assertIn(f"「{word}」未在词库中找到", replay_c.last_response)
        self.assertIn("编码服务暂时不可用", replay_c.last_response)
        self.assertEqual(out_c["write_count"], 0)
        self.assertIsNone(replay_c.store.get_record(replay_c.author))

        # Regime D: Verified not-found + encode returns valid codes -> read-only supplement, STILL NO NEW CARD
        calls_d = []

        async def encode_valid(name, args, *_a, **_kw):
            calls_d.append((name, args))
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": args["word"], "phrases": []})
            if name == "keytao_encode":
                return json.dumps({
                    "success": True,
                    "word": args["word"],
                    "codes": ["erwy", "erwyo"],
                    "candidateCodes": ["erwy", "erwyo"],
                    "occupancyChecked": True,
                    "recommendedCode": "erwyo",
                    "candidateStatuses": [
                        {"code": "erwy", "occupied": False, "label": "空位"},
                        {"code": "erwyo", "occupied": True, "label": "已有「占位词」"},
                    ],
                })
            raise AssertionError(f"must not call {name} on read-only explicit lookup")

        replay_d, out_d, gen_d = await self._run_turn(
            f"查词：{word}",
            tool_override=encode_valid,
        )
        self.assertEqual(calls_d, [
            ("keytao_lookup_by_word", {"word": word}),
            ("keytao_encode", {"word": word}),
        ])
        self.assertEqual(replay_d.client.create.await_count, 0)
        gen_d.assert_not_awaited()
        self.assertIn(f"「{word}」未在词库中找到", replay_d.last_response)
        self.assertIn("推荐编码：erwy（已核验空位）", replay_d.last_response)
        self.assertIn("erwy（空位）", replay_d.last_response)
        self.assertIn("erwyo（已有「占位词」）", replay_d.last_response)
        self.assertNotIn("回复「加入」", replay_d.last_response)
        self.assertEqual(out_d["write_count"], 0)
        self.assertIsNone(replay_d.store.get_record(replay_d.author))

        async def encode_occupied_sound_code(name, args, *_a, **_kw):
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": args["word"], "phrases": []})
            if name == "keytao_encode":
                return json.dumps({
                    "success": True, "candidateCodes": ["ql"], "recommendedCode": "ql",
                    "occupancyChecked": True,
                    "candidateStatuses": [{"code": "ql", "occupied": True, "label": "已有「区」"}],
                    "chars": [{"char": "佢", "phoneticCode": "ql", "shapeCode": None}],
                })
            raise AssertionError(f"Unexpected tool {name}")

        replay_e, out_e, gen_e = await self._run_turn("查字 佢", tool_override=encode_occupied_sound_code)
        self.assertIn("「佢」未在词库中找到", replay_e.last_response)
        self.assertIn("ql（已有「区」）", replay_e.last_response)
        self.assertIn("未提供该字的拆分形码", replay_e.last_response)
        self.assertIn("推荐编码：暂无", replay_e.last_response)
        self.assertNotIn("+形码", replay_e.last_response)
        self.assertEqual(out_e["write_count"], 0)
        gen_e.assert_not_awaited()
        self.assertIsNone(replay_e.store.get_record(replay_e.author))

    def test_lookup_does_not_recommend_an_empty_code_for_unverified_pronunciation(self):
        from keytao_bot.plugins.openai_chat import _format_readonly_encode_supplement

        response = _format_readonly_encode_supplement("佢", {
            "success": True, "semanticPronunciationNeeded": True, "recommendedCode": "ql",
            "occupancyChecked": True, "candidateStatuses": [{"code": "ql", "occupied": False}],
        })
        self.assertIn("ql（空位）", response)
        self.assertIn("推荐编码：暂无，读音尚未核实", response)

    async def test_complaint_never_emits_add_card_and_explicit_add_preserved(self):
        """Ordinary complaint never calls keytao_prepare_reviewed_add; explicit add still works."""
        complaint = "喵喵消息老是被机器人删"
        for label, kwargs in (
            ("chat_to_me_false", {"raw": raw_operation(op="chat", operands=[], codes=[], frame="none"), "to_me": False}),
            ("chat_to_me_true", {"raw": raw_operation(op="chat", operands=[], codes=[], frame="none"), "to_me": True}),
            (
                "misclassified_query_full",
                {"raw": raw_operation(op="query", operands=["消息老是被机器人删"], codes=[], frame="none"), "to_me": False},
            ),
            (
                "misclassified_query_short",
                {"raw": raw_operation(op="query", operands=["被机器人删"], codes=[], frame="none"), "to_me": False},
            ),
            ("parser_unavailable", {"model_error": RuntimeError("429"), "to_me": False}),
        ):
            with self.subTest(case=label):
                replay, outcome, _gen = await self._run_turn(complaint, **kwargs)
                self.assertFalse(
                    any(name == "keytao_prepare_reviewed_add" for name, _ in replay.calls),
                    f"{label} unexpectedly called review: {replay.calls}",
                )
                self.assertEqual(outcome["candidates"], [])
                self.assertEqual(outcome["write_count"], 0)
                self.assertIsNone(replay.store.get_record(replay.author))

        # Additional passive/complaint phrasings misclassified as query must never emit add cards
        for msg, operand in (
            ("消息被删", "消息被删"),
            ("消息被吞", "消息被吞"),
            ("账号被封", "账号被封"),
            ("喵喵老是掉线", "老是掉线"),
            ("机器人总是没反应", "机器人总是没反应"),
            ("喵喵一直不回", "一直不回"),
        ):
            with self.subTest(complaint_query=msg):
                replay, outcome, _gen = await self._run_turn(
                    msg,
                    raw=raw_operation(op="query", operands=[operand], codes=[], frame="none"),
                    to_me=False,
                )
                self.assertFalse(
                    any(name == "keytao_prepare_reviewed_add" for name, _ in replay.calls),
                    f"{msg} unexpectedly called review: {replay.calls}",
                )
                self.assertEqual(outcome["candidates"], [])
                self.assertEqual(outcome["write_count"], 0)
                self.assertIsNone(replay.store.get_record(replay.author))

        # Explicit write command preserved
        replay_add, outcome_add, _gen_add = await self._run_turn(
            "喵喵 加词：显眼包",
            raw=raw_operation(op="add", operands=["显眼包"], codes=[], frame="direct"),
            to_me=True,
        )
        self.assertTrue(any(name == "keytao_prepare_reviewed_add" for name, _ in replay_add.calls))
        self.assertEqual(outcome_add["kind"], "candidates")
        self.assertIsNotNone(replay_add.store.get_record(replay_add.author))

    async def test_group_trigger_comment_misclassified_as_lookup_never_prepares_an_add(self):
        for query_mode in ("", "discovery"):
            with self.subTest(query_mode=query_mode):
                replay, outcome, _gen = await self._run_turn(
                    "键道简单", to_me=False,
                    raw=raw_operation(
                        op="query", operands=["键道简单"], codes=[], frame="none", query_mode=query_mode,
                    ),
                )
                self.assertEqual(replay.calls, [("keytao_lookup_by_word", {"word": "键道简单"})])
                self.assertEqual(replay.last_response, "这是离线解释。")
                self.assertEqual(outcome["write_count"], 0)
                self.assertIsNone(replay.store.get_record(replay.author))

    async def test_qq_health_reuses_watchdog_status_and_never_fabricates_group_health(self):
        """QQ health replies state only verified watchdog heartbeat scope and never guess group status."""
        from keytao_bot.utils import qq_health

        with tempfile.TemporaryDirectory() as tmp:
            status_file = Path(tmp) / "qq_status.json"
            now = 1_700_000_120.0

            status_file.write_text(json.dumps({
                "online": True, "offline_since": None, "heartbeat_at": now - 25,
            }))
            with patch.object(qq_health, "STATUS_FILE", status_file), patch.object(qq_health.time, "time", return_value=now):
                replay, _out, gen = await self._run_turn("QQ群的喵喵是不是异常了", to_me=True)
            gen.assert_not_awaited()
            self.assertEqual(replay.calls, [])
            self.assertIn("心跳", replay.last_response)
            self.assertIn("在线", replay.last_response)
            self.assertIn("无法", replay.last_response)
            self.assertNotIn("没坏", replay.last_response)
            self.assertNotIn("可能掉线", replay.last_response)

            status_file.write_text(json.dumps({
                "online": False, "offline_since": now - 420, "heartbeat_at": now - 15,
            }))
            with patch.object(qq_health, "STATUS_FILE", status_file), patch.object(qq_health.time, "time", return_value=now):
                replay_off, _out_off, gen_off = await self._run_turn("QQ群喵喵掉线了吗", to_me=True)
            gen_off.assert_not_awaited()
            self.assertIn("离线", replay_off.last_response)
            self.assertNotIn("docker restart", replay_off.last_response)

            status_file.write_text(json.dumps({
                "online": True, "offline_since": None, "heartbeat_at": now - 900,
            }))
            with patch.object(qq_health, "STATUS_FILE", status_file), patch.object(qq_health.time, "time", return_value=now):
                replay_stale, _out_stale, gen_stale = await self._run_turn("QQ群的喵喵是不是坏了", to_me=True)
            gen_stale.assert_not_awaited()
            self.assertIn("无法确认", replay_stale.last_response)
            self.assertNotIn("没坏", replay_stale.last_response)
            self.assertNotIn("可能掉线", replay_stale.last_response)

            status_file.unlink()
            with patch.object(qq_health, "STATUS_FILE", status_file), patch.object(qq_health.time, "time", return_value=now):
                replay_missing, _out_missing, gen_missing = await self._run_turn("QQ 群喵喵是否异常", to_me=True)
            gen_missing.assert_not_awaited()
            self.assertIn("无法确认", replay_missing.last_response)
            self.assertNotIn("没坏", replay_missing.last_response)
            self.assertNotIn("可能掉线", replay_missing.last_response)

        # Negative cases: personal QQ, QQ products, and binding help must NOT be hijacked
        for non_health in (
            "喵喵 我的QQ掉线了怎么办",
            "@喵喵 QQ音乐怎么坏了",
            "QQ群绑定怎么没反应",
        ):
            with self.subTest(non_health=non_health):
                self.assertIsNone(qq_health.parse_qq_health_question(non_health))

    async def test_telegram_group_real_entrypoint_routes_explicit_lookup_and_qq_health(self):
        """Real Telegram group should_handle + _handle_ai_chat_serialized routes 二𫫇英 & QQ health without LLM."""
        from keytao_bot.plugins import openai_chat, chat_commands
        from keytao_bot.utils import qq_health

        class _TelegramBot:
            def __init__(self):
                self.self_id = "tg-bot-1"
                self.sent = []

            async def call_api(self, api, **data):
                self.sent.append((api, data))
                return {"message_id": 999}

        class _TelegramPrivateEvent:
            pass

        class _TelegramGroupEvent:
            def __init__(self, text: str, *, user_id: int = 424242, chat_id: int = -100999):
                self._text = text
                self.from_ = SimpleNamespace(id=user_id, first_name="Tester", last_name="", username="tester")
                self.chat = SimpleNamespace(id=chat_id, type="supergroup", title="KeyTao Public")
                self.message_id = 777
                self.message_thread_id = None
                self.reply_to_message = None
                self.to_me = False

            def get_plaintext(self) -> str:
                return self._text

            def get_user_id(self) -> str:
                return str(self.from_.id)

            def get_message(self):
                return []

        tg_mod = types.ModuleType("nonebot.adapters.telegram")
        tg_mod.Bot = _TelegramBot
        tg_event_mod = types.ModuleType("nonebot.adapters.telegram.event")
        tg_event_mod.PrivateMessageEvent = _TelegramPrivateEvent
        tg_event_mod.GroupMessageEvent = _TelegramGroupEvent
        ob_mod = types.ModuleType("nonebot.adapters.onebot")
        ob_v11 = types.ModuleType("nonebot.adapters.onebot.v11")
        ob_v11.Bot = type("QQBot", (), {})
        ob_v11_event = types.ModuleType("nonebot.adapters.onebot.v11.event")
        ob_v11_event.PrivateMessageEvent = type("QQPrivateEvent", (), {})
        ob_v11_event.GroupMessageEvent = type("QQGroupEvent", (), {})

        adapter_stubs = {
            "nonebot.adapters.telegram": tg_mod,
            "nonebot.adapters.telegram.event": tg_event_mod,
            "nonebot.adapters.onebot": ob_mod,
            "nonebot.adapters.onebot.v11": ob_v11,
            "nonebot.adapters.onebot.v11.event": ob_v11_event,
        }

        bot = _TelegramBot()
        word = "二\U0002bac7英"
        event = _TelegramGroupEvent(f"喵喵 查词：{word}")

        tool_calls = []
        finished_replies = []

        async def fake_tool(name, args, platform, user_id, **_kw):
            tool_calls.append((name, args, platform, user_id))
            if name == "keytao_lookup_by_word":
                return json.dumps({
                    "success": True,
                    "word": args["word"],
                    "phrases": [],
                }, ensure_ascii=False)
            if name == "keytao_encode":
                return json.dumps({
                    "success": False,
                    "word": args["word"],
                    "codeSource": "none",
                    "codes": [],
                    "candidateCodes": [],
                    "chars": [],
                }, ensure_ascii=False)
            raise AssertionError(f"unexpected tool {name}")

        async def fake_finish(_bot, _event, _uid, _mctx, response, _qq_seg):
            finished_replies.append(str(response))

        store = harness.MemoryConversationStateStore()
        with (
            patch.dict(sys.modules, adapter_stubs),
            patch.object(openai_chat, "conversation_state_store", store),
            patch.object(chat_commands, "conversation_state_store", store),
            patch.object(chat_commands, "call_tool_function", side_effect=fake_tool),
            patch.object(openai_chat, "_finish_ai_chat_response", side_effect=fake_finish),
            patch.object(openai_chat, "remember_conversation"),
            patch.object(openai_chat, "get_ai_response_core", side_effect=AssertionError("LLM must not run")),
            patch.object(openai_chat, "AsyncOpenAI", side_effect=AssertionError("semantic model must not run")),
        ):
            self.assertTrue(await openai_chat.should_handle(bot, event))
            await openai_chat._handle_ai_chat_serialized(bot, event, "telegram", "424242")

        self.assertEqual(tool_calls, [
            ("keytao_lookup_by_word", {"word": word}, "telegram", "424242"),
            ("keytao_encode", {"word": word}, "telegram", "424242"),
        ])
        self.assertEqual(len(finished_replies), 1)
        self.assertIn(f"「{word}」未在词库中找到", finished_replies[0])
        self.assertIn("编码服务未返回有效编码", finished_replies[0])
        self.assertIsNone(store.get_record(harness.ConversationAddress.group("telegram", "-100999", "424242")))

        # Telegram group QQ health question grounded in qq_status.json without LLM
        finished_replies.clear()
        health_event = _TelegramGroupEvent("QQ群的喵喵是不是异常了")
        with tempfile.TemporaryDirectory() as tmp:
            status_file = Path(tmp) / "qq_status.json"
            now = 1_700_000_200.0
            status_file.write_text(json.dumps({"online": True, "offline_since": None, "heartbeat_at": now - 10}))
            with (
                patch.dict(sys.modules, adapter_stubs),
                patch.object(qq_health, "STATUS_FILE", status_file),
                patch.object(qq_health.time, "time", return_value=now),
                patch.object(openai_chat, "conversation_state_store", store),
                patch.object(chat_commands, "conversation_state_store", store),
                patch.object(openai_chat, "_finish_ai_chat_response", side_effect=fake_finish),
                patch.object(openai_chat, "remember_conversation"),
                patch.object(openai_chat, "get_ai_response_core", side_effect=AssertionError("LLM must not run")),
                patch.object(openai_chat, "AsyncOpenAI", side_effect=AssertionError("semantic model must not run")),
            ):
                self.assertTrue(await openai_chat.should_handle(bot, health_event))
                await openai_chat._handle_ai_chat_serialized(bot, health_event, "telegram", "424242")

        self.assertEqual(len(finished_replies), 1)
        self.assertIn("心跳", finished_replies[0])
        self.assertIn("无法", finished_replies[0])
        self.assertNotIn("没坏", finished_replies[0])

    def _web_chat_app(self):
        app = FastAPI()
        web_api_spec = importlib.util.find_spec("keytao_bot.plugins.web_api")
        web_api = importlib.util.module_from_spec(web_api_spec)
        driver = SimpleNamespace(config=SimpleNamespace(
            web_api_key="test-web-key", bot_identity_secret="test-identity-key",
        ))
        nonebot = sys.modules["nonebot"]
        with (
            patch.object(nonebot, "get_driver", return_value=driver),
            patch.object(nonebot, "get_app", return_value=app, create=True),
        ):
            web_api_spec.loader.exec_module(web_api)
        return app

    def test_web_api_chat_entrypoint_routes_explicit_lookup_and_qq_health_without_llm(self):
        """Real POST /api/chat routes 查词：二𫫇英 and QQ health directly without calling OpenAI."""
        from keytao_bot.plugins import chat_commands, openai_chat
        from keytao_bot.utils import qq_health

        app = self._web_chat_app()
        word = "二\U0002bac7英"
        tool_calls = []

        async def fake_tool(name, args, platform, user_id, **_kw):
            tool_calls.append((name, args, platform))
            if name == "keytao_lookup_by_word":
                return json.dumps({
                    "success": True,
                    "word": args["word"],
                    "phrases": [],
                }, ensure_ascii=False)
            if name == "keytao_encode":
                return json.dumps({
                    "success": False,
                    "word": args["word"],
                    "codeSource": "none",
                    "codes": [],
                    "candidateCodes": [],
                    "chars": [],
                    "message": "编码服务未能返回有效候选编码",
                }, ensure_ascii=False)
            raise AssertionError(f"unexpected tool {name}")

        store = harness.MemoryConversationStateStore()
        headers = {"Authorization": "Bearer test-web-key"}
        with (
            TestClient(app) as client,
            patch.object(openai_chat, "conversation_state_store", store),
            patch.object(chat_commands, "conversation_state_store", store),
            patch.object(chat_commands, "call_tool_function", side_effect=fake_tool),
            patch.object(openai_chat, "AsyncOpenAI", side_effect=AssertionError("LLM must not run")),
            patch.object(openai_chat, "remember_conversation"),
            patch.object(openai_chat, "schedule_memory_compaction"),
        ):
            resp = client.post(
                "/api/chat",
                json={"message": f"查词：{word}", "session_id": "web-sess-1"},
                headers=headers,
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()["reply"]
            self.assertEqual(tool_calls, [
                ("keytao_lookup_by_word", {"word": word}, "web-anon"),
                ("keytao_encode", {"word": word}, "web-anon"),
            ])
            self.assertIn(f"「{word}」未在词库中找到", body)
            self.assertIn("编码服务未返回有效编码", body)
            self.assertNotIn("无法离线核实", body)
            self.assertIsNone(store.get_record(harness.ConversationAddress.private("web-anon", "web-sess-1")))

            with tempfile.TemporaryDirectory() as tmp:
                missing_file = Path(tmp) / "qq_status.json"
                with patch.object(qq_health, "STATUS_FILE", missing_file):
                    health_resp = client.post(
                        "/api/chat",
                        json={"message": "QQ群的喵喵是不是异常了", "session_id": "web-sess-1"},
                        headers=headers,
                    )
            self.assertEqual(health_resp.status_code, 200)
            health_body = health_resp.json()["reply"]
            self.assertIn("无法确认", health_body)
            self.assertNotIn("没坏", health_body)
            self.assertNotIn("可能掉线", health_body)

    def test_web_chat_uses_shared_semantic_lookup_before_pending_confirmation(self):
        from keytao_bot.harness import semantic_parser
        from keytao_bot.harness.state import PendingAddWord
        from keytao_bot.plugins import chat_commands, openai_chat

        app = self._web_chat_app()
        store = harness.MemoryConversationStateStore()
        address = harness.ConversationAddress.private("web-anon", "session-one")
        store.set(address, PendingAddWord("翔安", "xgan", [("xgan", False)]))
        original = store.get_record(address)
        parsed = semantic_parser.SemanticParse.from_raw(raw_operation(
            op="query", operands=["辫"], codes=[], frame="direct", query_mode="lookup",
        ))
        lookup = AsyncMock(side_effect=[
            json.dumps({"success": True, "phrases": [{"word": "辫", "code": "bbau", "type": "Single"}]}),
            json.dumps({"success": False}),
        ])
        with (
            TestClient(app) as client,
            patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": "query,chat,pending_release,pending_answer"}),
            patch.object(openai_chat, "conversation_state_store", store),
            patch.object(chat_commands, "conversation_state_store", store),
            patch.object(openai_chat, "get_history", return_value=[]),
            patch.object(openai_chat, "AsyncOpenAI", return_value=FakeClient()),
            patch.object(openai_chat, "WORD_QUERY_INTENT_MODEL", "offline-model"),
            patch.object(semantic_parser, "parse_operation", AsyncMock(return_value=parsed)) as parse,
            patch.object(chat_commands, "call_tool_function", lookup),
            patch.object(openai_chat, "get_ai_response_core", AsyncMock(return_value="「辫」的编码是 bbau（单字）。")) as generate,
            patch.object(openai_chat, "handle_pending_message_core", AsyncMock(return_value=None)) as pending,
            patch.object(openai_chat, "remember_conversation") as remember,
            patch.object(openai_chat, "schedule_memory_compaction"),
        ):
            headers = {"Authorization": "Bearer test-web-key"}
            rejected = client.post(
                "/api/chat", json={"message": "辫字怎么打", "session_id": "session-one", "user_id": "owner"},
                headers=headers,
            )
            self.assertEqual(rejected.status_code, 401)
            parse.assert_not_awaited()
            help_response = client.post(
                "/api/chat", json={"message": "/help", "session_id": "session-two"}, headers=headers,
            )
            self.assertEqual(help_response.status_code, 200, help_response.text)
            self.assertIn("我是喵喵", help_response.json()["reply"])
            parse.assert_not_awaited()
            generate.assert_not_awaited()
            remember.reset_mock()
            response = client.post(
                "/api/chat", json={"message": "辫字怎么打", "session_id": "session-one"}, headers=headers,
            )
            self.assertEqual(response.status_code, 200, response.text)
            parse.assert_awaited_once()
            generate.assert_awaited_once()
            self.assertIn("bbau", generate.await_args.args[4])
            self.assertIn("单字（Single）", generate.await_args.args[4])
            pending.assert_not_awaited()
            self.assertEqual(response.json()["reply"], "「辫」的编码是 bbau（单字）。")
            self.assertEqual(
                [call.args for call in lookup.await_args_list],
                [
                    ("keytao_lookup_by_word", {"word": "辫"}, "web-anon", "session-one"),
                    ("keytao_encode", {"word": "辫"}, "web-anon", "session-one"),
                ],
            )
            self.assertIs(store.get_record(address), original)
            remember.assert_called_once()

            parse.reset_mock(return_value=True)
            parse.return_value = semantic_parser.SemanticParse.from_raw(raw_operation(
                op="chat", operands=[], codes=[], frame="none",
            ))
            lookup.reset_mock()
            generate.reset_mock()
            generate.return_value = "键道的规则挺直观，练熟字根会更顺手。"
            chat = client.post(
                "/api/chat", json={"message": "键道简单", "session_id": "session-two"}, headers=headers,
            )
            self.assertEqual(chat.status_code, 200, chat.text)
            self.assertEqual(chat.json()["reply"], generate.return_value)
            parse.assert_awaited_once()
            generate.assert_awaited_once()
            self.assertTrue(generate.await_args.kwargs["conversation_only"])
            lookup.assert_not_awaited()
            pending.assert_not_awaited()
            self.assertIsNone(store.get_record(harness.ConversationAddress.private("web-anon", "session-two")))
            self.assertIs(store.get_record(address), original)

            parse.reset_mock()
            parse.return_value = semantic_parser.SemanticParse(failure="timeout", error="fixture timeout")
            generate.reset_mock()
            generate.return_value = "今天练习得很顺利。"
            unavailable = client.post(
                "/api/chat", json={"message": "今天练得顺吗？", "session_id": "session-one"}, headers=headers,
            )
            self.assertEqual(unavailable.status_code, 200, unavailable.text)
            parse.assert_awaited_once()
            generate.assert_awaited_once()
            self.assertTrue(generate.await_args.kwargs["preserve_pending"])
            self.assertTrue(generate.await_args.kwargs["released_pending_turn"])
            self.assertIs(generate.await_args.kwargs["preserved_record"], original)
            lookup.assert_not_awaited()
            pending.assert_not_awaited()
            self.assertIs(store.get_record(address), original)

    def test_web_explicit_multi_lookup_preserves_executing_ticket(self):
        from keytao_bot.plugins import chat_commands, openai_chat

        app = self._web_chat_app()
        store = harness.MemoryConversationStateStore()
        address = harness.ConversationAddress.private("web-anon", "session-one")
        store.set(address, harness.PendingAddWord("校对", "xtdv", [("xtdv", False)]))
        ticket = store.get_record(address)
        self.assertTrue(store.begin_execution(ticket))
        execution_id = ticket.execution_id
        phrases = [
            {"word": "翔安", "code": "xgan", "type": "Phrase"},
            {"word": "济济", "code": "jiji", "type": "Phrase"},
        ]
        lookup = AsyncMock(side_effect=[
            json.dumps({
                "success": True,
                "results": [{"word": phrase["word"], "phrases": [phrase]} for phrase in phrases],
            }),
            json.dumps({"success": True, "complete": True, "items": []}),
        ])
        with (
            TestClient(app) as client,
            patch.object(openai_chat, "conversation_state_store", store),
            patch.object(chat_commands, "conversation_state_store", store),
            patch.object(chat_commands, "call_tool_function", lookup),
            patch.object(openai_chat, "AsyncOpenAI", side_effect=AssertionError("Unexpected model")),
            patch.object(openai_chat, "remember_conversation"),
        ):
            response = client.post(
                "/api/chat", json={"message": "查词 翔安 济济", "session_id": "session-one"},
                headers={"Authorization": "Bearer test-web-key"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        for phrase in phrases:
            self.assertIn(phrase["code"], response.json()["reply"])
        self.assertEqual(lookup.await_args_list, [
            call("keytao_lookup_by_words_batch", {"words": ["翔安", "济济"]}, "web-anon", "session-one"),
            call("keytao_pending_items_by_words", {"words": ["翔安", "济济"]}, "web-anon", "session-one"),
        ])
        self.assertIs(store.get_record(address), ticket)
        self.assertEqual(ticket.execution_id, execution_id)

    def test_chat_prompts_include_no_status_fabrication_guardrail(self):
        """Both lightweight chat prompt and full core prompt forbid fabricating bot/QQ health."""
        from keytao_bot.harness.orchestrator import _CONVERSATION_RETRY_SYSTEM_PROMPT
        from keytao_bot.plugins.chat_prompt import SYSTEM_PROMPT_CORE

        for prompt in (_CONVERSATION_RETRY_SYSTEM_PROMPT, SYSTEM_PROMPT_CORE):
            self.assertIn("掉线", prompt)
            self.assertIn("无法", prompt)


if __name__ == "__main__":
    unittest.main()
