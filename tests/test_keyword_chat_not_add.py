"""A keyword-only mention the model reads as chat gets a chat reply, never a lookup or add card."""

import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tests import test_state_machine as harness
from tests.test_semantic_parser import FakeClient, raw_operation

from eval.routing.replay_prod_cases import Replay


# Production turns (2026-11-27 .. 2026-12-09): the bot was not @-mentioned, only the
# keyword 键道/喵喵 triggered it, the model said chat, and G11 still offered an add card.
KEYWORD_ONLY_CHAT = (
    "键道本来就是懒人用",
    "键道六打字贼爽",
    "键道本质上就是笔画筛选方案",
    "删之前得先问问喵喵",
)
LOOKUP_OR_ADD = {"keytao_lookup_by_word", "keytao_lookup_by_words_batch", "keytao_prepare_reviewed_add"}


class AnyWordFacts(dict):
    def __missing__(self, word):
        return {"codes": ["xxxf", "xxxfo", "xxxfoo"], "recommended": "xxxfoo", "pinyin": "xiang an"}


class KeywordOnlyChatTests(unittest.IsolatedAsyncioTestCase):
    async def run_turn(self, message, *, to_me, live_ticket=None, raw=None, env=None, model_error=None):
        row = {"id": "keyword-chat", "sender": "keyword-owner", "dictionary": [], "candidate_facts": AnyWordFacts()}
        if live_ticket:
            row["live_ticket"] = live_ticket
        replay = Replay(row, harness, FakeClient)
        turn_raw = raw if raw is not None else raw_operation(op="chat", operands=[], codes=[], frame="none")
        with ExitStack() as stack:
            for context in replay.patches():
                stack.enter_context(context)
            if env:
                stack.enter_context(patch.dict(os.environ, env))
            await replay.seed()
            if model_error is not None:
                replay.client.create.side_effect = model_error
                from types import SimpleNamespace
                from unittest.mock import AsyncMock

                ctx = replay.chat.TurnContext(
                    bot=SimpleNamespace(), event=SimpleNamespace(to_me=to_me),
                    platform="qq", user_id=replay.author.actor_id,
                    message_text=message, normalized_message_text=message, conv_key=replay.author,
                    space_key=replay.author.space_key, memory_context=replay.memory, owner_label="Offline owner",
                    command_intent_for=AsyncMock(return_value=replay.chat.MessageCommandIntent()),
                )
                msg_tok = replay.chat._current_turn_message.set(message)
                turn_tok = replay.chat._current_conversational_turn.set(None)
                try:
                    stages = replay.chat.STAGES
                    start = next(i for i, stage in enumerate(stages) if stage.__name__ == "_stage_understand_operation_early")
                    for stage in stages[start:]:
                        if await stage(ctx):
                            break
                finally:
                    replay.chat._current_turn_message.reset(msg_tok)
                    replay.chat._current_conversational_turn.reset(turn_tok)
                replay.last_response = str(ctx.response if ctx.response is not None else ctx.scoped_pending_response)
                outcome = replay.outcome(ctx)
            else:
                outcome = await replay.turn({"message": message, "to_me": to_me}, turn_raw)
            generate = replay.chat.get_ai_response_core
        return replay, outcome, generate

    async def test_keyword_only_chat_gets_a_tool_free_chat_reply(self):
        for message in KEYWORD_ONLY_CHAT:
            with self.subTest(message=message):
                replay, outcome, generate = await self.run_turn(message, to_me=False)
                self.assertEqual([name for name, _args in replay.calls if name in LOOKUP_OR_ADD], [])
                self.assertEqual((outcome["kind"], outcome["candidates"], outcome["write_count"]), ("chat", [], 0))
                self.assertIsNone(replay.store.get_record(replay.author))
                self.assertEqual(replay.last_response, "这是离线解释。")
                generate.assert_awaited_once()
                self.assertIs(generate.await_args.kwargs.get("conversation_only"), True)

    async def test_addressed_bare_word_judged_chat_is_still_looked_up(self):
        # B2 Batch C ruling (e2610/e2612/e2708): even when @-addressed (to_me=True),
        # the single semantic parse decides chat/help vs query; G10/G11 only fall back
        # when semantic routing is unavailable or disabled.
        for message in ("嘉豪", "喵喵 嘉豪", "喵喵 删之前得先问问喵喵", "喵喵 荷马 和马"):
            with self.subTest(verdict="chat", message=message):
                replay, outcome, generate = await self.run_turn(message, to_me=True)
                self.assertEqual([name for name, _args in replay.calls if name in LOOKUP_OR_ADD], [])
                self.assertEqual((outcome["kind"], outcome["candidates"], outcome["write_count"]), ("chat", [], 0))
                self.assertIsNone(replay.store.get_record(replay.author))
                generate.assert_awaited_once()
                self.assertIs(generate.await_args.kwargs.get("conversation_only"), True)

        help_raw = raw_operation(op="help", operands=[], codes=[], frame="question")
        replay, outcome, generate = await self.run_turn("喵喵 加词怎么用", to_me=True, raw=help_raw)
        self.assertEqual([name for name, _args in replay.calls if name in LOOKUP_OR_ADD], [])
        self.assertEqual(outcome["write_count"], 0)
        self.assertIsNone(replay.store.get_record(replay.author))
        generate.assert_awaited_once()
        self.assertIs(generate.await_args.kwargs.get("help_turn"), True)

        for message, operands in (("喵喵 嘉豪", ["嘉豪"]), ("荷马 和马", ["荷马", "和马"])):
            with self.subTest(verdict="query", message=message):
                query_raw = raw_operation(op="query", operands=operands, codes=[], frame="none")
                replay, outcome, _generate = await self.run_turn(message, to_me=True, raw=query_raw)
                self.assertTrue(any(name in LOOKUP_OR_ADD for name, _args in replay.calls), replay.calls)
                self.assertEqual(outcome["write_count"], 0)

    async def test_multiword_and_bare_fallbacks_still_work_when_semantic_off_or_unavailable(self):
        class RateLimitError(Exception):
            pass

        for mode_name, kwargs in (
            ("semantic_off", {"env": {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}}),
            ("model_unavailable", {"model_error": RateLimitError("429")}),
        ):
            for message, expected_words in (("荷马 和马", ["荷马", "和马"]), ("嘉豪", ["嘉豪"])):
                with self.subTest(mode=mode_name, message=message):
                    replay, outcome, _generate = await self.run_turn(message, to_me=True, **kwargs)
                    self.assertTrue(any(name in LOOKUP_OR_ADD for name, _args in replay.calls), replay.calls)
                    self.assertEqual(outcome["write_count"], 0)
                    for word in expected_words:
                        self.assertIn(word, replay.last_response)

    async def test_keyword_reply_to_own_live_ticket_keeps_ticket_handling(self):
        ticket = {"type": "add", "word": "燃面", "codes": ["rfmm", "rfmmo"], "recommended": "rfmm"}
        replay, _outcome, generate = await self.run_turn("喵喵 取消", to_me=False, live_ticket=ticket)
        self.assertEqual(replay.last_response, "已取消。")
        self.assertIsNone(replay.store.get_record(replay.author))
        generate.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
