"""A keyword-only mention the model reads as chat gets a chat reply, never a lookup or add card."""

import unittest
from contextlib import ExitStack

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
    async def run_turn(self, message, *, to_me, live_ticket=None):
        row = {"id": "keyword-chat", "sender": "keyword-owner", "dictionary": [], "candidate_facts": AnyWordFacts()}
        if live_ticket:
            row["live_ticket"] = live_ticket
        replay = Replay(row, harness, FakeClient)
        chat_raw = raw_operation(op="chat", operands=[], codes=[], frame="none")
        with ExitStack() as stack:
            for context in replay.patches():
                stack.enter_context(context)
            await replay.seed()
            outcome = await replay.turn({"message": message, "to_me": to_me}, chat_raw)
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
        for message in ("嘉豪", "喵喵 嘉豪"):
            with self.subTest(message=message):
                replay, _outcome, _generate = await self.run_turn(message, to_me=True)
                self.assertIn(("keytao_lookup_by_word", {"word": "嘉豪"}), replay.calls)

    async def test_keyword_reply_to_own_live_ticket_keeps_ticket_handling(self):
        ticket = {"type": "add", "word": "燃面", "codes": ["rfmm", "rfmmo"], "recommended": "rfmm"}
        replay, _outcome, generate = await self.run_turn("喵喵 取消", to_me=False, live_ticket=ticket)
        self.assertEqual(replay.last_response, "已取消。")
        self.assertIsNone(replay.store.get_record(replay.author))
        generate.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
