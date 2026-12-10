"""B2 batch B: a new command that replaces the author's live card says so; chat and questions keep it.

Real keytao-draft, lookup and review tools behind the offline HTTP contract; only the
transport and the semantic parse are fake.
"""

import unittest
from collections import OrderedDict
from unittest.mock import AsyncMock, patch

from keytao_bot.harness import state as store_module
from keytao_bot.harness.semantic_parser import validate_operation
from tests.helpers import (
    REAL_REVIEW_READS,
    TOOLS,
    B18RealToolTests_setUp,
    B18RealToolTests_tearDown,
    OfflineResponse,
    harness,
    raw_operation,
    review,
)
from tests.test_intent_batch_a import REAL_LOOKUP_CODES, XiangAnHTTP
from tests.test_pending_reply_clarity import shift_state

SHIFT_CARD = "将执行：「基督徒」jdtv → jdt、「超导体」jdt → jdtv。\n回复「确认」执行，或「取消」。"
SHIFT_VOID = "之前那张顺延调码确认（将执行：「基督徒」jdtv → jdt…）已作废。"


class HTTP(XiangAnHTTP):
    FACTS = {**XiangAnHTTP.FACTS, "安翔": (["axxx", "axxxo", "axxxoo"], "an xiang")}

    def __init__(self):
        super().__init__()
        self.entries += [
            {"word": "想按", "code": "xxxfv", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtva", "type": "Phrase", "weight": 100},
            {"word": "超导体", "code": "jdt", "type": "Phrase", "weight": 100},
        ]


class CardReplaceBehaviorTests(unittest.IsolatedAsyncioTestCase):
    tearDown = B18RealToolTests_tearDown

    def setUp(self):
        B18RealToolTests_setUp(self)
        self.http = HTTP()
        self.enterContext(patch.object(TOOLS.http_client, "_keytao_client", self.http))
        self.enterContext(patch.multiple(review, **REAL_REVIEW_READS, lookup_codes=REAL_LOOKUP_CODES))
        functions = {**harness._lookup_tools.TOOL_FUNCTIONS,
                     **harness._review_tools.TOOL_FUNCTIONS, **TOOLS.TOOL_FUNCTIONS}
        self.enterContext(patch.object(self.replay.chat.tool_executor, "_get_tool_function", functions.get))
        self.enterContext(patch.object(review.http_client, "guarded_fetch", AsyncMock(return_value=OfflineResponse({}, 404))))
        self.enterContext(patch.object(review, "_review_cache", OrderedDict()))
        self.enterContext(patch.object(review, "_evidence_host_failures", {}))
        self.silent = []  # store-path overwrites of a live card: never announced
        self.enterContext(patch.dict(store_module._CARD_REPLACED_HOOKS, {
            "test.silent": lambda previous, caller: self.silent.append(caller),
        }))

    async def seed_shift(self):
        self.replay.store.delete(self.replay.author)
        self.replay.row["live_ticket"] = {
            "type": "tool", "function_name": "keytao_shift_phrase_code",
            "args": shift_state().args, "prompt": SHIFT_CARD,
        }
        await self.replay.seed()
        return self.replay.prior_record

    async def turn(self, message, **raw):
        await self.replay.turn({"message": message, "to_me": True}, raw_operation(**raw))
        return self.replay.last_response

    def record(self):
        return self.replay.store.get_record(self.replay.author)

    def assert_kept(self, card, response):
        self.assertIs(self.record(), card, response)
        self.assertFalse(card.execution_id, response)
        self.assertNotIn("已作废", response)
        self.assertEqual((self.silent, self.http.writes), ([], []), response)

    def assert_voided_with_notice(self, card, response):
        self.assertIsNot(self.record(), card, response)
        self.assertEqual(response.splitlines()[0], SHIFT_VOID, response)
        self.assertEqual(response.count("已作废"), 1, response)
        self.assertEqual((self.silent, self.http.writes), ([], []), response)

    async def test_5a_chat_or_help_on_a_live_card_is_answered_never_rescued_into_an_add_card(self):
        for op in ("chat", "help"):
            with self.subTest(op=op):
                card = await self.seed_shift()
                response = await self.turn("喵喵 加词翔安", op=op, operands=[], codes=[], frame="none")
                self.assert_kept(card, response)
                self.assertNotIn("xxxfoo", response)

    async def test_5a_other_still_rescues_the_add_and_now_voids_with_notice(self):
        card = await self.seed_shift()
        response = await self.turn("喵喵 加词翔安", op="other", operands=[], codes=[], frame="direct")
        self.assert_voided_with_notice(card, response)
        self.assertEqual(self.record().state.word, "翔安", response)

    async def test_5b_legacy_single_word_stage_add_voids_with_notice(self):
        """A low-confidence add the semantic route declined, reaching the legacy fallback stage."""
        chat = self.replay.chat
        for message, kind in (("加词 翔安", "PendingAddWord"), ("加词 翔安 安翔", "PendingToolConfirm")):
            with self.subTest(message=message):
                card = await self.seed_shift()
                ctx = chat.TurnContext(
                    bot=None, event=None, platform="qq", user_id=self.replay.author.actor_id,
                    message_text=message, normalized_message_text=message,
                    conv_key=self.replay.author, space_key=self.replay.author.space_key,
                    memory_context=self.replay.memory, owner_label="Offline owner",
                    history=list(self.replay.history),
                )
                ctx.command_intent_cache, ctx.command_intent_for = chat._chat_routing.command_intent_memoizer(
                    message, message,
                )
                ctx.operation_request, _violations = validate_operation(raw_operation(
                    op="add", operands=["翔安"], codes=[], confidence="low"), message, card.state)
                claims = chat.current_draft_delivery_claims.set([])
                turn = chat._current_turn_message.set(message)
                try:
                    self.assertFalse(await chat._stage_handle_simple_word_query(ctx))
                    response = chat._prepare_user_facing_reply(str(ctx.response), self.replay.memory)
                finally:
                    chat._current_turn_message.reset(turn)
                    chat.current_draft_delivery_claims.reset(claims)
                self.assert_voided_with_notice(card, response)
                self.assertEqual(type(self.record().state).__name__, kind, response)

    async def test_5c_bare_word_code_choice_voids_with_notice(self):
        card = await self.seed_shift()
        response = await self.turn("心胸狭窄 xxxfa", op="other", operands=[], codes=[], frame="direct")
        self.assert_voided_with_notice(card, response)
        self.assertTrue(self.record().state.args.get("word_code_choice"), response)

    async def test_5c_standalone_shift_options_void_with_notice(self):
        card = await self.seed_shift()
        response = await self.turn("基督徒顺延到jdtvb", op="other", operands=[], codes=[], frame="direct")
        self.assert_voided_with_notice(card, response)
        self.assertTrue(self.record().state.args.get("shift_options"), response)

    async def test_5c_dictionary_delete_options_void_with_notice_once(self):
        """Reached only inside execute_model_command_direct, which already voided the card (8ac9352 too)."""
        card = await self.seed_shift()
        response = await self.turn("删除 想按", op="delete", operands=["想按"], codes=[], frame="direct")
        self.assert_voided_with_notice(card, response)
        self.assertEqual(len(self.record().state.args["options"]), 2, response)

    async def test_5d_question_about_a_write_keeps_the_card_and_only_answers(self):
        for message, raw in (
            ("能把想按改成xxxfa吗？", dict(op="recode", operands=["想按"], codes=["xxxf", "xxxfa"])),
            ("能把「心胸狭窄」和「超导体」的编码对调吗？", dict(op="swap", operands=["心胸狭窄", "超导体"], codes=[])),
        ):
            with self.subTest(op=raw["op"]):
                card = await self.seed_shift()
                response = await self.turn(message, frame="question", **raw)
                self.assert_kept(card, response)
                self.assertNotIn("我理解为", response)
                self.assertNotIn("换位", response)

    async def follow_up(self, message, *, quoted=False):
        """Answer the live 翔安 card; return (caller, word) for every card the turn overwrote."""
        from tests.test_intent_batch_a import ticket

        overwritten = []
        self.enterContext(patch.dict(store_module._CARD_REPLACED_HOOKS, {"test.follow": lambda previous, caller: (
            overwritten.append((caller.rsplit(".", 1)[-1], previous.state.word)))}))
        self.assertTrue(self.replay.store.set(self.replay.author, ticket()))
        card = self.replay.chat._render_live_single_candidate_record(self.record())
        self.replay.store.bind_origin_prompt_digest(self.replay.author, self.replay.chat._prompt_capability_digest(card))
        self.replay.prompt = card
        self.replay.history[:] = [{"role": "assistant", "content": card}]
        await self.replay.turn({"message": message, "to_me": True, **({"quote_target": card} if quoted else {})},
                               raw_operation(op="other", operands=[], codes=[], refers_to_pending=True))
        self.assertNotIn("已作废", self.replay.last_response)
        self.assertEqual({word for _caller, word in overwritten}, {"翔安"}, self.replay.last_response)
        return [caller for caller, _word in overwritten]

    # Batch-A callers judged follow-ups: each overwrites only the card its own answer is about.
    async def test_follow_up_quoted_control_refreshes_the_quoted_card(self):
        self.assertIn("_stage_handle_quoted_pending_control", await self.follow_up("确认，加入并提交", quoted=True))

    async def test_follow_up_pending_core_binds_an_explicit_code_to_the_same_card(self):
        self.assertIn("handle_pending_message_core", await self.follow_up("用 xxxfa"))

    async def test_follow_up_confirmed_tool_plans_the_cards_own_displacement(self):
        self.assertIn("_execute_confirmed_tool", await self.follow_up("翔安替代想按"))

if __name__ == "__main__":
    unittest.main()
