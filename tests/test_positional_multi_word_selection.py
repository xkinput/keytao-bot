"""Regressions for positional bare-number selection on multi-word candidate cards."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from keytao_bot.harness.state import PendingAddWord, PendingToolConfirm, _pending_add_word_payload
from keytao_bot.plugins import chat_routing, openai_chat
from keytao_bot.utils.pending_confirmation import advertised_command_suggestions
from tests import helpers
from tests.helpers import (
    B14MultiSelectionTests_assert_offline_selection,
    B14MultiSelectionTests_candidates,
    B14MultiSelectionTests_created,
    B14MultiSelectionTests_select,
    B14MultiSelectionTests_setUp,
    b14_multi_select_FACTS,
    raw_operation,
)


def _zhiying_reviewed_ticket() -> PendingToolConfirm:
    """Build the two-word reviewed ticket matching the reported chat transcript."""
    word1_candidates = [("fkyg", True), ("fkygu", False), ("fkygui", False)]
    word1_occupied = {"fkyg": ["止盈"]}
    word1_assessments = [{
        "newWord": "直营",
        "occupantWord": "止盈",
        "occupantCode": "fkyg",
        "freeCode": "fkygu",
        "verdict": "unclear",
        "newCode": "fkygu",
    }]
    pending1 = PendingAddWord(
        word="直营",
        recommended_code="fkygu",
        candidates=word1_candidates,
        server_candidates=word1_candidates,
        server_occupied_words=word1_occupied,
        server_ordering_assessments=word1_assessments,
        needs_manual_review=False,
        pronunciation_codes={code: "zhi ying" for code, _ in word1_candidates},
        pronunciation_recommended_codes=["fkygu"],
    )

    word2_candidates = [("fyd", True), ("fydu", True), ("fydui", False), ("fyduio", False)]
    word2_occupied = {"fyd": ["这样的"], "fydu": ["反应堆"]}
    word2_assessments = [{
        "newWord": "直营店",
        "occupantWord": "这样的",
        "occupantCode": "fyd",
        "freeCode": "fydui",
        "verdict": "front_more_common",
        "newCode": "fyd",
    }]
    pending2 = PendingAddWord(
        word="直营店",
        recommended_code="fyd",
        candidates=word2_candidates,
        server_candidates=word2_candidates,
        server_occupied_words=word2_occupied,
        server_ordering_assessments=word2_assessments,
        needs_manual_review=False,
        pronunciation_codes={code: "zhí yíng diàn" for code, _ in word2_candidates},
        pronunciation_recommended_codes=["fyd"],
    )

    return PendingToolConfirm(
        function_name="keytao_batch_add_to_draft",
        args={
            "items": [
                {
                    "action": "Create",
                    "word": "直营",
                    "code": "fkygu",
                    "type": "Phrase",
                    "needsManualReview": False,
                },
                {
                    "action": "Create",
                    "word": "直营店",
                    "code": "fyd",
                    "type": "Phrase",
                    "needsManualReview": False,
                },
            ],
            "_reviewed_multi_word": True,
            "_query_words": ["直营", "直营店"],
            "_candidate_scopes": [
                {
                    "word": "直营",
                    "candidates": [list(pair) for pair in word1_candidates],
                    "occupiedWords": word1_occupied,
                    "orderingAssessments": word1_assessments,
                    "reviewedState": _pending_add_word_payload(pending1),
                },
                {
                    "word": "直营店",
                    "candidates": [list(pair) for pair in word2_candidates],
                    "occupiedWords": word2_occupied,
                    "orderingAssessments": word2_assessments,
                    "reviewedState": _pending_add_word_payload(pending2),
                },
            ],
        },
        confirmation_source="local_preview",
    )


def _three_word_ticket() -> PendingToolConfirm:
    """Build a three-word reviewed ticket with independent free codes."""
    specs = [
        ("甲词", "jici", [("jc", False), ("jci", False), ("jcia", False)]),
        ("乙词", "yici", [("yc", False), ("yci", False), ("ycia", False)]),
        ("丙词", "bingci", [("bc", False), ("bci", False), ("bcia", False)]),
    ]
    items = []
    scopes = []
    for word, pinyin, candidates in specs:
        rec = candidates[0][0]
        pending = PendingAddWord(
            word=word,
            recommended_code=rec,
            candidates=candidates,
            server_candidates=candidates,
            server_occupied_words={},
            server_ordering_assessments=[],
            needs_manual_review=False,
            pronunciation_codes={code: pinyin for code, _ in candidates},
            pronunciation_recommended_codes=[rec],
        )
        items.append({
            "action": "Create",
            "word": word,
            "code": rec,
            "type": "Phrase",
            "needsManualReview": False,
        })
        scopes.append({
            "word": word,
            "candidates": [list(pair) for pair in candidates],
            "occupiedWords": {},
            "orderingAssessments": [],
            "reviewedState": _pending_add_word_payload(pending),
        })
    return PendingToolConfirm(
        function_name="keytao_batch_add_to_draft",
        args={
            "items": items,
            "_reviewed_multi_word": True,
            "_query_words": [word for word, _, _ in specs],
            "_candidate_scopes": scopes,
        },
        confirmation_source="local_preview",
    )


class PositionalMultiWordSelectionUnitTests(unittest.TestCase):
    def test_incident_2_3_binds_positionally_and_suppresses_reorder(self) -> None:
        ticket = _zhiying_reviewed_ticket()
        original = copy.deepcopy(ticket)
        for text in ("2 3", "@喵喵 2 3", "2、3", "2,3", "2，3", "2和3", "2 3，加入", "加入 2 3"):
            with self.subTest(text=text):
                derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, text)
                self.assertIsNone(error)
                self.assertIsNotNone(derived)
                self.assertEqual(intent.intent, "pending_confirm")
                self.assertEqual(
                    [(item["word"], item["code"]) for item in derived.args["items"]],
                    [("直营", "fkygu"), ("直营店", "fydui")],
                )
                self.assertEqual(derived.args["_unselected_words"], [])
                self.assertEqual(derived.args["_candidate_scopes"][1]["orderingAssessments"], [])
                self.assertTrue(chat_routing.message_authorizes_live_pending_mutation(text, ticket))
        self.assertEqual(ticket, original)

    def test_duplicate_index_across_words_and_submit_variants(self) -> None:
        ticket = _zhiying_reviewed_ticket()
        derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, "3 3")
        self.assertIsNone(error)
        self.assertEqual(intent.intent, "pending_confirm")
        self.assertEqual(
            [(item["word"], item["code"]) for item in derived.args["items"]],
            [("直营", "fkygui"), ("直营店", "fydui")],
        )

        for text in ("2 3，加入并提交", "加入并提交 2 3"):
            with self.subTest(text=text):
                derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, text)
                self.assertIsNone(error)
                self.assertEqual(intent.intent, "pending_add_and_submit")
                self.assertEqual(
                    [(item["word"], item["code"]) for item in derived.args["items"]],
                    [("直营", "fkygu"), ("直营店", "fydui")],
                )
                self.assertTrue(chat_routing.message_authorizes_live_pending_mutation(text, ticket))

    def test_positional_selection_preserves_validated_reorder_and_respects_protected_occupant(self) -> None:
        ticket = _zhiying_reviewed_ticket()
        derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, "2 1")
        self.assertIsNone(error)
        self.assertEqual(intent.intent, "pending_confirm")
        self.assertEqual(
            [(item["word"], item["code"]) for item in derived.args["items"]],
            [("直营", "fkygu"), ("直营店", "fyd")],
        )
        self.assertEqual(len(derived.args["_candidate_scopes"][1]["orderingAssessments"]), 1)

        derived_partial, intent_partial, error_partial = chat_routing._resolve_multi_word_pending_candidate_selection(
            ticket, "1 3",
        )
        self.assertIsNone(error_partial)
        self.assertEqual(intent_partial.intent, "pending_confirm")
        self.assertEqual(
            [(item["word"], item["code"]) for item in derived_partial.args["items"]],
            [("直营店", "fydui")],
        )
        self.assertEqual(derived_partial.args["_unselected_words"], ["直营"])
        self.assertTrue(any("止盈" in line for line in derived_partial.args["_selection_skipped"]))

    def test_count_mismatch_and_bare_codes_return_actionable_contract_valid_reply(self) -> None:
        ticket = _zhiying_reviewed_ticket()
        store = helpers.harness.MemoryConversationStateStore()
        key = helpers.harness.ConversationAddress.group("qq", "g-pos", "u-pos")
        store.set(key, ticket)

        for text, expected_count_fragment in (
            ("3", "你发了 1 个编号"),
            ("换 2", "你发了 1 个编号"),
            ("1 2 3", "你发了 3 个编号"),
            ("fkygu fydui", "请带词名选择"),
            ("1重新编码+2", "请带词名选择"),
        ):
            with self.subTest(text=text):
                derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, text)
                self.assertIsNone(derived)
                self.assertIsNone(intent)
                self.assertIsNotNone(error)
                self.assertIn("直营、直营店", error)
                self.assertIn(expected_count_fragment, error)
                self.assertIn("本次未写入", error)
                self.assertFalse(chat_routing.message_authorizes_live_pending_mutation(text, ticket))

                with patch.object(openai_chat, "conversation_state_store", store):
                    delivered = openai_chat._enforce_advertised_reply_contract(error, key)
                self.assertEqual(str(delivered), str(error))
                suggestions = advertised_command_suggestions(delivered)
                self.assertTrue(suggestions)
                for suggestion in suggestions:
                    self.assertTrue(
                        chat_routing.message_authorizes_live_pending_mutation(suggestion, ticket),
                        suggestion,
                    )

    def test_out_of_range_code_collision_and_unsafe_frames_fail_closed(self) -> None:
        ticket = _zhiying_reviewed_ticket()
        derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, "2 9")
        self.assertIsNone(derived)
        self.assertIsNone(intent)
        self.assertIn("候选编号无效或重复", error)
        self.assertFalse(chat_routing.message_authorizes_live_pending_mutation("2 9", ticket))

        for unsafe in ("2 3？", "不要 2 3", "他说 2 3", "他说「2 3」", "「『2 3』」"):
            with self.subTest(unsafe=unsafe):
                derived, intent, _error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, unsafe)
                self.assertIsNone(derived)
                self.assertIsNone(intent)
                self.assertFalse(chat_routing.message_authorizes_live_pending_mutation(unsafe, ticket))

        # Same code collision across two words must still be rejected cleanly.
        colliding = _three_word_ticket()
        colliding.args["items"] = colliding.args["items"][:2]
        colliding.args["_query_words"] = ["甲词", "乙词"]
        colliding.args["_candidate_scopes"] = colliding.args["_candidate_scopes"][:2]
        colliding.args["_candidate_scopes"][1]["candidates"][1] = ["jci", False]
        colliding.args["_candidate_scopes"][1]["reviewedState"]["candidates"][1] = ("jci", False)
        colliding.args["_candidate_scopes"][1]["reviewedState"]["serverCandidates"][1] = ("jci", False)
        derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(colliding, "2 2")
        self.assertIsNone(derived)
        self.assertIsNone(intent)
        self.assertIn("选了同一个编码 jci", error)

    def test_three_word_positional_selection_and_two_number_mismatch(self) -> None:
        ticket = _three_word_ticket()
        derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, "2 3 1")
        self.assertIsNone(error)
        self.assertEqual(intent.intent, "pending_confirm")
        self.assertEqual(
            [(item["word"], item["code"]) for item in derived.args["items"]],
            [("甲词", "jci"), ("乙词", "ycia"), ("丙词", "bc")],
        )

        derived, intent, error = chat_routing._resolve_multi_word_pending_candidate_selection(ticket, "2 3")
        self.assertIsNone(derived)
        self.assertIsNone(intent)
        self.assertIn("当前有 3 个候选词（甲词、乙词、丙词）", error)
        self.assertIn("你发了 2 个编号", error)


class PositionalMultiWordReplayTests(unittest.IsolatedAsyncioTestCase):
    setUp = B14MultiSelectionTests_setUp
    candidates = B14MultiSelectionTests_candidates
    select = B14MultiSelectionTests_select
    assert_offline_selection = B14MultiSelectionTests_assert_offline_selection
    created = B14MultiSelectionTests_created

    async def test_unquoted_and_quoted_positional_numbers_write_exact_batch(self) -> None:
        words = ("债市", "胡桃木")
        prompt = await self.candidates(*words)
        # Unquoted @bot 2 1 right after the multi-word card (matches the reported QQ transcript).
        await self.replay.turn({"message": "2 1", "to_me": True}, raw_operation())
        self.assertEqual(self.created(), [("债市", "qheki"), ("胡桃木", "htm")], self.replay.last_response)
        self.assertEqual(sum(name == "keytao_submit_batch" for name, _ in self.replay.writes), 0)
        self.assert_offline_selection()

        # Quoted reply with add-and-submit suffix.
        prompt = await self.candidates(*words)
        await self.select("4 1，加入并提交", prompt)
        self.assertEqual(self.created(), [("债市", "fhek"), ("胡桃木", "htm")], self.replay.last_response)
        self.assertEqual(sum(name == "keytao_submit_batch" for name, _ in self.replay.writes), 1)
        self.assert_offline_selection()

    async def test_mismatch_reply_preserves_card_and_allows_named_followup(self) -> None:
        words = ("债市", "胡桃木")
        await self.candidates(*words)
        record = self.replay.store.get_record(self.replay.author)
        await self.replay.turn({"message": "3", "to_me": True}, raw_operation())
        self.assertEqual(self.replay.writes, [])
        self.assertIs(self.replay.store.get_record(self.replay.author), record)
        raw_reply = self.replay.chat._finish_ai_chat_response.await_args.args[4]
        delivered = self.replay.chat._prepare_user_facing_reply(raw_reply, self.replay.memory)
        self.assertIn("当前有 2 个候选词（债市、胡桃木）", delivered)
        self.assertIn("你发了 1 个编号", delivered)
        self.assertIn("债市 2，胡桃木 1", delivered)
        self.assertIn("本次未写入", delivered)
        self.assert_offline_selection()

        # Following up with the advertised named form succeeds even after the rejection turn.
        await self.replay.turn({"message": "债市 2，胡桃木 1", "to_me": True}, raw_operation())
        self.assertEqual(self.created(), [("债市", "qheki"), ("胡桃木", "htm")], self.replay.last_response)
        self.assert_offline_selection()

    async def test_single_word_bare_pair_still_selects_multiple_codes_for_that_word(self) -> None:
        prompt = await self.candidates("债市")
        await self.select("2 4", prompt)
        self.assertEqual(self.created(), [("债市", "qheki"), ("债市", "fhek")], self.replay.last_response)
        self.assert_offline_selection()


if __name__ == "__main__":
    unittest.main()
