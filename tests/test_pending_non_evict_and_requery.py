"""Regressions for the 比目鱼 pending-card incident.

Covers:
1. parse_explicit_code_request never parses Chinese modifiers (e.g. 加入 不顶替)
   as an explicit code.
2. _NO_SHIFT_DUPLICATE_TAIL_RE accepts 不顶替/不替换 alongside 不顺延.
3. _protected_eviction_response advertises free-slot selection and passes the
   delivery contract without being rewritten into the candidate card.
4. _pending_card_text renders the live candidate card instead of replaying a
   protected-eviction refusal snippet.
5. Re-querying the same word while its PendingAddWord is live refreshes the
   actionable card (binding its reply message id) instead of emitting a
   read-only preserved-card notice, while querying a different word still
   preserves the live card.
"""

import asyncio
import copy
import json
import unittest
from unittest.mock import AsyncMock, patch

from keytao_bot.harness.authorization_grammar import (
    explicit_complete_add_item,
    explicit_same_code_requested,
    message_authorizes_mutation,
)
from keytao_bot.harness.state import ConversationAddress, PendingAddWord, PendingStateRecord
from keytao_bot.utils.explicit_code import parse_explicit_code_request


def _bimuyu_state() -> PendingAddWord:
    return PendingAddWord(
        word="比目鱼",
        recommended_code="bmyvi",
        candidates=[
            ("bmy", True),
            ("bmyv", True),
            ("bmyvi", False),
            ("bmyviu", False),
        ],
        server_candidates=[
            ("bmy", True),
            ("bmyv", True),
            ("bmyvi", False),
            ("bmyviu", False),
        ],
        occupied_words={"bmy": ["并没有"], "bmyv": ["本没有"]},
        server_occupied_words={"bmy": ["并没有"], "bmyv": ["本没有"]},
        pronunciation_codes={
            "bmy": "bi mu yu",
            "bmyv": "bi mu yu",
            "bmyvi": "bi mu yu",
            "bmyviu": "bi mu yu",
        },
        pronunciation_recommended_codes=["bmyvi"],
        needs_manual_review=False,
        code_remarks={
            "bmy": "review",
            "bmyv": "review",
            "bmyvi": "review",
            "bmyviu": "review",
        },
    )


class PendingNonEvictAndRequeryUnitTests(unittest.TestCase):
    def test_chinese_modifier_after_add_verb_is_never_parsed_as_code(self):
        for message in (
            "加入 不顶替",
            "加入 不顺延",
            "加入 重码",
            "添加 保留原位",
            "用 推荐",
            "加入 不顶替并提交",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_explicit_code_request(message, "比目鱼"))

        # Existing ASCII / numeric explicit code validation contracts remain intact.
        for message, expected in (
            ("加入 bmyvi", "bmyvi"),
            ("加入 bmyvi 并提交", "bmyvi"),
            ("加入编码12", "12"),
            ("加入 编码 12", "12"),
            ("添加 比目鱼 12", "12"),
            ("加入编码qx12", "qx12"),
        ):
            with self.subTest(message=message):
                req = parse_explicit_code_request(message, "比目鱼")
                self.assertIsNotNone(req)
                self.assertEqual(req.code, expected)

    def test_no_shift_duplicate_tail_accepts_non_eviction_synonyms(self):
        for command in (
            "加词 比目鱼 bmyv，不顶替",
            "加词 比目鱼 bmyv，不要顶替",
            "加词 比目鱼 bmyv，别顶替",
            "加词 比目鱼 bmyv，不替换其他词条",
            "加词 比目鱼 bmyv，不顺延",
        ):
            with self.subTest(command=command):
                self.assertTrue(message_authorizes_mutation(command))
                self.assertTrue(explicit_same_code_requested(command))
                self.assertEqual(
                    explicit_complete_add_item(command),
                    {
                        "action": "Create",
                        "word": "比目鱼",
                        "code": "bmyv",
                        "submitAfter": False,
                    },
                )

    def test_protected_eviction_and_non_evict_reply_pass_delivery_contract(self):
        from keytao_bot.plugins import chat_commands, chat_routing, openai_chat

        state = _bimuyu_state()
        key = ConversationAddress.group("qq", "865189947", "1010089230")
        store = openai_chat.conversation_state_store
        store.set(key, copy.deepcopy(state))
        try:
            record = store.get_record(key)
            refusal = chat_commands._protected_eviction_response(state, "bmyv", ("本没有",))
            self.assertIn("加入「比目鱼」需点名确认调整「本没有」的占位。bmyv 保留原位，未写入。", refusal)
            self.assertNotIn("不弱于", refusal)
            self.assertIn("候选空码：bmyvi、bmyviu。", refusal)
            self.assertIn("「加入，顶替 本没有」", refusal)
            self.assertIn("改用空码可直接发送上述空码", refusal)
            self.assertTrue(openai_chat._advertised_reply_matches_live_record(refusal, record))
            self.assertEqual(
                openai_chat._enforce_candidate_reply_contract(refusal, key),
                refusal,
            )

            non_evict_reply = chat_routing._pending_assent_rejection_response(state, "加入 不顶替")
            self.assertIsNotNone(non_evict_reply)
            self.assertNotIn("只能包含小写字母", non_evict_reply)
            self.assertNotIn("含有否定", non_evict_reply)
            self.assertIn("未指定要使用的编码，本次未写入。", non_evict_reply)
            self.assertIn("bmyvi（推荐）", non_evict_reply)
            self.assertTrue(openai_chat._advertised_reply_matches_live_record(non_evict_reply, record))

            # _pending_card_text must not replay the protected-eviction refusal as the card.
            record.origin_prompt_digest = chat_routing._prompt_capability_digest(refusal)
            history = [{"role": "assistant", "content": refusal}]
            card_text = openai_chat._pending_card_text(record, history)
            self.assertNotIn("保留原位，未写入。", card_text)
            self.assertIn("1. bmy", card_text)
            self.assertIn("3. bmyvi", card_text)
        finally:
            store.delete(key)


class SameWordRequeryRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_word_requery_refreshes_actionable_card_without_replacing_record(self):
        from keytao_bot.harness import state as store_module
        from keytao_bot.plugins import chat_commands, openai_chat
        from keytao_bot.utils.reply_copy import PRESERVED_CARD_LOOKUP_NOTICE

        key = ConversationAddress.group("qq", "865189947", "1010089230")
        store = openai_chat.conversation_state_store
        state = _bimuyu_state()
        store.set(key, copy.deepcopy(state), space_key=key.space_key, owner_label="リウキキ")
        original_record = store.get_record(key)

        review_payload = {
            "success": True,
            "word": "比目鱼",
            "type": "Phrase",
            "existing": [],
            "recommendedCode": "bmyvi",
            "needsManualReview": False,
            "reviewDisposition": "PASS",
            "pronunciations": [
                {
                    "pinyin": "bi mu yu",
                    "normalized": ["bi", "mu", "yu"],
                    "codes": ["bmy", "bmyv", "bmyvi", "bmyviu"],
                    "recommendedCode": "bmyvi",
                    "candidateStatuses": [
                        {"code": "bmy", "occupied": True, "words": ["并没有"], "entries": [{"word": "并没有", "weight": 100}]},
                        {"code": "bmyv", "occupied": True, "words": ["本没有"], "entries": [{"word": "本没有", "weight": 100}]},
                        {"code": "bmyvi", "occupied": False, "words": [], "entries": []},
                        {"code": "bmyviu", "occupied": False, "words": [], "entries": []},
                    ],
                    "sources": [{"source": "汉典", "url": "https://www.zdic.net/hans/%E6%AF%94%E7%9B%AE%E9%B1%BC"}],
                }
            ],
            "candidateOrderingAssessments": [],
        }

        async def fake_tool(name, args, platform, user_id):
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": args["word"], "phrases": []})
            if name == "keytao_pending_items_by_words":
                return json.dumps({"success": True, "complete": True, "bound": True, "items": []})
            if name == "keytao_prepare_reviewed_add":
                return json.dumps(review_payload)
            raise AssertionError(f"Unexpected tool: {name}")

        replaced = []
        try:
            with patch.dict(
                store_module._CARD_REPLACED_HOOKS,
                {"test.same_word": lambda previous, caller: replaced.append(caller)},
            ), patch.object(
                chat_commands, "call_tool_function", AsyncMock(side_effect=fake_tool),
            ), patch.object(
                chat_commands.user_resolver, "resolve_actor_binding", AsyncMock(return_value=True),
            ):
                reply = await chat_commands._try_handle_simple_single_word_query(
                    "比目鱼",
                    "qq",
                    "1010089230",
                    key,
                    key.space_key,
                    "リウキキ",
                    preserve_pending=True,
                )
            self.assertIsNotNone(reply)
            self.assertNotIn(PRESERVED_CARD_LOOKUP_NOTICE, reply)
            self.assertIn("1. bmy", reply)
            self.assertIn("3. bmyvi — ✅推荐", reply)
            self.assertIn("回复「加入」或「加入并提交」", reply)
            # Same live record is preserved without silent card replacement.
            self.assertIs(store.get_record(key), original_record)
            self.assertEqual(replaced, [])
            self.assertTrue(openai_chat._advertised_reply_matches_live_record(reply, original_record))

            # Also verify the multi-word entrypoint used by production word-discovery for single words.
            with patch.dict(
                store_module._CARD_REPLACED_HOOKS,
                {"test.same_word_multi": lambda previous, caller: replaced.append(caller)},
            ), patch.object(
                chat_commands, "call_tool_function", AsyncMock(side_effect=fake_tool),
            ), patch.object(
                chat_commands.user_resolver, "resolve_actor_binding", AsyncMock(return_value=True),
            ):
                multi_reply = await chat_commands._prepare_multi_word_query(
                    ("比目鱼",),
                    "qq",
                    "1010089230",
                    key,
                    key.space_key,
                    "リウキキ",
                    preserve_pending=True,
                )
            self.assertNotIn(PRESERVED_CARD_LOOKUP_NOTICE, multi_reply)
            self.assertIn("3. bmyvi — ✅推荐", multi_reply)
            self.assertIn("回复「加入」或「加入并提交」", multi_reply)
            self.assertIs(store.get_record(key), original_record)
            self.assertEqual(replaced, [])
        finally:
            store.delete(key)

    async def test_different_word_requery_still_preserves_live_card(self):
        from keytao_bot.plugins import chat_commands, openai_chat
        from keytao_bot.utils.reply_copy import PRESERVED_CARD_LOOKUP_NOTICE

        key = ConversationAddress.group("qq", "865189947", "1010089230")
        store = openai_chat.conversation_state_store
        store.set(key, _bimuyu_state(), space_key=key.space_key, owner_label="リウキキ")
        original_record = store.get_record(key)

        other_review = {
            "success": True,
            "word": "大熊猫",
            "type": "Phrase",
            "existing": [],
            "recommendedCode": "dxm",
            "needsManualReview": False,
            "reviewDisposition": "PASS",
            "pronunciations": [
                {
                    "pinyin": "da xiong mao",
                    "normalized": ["da", "xiong", "mao"],
                    "codes": ["dxm", "dxma"],
                    "recommendedCode": "dxm",
                    "candidateStatuses": [
                        {"code": "dxm", "occupied": False, "words": [], "entries": []},
                        {"code": "dxma", "occupied": False, "words": [], "entries": []},
                    ],
                    "sources": [{"source": "汉典", "url": "https://www.zdic.net/hans/%E5%A4%A7%E7%86%8A%E7%8C%AB"}],
                }
            ],
            "candidateOrderingAssessments": [],
        }

        async def fake_tool(name, args, platform, user_id):
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": args["word"], "phrases": []})
            if name == "keytao_pending_items_by_words":
                return json.dumps({"success": True, "complete": True, "bound": True, "items": []})
            if name == "keytao_prepare_reviewed_add":
                return json.dumps(other_review)
            raise AssertionError(f"Unexpected tool: {name}")

        try:
            with patch.object(
                chat_commands, "call_tool_function", AsyncMock(side_effect=fake_tool),
            ), patch.object(
                chat_commands.user_resolver, "resolve_actor_binding", AsyncMock(return_value=True),
            ):
                reply = await chat_commands._try_handle_simple_single_word_query(
                    "大熊猫",
                    "qq",
                    "1010089230",
                    key,
                    key.space_key,
                    "リウキキ",
                    preserve_pending=True,
                )
            self.assertIn(PRESERVED_CARD_LOOKUP_NOTICE, reply)
            self.assertIs(store.get_record(key), original_record)
            self.assertEqual(store.get_record(key).state.word, "比目鱼")
        finally:
            store.delete(key)


if __name__ == "__main__":
    unittest.main()
