"""Offline regression checks for multi-code reorder across deterministic and semantic routes."""

import asyncio
import copy
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from tests import test_state_machine as harness
from tests.test_semantic_parser import FakeClient, raw_operation

from keytao_bot.harness.conversation import ConversationAddress
from keytao_bot.harness.operation_request import OperationRequest, understand_message
from keytao_bot.harness.state import (
    DraftOperationCoordinator,
    MemoryConversationStateStore,
    PendingToolConfirm,
    create_pending_trusted_word_record,
    server_warning_pending_state,
)
from keytao_bot.skills import __name__ as _skills_pkg  # noqa: F401
from keytao_bot.utils import keytao_review


_DRAFT_TOOLS = harness._draft_tools


class CodeListReorderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.chat = harness.openai_chat_module
        self.commands = harness.chat_commands_module
        self.routing = harness.chat_routing_module
        self.author = ConversationAddress.group("qq", "code-list-reorder-group", "rea")
        self.other = ConversationAddress.group("qq", "code-list-reorder-group", "other-user")
        self.store = MemoryConversationStateStore()
        self.client = FakeClient()
        self.rows = [
            {"word": "零度天", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "一等天", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "二等天", "code": "jdtvo", "type": "Phrase", "weight": 100},
        ]
        self.candidates = {
            "零度天": ["jdt", "jdtv", "jdtvo", "jdtvoi"],
            "一等天": ["jdt", "jdtv", "jdtvo", "jdtvoi"],
            "二等天": ["jdt", "jdtv", "jdtvo", "jdtvoi"],
        }
        self.draft_items = []
        self.draft_version = 3
        self.calls = []
        self.writes = []
        self.ranking_override = None
        patches = (
            patch.dict(os.environ, {
                "KEYTAO_SEMANTIC_ROUTE_OPS": "reorder,direct_exec",
                "KEYTAO_SEMANTIC_SHADOW": "0",
            }),
            patch.object(self.chat, "AsyncOpenAI", return_value=self.client),
            patch.object(self.chat, "WORD_QUERY_INTENT_MODEL", "offline-model"),
            patch.object(self.chat, "conversation_state_store", self.store),
            patch.object(self.commands, "conversation_state_store", self.store),
            patch.object(self.chat, "draft_operation_coordinator", DraftOperationCoordinator()),
            patch.object(self.commands, "draft_operation_coordinator", DraftOperationCoordinator()),
            patch.object(self.chat, "call_tool_function", side_effect=self.call),
            patch.object(self.commands, "call_tool_function", side_effect=self.call),
            patch.object(self.chat, "remember_conversation"),
            patch.object(self.chat, "_finish_ai_chat_response", new_callable=AsyncMock),
        )
        for context in patches:
            context.start()
            self.addCleanup(context.stop)

    async def asyncTearDown(self):
        tasks = tuple(self.chat._semantic_shadow_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.chat._semantic_shadow_tasks.clear()

    async def _lookup_words_raw(self, words):
        return {
            "success": True,
            "results": [
                {"word": word, "phrases": [dict(row) for row in self.rows if row["word"] == word]}
                for word in words
            ],
        }

    async def _lookup_codes_raw(self, codes):
        return {
            "success": True,
            "results": [
                {
                    "success": True,
                    "code": code,
                    "phrases": [dict(row) for row in self.rows if row["code"] == code],
                }
                for code in codes
            ],
        }

    async def _lookup_code_prefix(self, code):
        rows = [dict(r) for r in self.rows if r["code"].startswith(code)]
        return rows, len(rows)

    async def _fetch_encode_candidates(self, word, requested_code=None):
        codes = list(self.candidates.get(word, []))
        return {"success": bool(codes), "word": word, "candidateCodes": codes}

    async def _list_draft_items(self, platform, platform_id, **_kwargs):
        return {
            "success": True,
            "batchId": "code-list-batch" if self.draft_items else "",
            "contentVersion": self.draft_version if self.draft_items else 0,
            "items": copy.deepcopy(self.draft_items),
        }

    async def _strict_batch_add(self, platform, platform_id, items, **kwargs):
        if kwargs.get("confirmed"):
            self.writes.append(copy.deepcopy(items))
            return {
                "success": True,
                "batchId": "code-list-batch",
                "batchUrl": "https://offline.invalid/draft/code-list-batch",
                "contentVersion": self.draft_version + 1,
                "successCount": len(items),
                "failedCount": 0,
            }
        return {
            "success": False,
            "requiresConfirmation": True,
            "batchId": "code-list-batch",
            "batchUrl": "https://offline.invalid/draft/code-list-batch",
            "contentVersion": self.draft_version if self.draft_items else 0,
            "warningDigest": "a" * 64,
            "warnings": [],
            "failedCount": 0,
            "skippedCount": 0,
        }

    async def call(self, name, args, platform, user_id, **kwargs):
        self.calls.append((name, copy.deepcopy(args)))
        if name == "keytao_lookup_by_codes_batch":
            data = await self._lookup_codes_raw(args["codes"])
        elif name == "keytao_lookup_by_code":
            code = args["code"]
            data = {
                "success": True,
                "code": code,
                "phrases": [dict(row) for row in self.rows if row["code"] == code],
            }
        elif name == "keytao_lookup_by_words_batch":
            data = await self._lookup_words_raw(args["words"])
        elif name == "keytao_list_draft_items":
            data = await self._list_draft_items(platform, user_id)
        elif name == "keytao_encode":
            word = args["word"]
            codes = list(self.candidates.get(word, []))
            data = {"success": bool(codes), "word": word, "code": codes[0] if codes else "", "candidateCodes": codes}
        elif name == "keytao_shift_phrase_code":
            with (
                patch.object(_DRAFT_TOOLS, "_fetch_encode_candidates", side_effect=self._fetch_encode_candidates),
                patch.object(_DRAFT_TOOLS, "_lookup_words_raw", side_effect=self._lookup_words_raw),
                patch.object(_DRAFT_TOOLS, "_lookup_codes_raw", side_effect=self._lookup_codes_raw),
                patch.object(_DRAFT_TOOLS, "_lookup_code_prefix", side_effect=self._lookup_code_prefix),
                patch.object(_DRAFT_TOOLS, "keytao_list_draft_items", side_effect=self._list_draft_items),
                patch.object(_DRAFT_TOOLS, "_keytao_strict_batch_add_to_draft", side_effect=self._strict_batch_add),
            ):
                data = await _DRAFT_TOOLS.keytao_shift_phrase_code(platform, user_id, **args)
        else:
            raise AssertionError(f"Unexpected tool call: {name} {args!r}")
        return json.dumps(data, ensure_ascii=False)

    async def run_semantic_stage(self, message, raw_op):
        self.client.create.return_value.choices[0].message.content = json.dumps(
            raw_op, ensure_ascii=False,
        )
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            normalized_message_text=message, conv_key=self.author,
            space_key=self.author.space_key, owner_label="Rea",
        )
        handled = await self.chat._stage_understand_operation(ctx)
        return handled, ctx.response

    async def answer(self, message, actor=None):
        actor = actor or self.author
        return await self.commands.handle_pending_message_core(
            message, "qq", actor.actor_id, actor,
            space_key=actor.space_key, allow_intent_model=False,
        )

    def use_prefix_dictionary(self, *, ranked=True):
        self.rows = [
            {"word": word, "code": code, "type": "Phrase", "weight": 100}
            for word, code in (("按不", "xfbj"), ("暗部", "xfbjo"), ("安瓿", "xfbjoo"))
        ]
        self.candidates = {row["word"]: ["xfbj", "xfbjo", "xfbjoo"] for row in self.rows}
        self.page = MagicMock()
        self.page.json.return_value = {
            "phrases": [dict(row, id=i + 1) for i, row in enumerate(self.rows)],
            "pagination": {"page": 1, "pageSize": 6, "total": 3, "totalPages": 1},
        }
        self.get = AsyncMock(return_value=self.page)
        client = MagicMock(get=self.get)
        self.enterContext(patch("keytao_bot.utils.http_client.get_keytao_client", AsyncMock(return_value=client)))
        if ranked:
            self.enterContext(patch.object(keytao_review, "rank_code_chain_by_commonness", AsyncMock(
                return_value={"status": "reorder", "proposedOrder": [self.rows[1], self.rows[2], self.rows[0]]},
            )))

    async def test_partial_comparison_evidence_lists_all_matches_and_asks_for_an_order(self):
        self.use_prefix_dictionary(ranked=False)
        with patch.object(keytao_review, "compare_word_commonness", AsyncMock(return_value={
            "success": True, "verdict": "not_enough_evidence", "decisionReason": "local_signal_insufficient",
        })):
            handled, response = await self.run_semantic_stage(
                "那你重新排一下 xfbj 系列的这些词条的优先级",
                raw_operation(op="reorder", operands=[], codes=["xfbj"]),
            )
        self.assertTrue(handled)
        for code in ("xfbj", "xfbjo", "xfbjoo"):
            self.assertIn(code, response)
        self.assertIn("重新排序为", response)
        token = self.chat._current_turn_message.set("那你重新排一下 xfbj 系列的这些词条的优先级")
        try:
            self.assertEqual(self.chat._enforce_advertised_reply_contract(response, self.author), response)
        finally:
            self.chat._current_turn_message.reset(token)
        self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual(self.writes, [])

    async def test_series_reorder_previews_the_whole_verified_prefix(self):
        self.use_prefix_dictionary()
        handled, response = await self.run_semantic_stage(
            "那你重新排一下 xfbj 系列的这些词条的优先级",
            raw_operation(op="reorder", operands=[], codes=["xfbj"], code_scope="prefix"),
        )
        self.assertTrue(handled)
        self.assertIn("暗部：xfbjo / 100（词库）→ xfbj / 100", response)
        self.assertIn("安瓿", response)
        self.assertIn("按不", response)
        self.assertIn("回复「确认」执行", response)
        self.assertEqual(self.get.await_count, 1)
        self.assertEqual(self.get.await_args.kwargs["params"], {"code": "xfbj", "page": 1})
        self.assertEqual(self.writes, [])
        self.assertIsInstance(self.store.get_record(self.author).state, PendingToolConfirm)
        self.assertIsNone(await self.answer("确认", self.other))
        self.assertEqual(self.writes, [])
        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)

    async def test_explicit_order_allows_a_negative_character_in_a_dictionary_word(self):
        self.use_prefix_dictionary(ranked=False)
        words = ["暗部", "安瓿", "按不"]
        message = "重新排序为 " + " > ".join(words)
        for rejected in ("不要" + message, message + "，别排了", "重新排序为 暗部 > 不 > 按不", "重新排序为 暗部 > 不要排 > 按不"):
            self.assertIsNone(self.routing._parse_explicit_order_reorder_command(rejected))
        preview = await self.followup(
            message, "", [], raw_operation(op="reorder", operands=words, codes=[], relation="explicit_order"),
        )
        self.assertIn("回复「确认」执行", preview)
        self.assertIn("按不：xfbj / 100（词库）→ xfbjoo / 100", preview)
        self.assertEqual(self.writes, [])
        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)

    async def test_family_is_resolved_without_opt_in_but_respects_an_explicit_opt_out(self):
        self.use_prefix_dictionary()
        msg = "重排 xfbj 系列"
        with patch.dict(os.environ):
            os.environ.pop("KEYTAO_SEMANTIC_ROUTE_OPS", None)
            self.assertIn("reorder", self.chat.enabled_semantic_routes(msg))
            self.assertNotIn("direct_exec", self.chat.enabled_semantic_routes(msg))
            os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = ""
            self.assertFalse(self.chat.enabled_semantic_routes(msg))
            os.environ.pop("KEYTAO_SEMANTIC_ROUTE_OPS")
            os.environ["KEYTAO_SEMANTIC_SHADOW"] = "1"
            self.assertFalse(self.chat.enabled_semantic_routes(msg))

    async def followup(self, message, reply, history, model, *, mentioned=(), default_routes=False, early=False):
        self.client.create.return_value.choices[0].message.content = json.dumps(model, ensure_ascii=False)
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text=message, normalized_message_text=message, conv_key=self.author,
            space_key=self.author.space_key, owner_label="Rea",
            reply_reference=self.chat.ReplyReferenceInfo(
                is_reply=bool(reply), is_to_bot=bool(reply), text=reply, message_id="42",
                mentioned_user_ids=mentioned,
            ),
        )
        with patch.object(self.chat, "get_history", return_value=history), patch.dict(
            os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": "query,reorder,delete,chat,direct_exec"},
        ):
            if default_routes:
                os.environ.pop("KEYTAO_SEMANTIC_ROUTE_OPS")
            if early:
                self.assertTrue(await self.chat._stage_understand_operation_early(ctx), message)
                return ctx.response
            for stage in self.chat.STAGES[self.chat.STAGES.index(self.chat._stage_understand_operation_early):]:
                if await stage(ctx):
                    break
        return ctx.response

    def use_recode_dictionary(self):
        self.rows = [
            {"word": word, "code": code, "type": "Phrase", "weight": 100}
            for word, code in (("践行", "jmxgo"), ("减刑", "jmxgov"), ("饯行", "jmxg"))
        ]
        self.candidates = {
            "践行": ["jmxg", "jmxgo"], "减刑": ["jmxg", "jmxgo", "jmxgov"],
            "饯行": ["jmxg", "jmxgo", "jmxgu"],
        }

    async def recode_turn(self, message="“践行”的编码改为jmxg，“减刑”的编码改为jmxgo，“饯行”顺延"):
        return await self.followup(message, "", [], raw_operation(
            op="recode", operands=["践行"], codes=["jmxg"],
        ), default_routes=True, early=True)

    async def test_recode_with_named_shift_keeps_every_assignment_despite_partial_model(self):
        self.use_recode_dictionary()
        preview = await self.recode_turn()
        for change in ("践行：jmxgo / 100（词库）→ jmxg", "减刑：jmxgov / 100（词库）→ jmxgo",
                       "饯行：jmxg / 100（词库）→ jmxgu", "回复「确认」执行"):
            self.assertIn(change, preview)
        self.assertNotIn("手动排序", preview)
        self.assertIsNone(await self.answer("确认", self.other))
        self.assertEqual(self.writes, [])
        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)
        self.assertCountEqual([(i["action"], i["word"], i["code"]) for i in self.writes[0]], [
            ("Delete", "践行", "jmxgo"), ("Delete", "减刑", "jmxgov"), ("Delete", "饯行", "jmxg"),
            ("Create", "践行", "jmxg"), ("Create", "减刑", "jmxgo"), ("Create", "饯行", "jmxgu"),
        ])

    async def test_revise_same_recode_card_with_full_request_or_just_the_occupant(self):
        self.use_recode_dictionary()
        for amendment in ("把减刑调到 jmxgo，践行改成 jmxg，顺延饯行", "饯行顺延"):
            with self.subTest(amendment=amendment):
                first = await self.recode_turn("“践行”的编码改为jmxg，“减刑”的编码改为jmxgo")
                self.assertIn("减刑：jmxgov", first)
                self.assertIn("重码", first)
                original = self.store.get_record(self.author)
                preview = await self.recode_turn(amendment)
                self.assertIn("饯行：jmxg / 100（词库）→ jmxgu", preview)
                self.assertIn("减刑：jmxgov / 100（词库）→ jmxgo", preview)
                self.assertNotEqual(self.store.get_record(self.author).nonce, original.nonce)
                self.assertEqual(self.writes, [])
                await self.answer("确认")
                self.assertEqual([len(rows) for rows in self.writes], [6])
                self.writes.clear()
                self.store.delete(self.author)

    async def test_spoken_recode_plan_grounds_each_model_pair_and_shift_in_its_own_clause(self):
        self.use_recode_dictionary()
        message = "jmxg 留给「践行」，减刑就用 jmxgo，饯行往后挪一位"
        model = raw_operation(op="recode", operands=["践行", "减刑"], codes=["jmxg", "jmxgo"], shifted_words=["饯行"])
        for changes in ({"operands": ["减刑", "践行"]}, {"codes": ["jmxgo", "jmxg"]},
                        {"shifted_words": []}, {"operands": ["践行"], "codes": ["jmxg"]},
                        {"frame": "reported"}, {"submit_after": True}):
            with self.subTest(changes=changes):
                response = await self.followup(message, "", [], {**model, **changes}, default_routes=True, early=True)
                self.assertIn("未写入", response)
                self.assertIsNone(self.store.get_record(self.author))
        self.client.create.reset_mock()
        preview = await self.followup(message, "", [], model, default_routes=True, early=True)
        self.assertIn("减刑：jmxgov / 100（词库）→ jmxgo", preview)
        self.assertIn("饯行：jmxg / 100（词库）→ jmxgu", preview)
        self.assertEqual(self.client.create.await_count, 1)
        self.assertEqual(self.writes, [])

    async def test_recode_keeps_literal_word_boundaries_and_replaces_only_receipt_pointer(self):
        self.use_recode_dictionary()
        self.rows.extend([
            {"word": "再见", "code": "zjv", "type": "Phrase", "weight": 108},
            {"word": "见", "code": "zji", "type": "Phrase", "weight": 100},
        ])
        self.candidates.update({"再见": ["zj", "zjv"], "见": ["zj", "zji"]})
        self.store.set(self.author, PendingToolConfirm("keytao_submit_batch", {"_recent_own_write": True}))
        response = await self.recode_turn("再见改为zj，践行改为jmxg，减刑改为jmxgo，饯行顺延")
        self.assertIn("再见：zjv / 108（词库）→ zj / 108", response)
        self.assertNotIn("见：zji", response)
        self.assertEqual(self.writes, [])

    async def test_two_code_first_clauses_and_no_displacement_are_one_card(self):
        self.use_recode_dictionary()
        model = raw_operation(op="recode", operands=["践行", "减刑"], codes=["jmxg", "jmxgo"], shifted_words=[])
        response = await self.followup("jmxg 留给「践行」，jmxgo 留给「减刑」", "", [], model,
                                       default_routes=True, early=True)
        self.assertIn("减刑：jmxgov", response)
        self.assertIn("重码", response)
        self.assertEqual(self.writes, [])

    async def test_shift_can_use_a_vacated_slot_and_never_moves_an_unmentioned_entry(self):
        self.use_recode_dictionary()
        self.rows[0]["code"] = "jmxgu"
        self.candidates["践行"] = ["jmxg", "jmxgu"]
        self.rows.append({"word": "余词", "code": "jmxgi", "type": "Phrase", "weight": 100})
        self.candidates["饯行"] = ["jmxg", "jmxgi", "jmxgo", "jmxgu"]
        preview = await self.recode_turn("饯行顺延，减刑改用jmxgo，践行就用jmxg")
        self.assertIn("饯行：jmxg / 100（词库）→ jmxgu", preview)
        await self.answer("确认")
        self.assertEqual([len(rows) for rows in self.writes], [6])
        self.assertNotIn("余词", [row["word"] for row in self.writes[0]])

    async def test_recode_rechecks_live_rows_candidates_gaps_and_draft_at_confirmation(self):
        for change in ("weight", "occupant", "candidate", "gap", "draft"):
            with self.subTest(change=change):
                self.use_recode_dictionary()
                self.draft_items.clear()
                self.assertIn("回复「确认」执行", await self.recode_turn())
                if change == "weight":
                    self.rows[1]["weight"] += 1
                elif change == "occupant":
                    self.rows.append(dict(self.rows[0], word="别词", code="jmxgu"))
                elif change == "candidate":
                    self.candidates["饯行"].remove("jmxgu")
                elif change == "gap":
                    self.rows.append(dict(self.rows[0], word="长码词", code="jmxgova"))
                else:
                    self.draft_items.append(dict(self.rows[0], action="Create", id=7, word="别词", code="abcd"))
                await self.answer("确认")
                self.assertEqual(self.writes, [])
                self.store.delete(self.author)

    async def test_recode_refuses_partial_requests_including_ambiguous_sources_and_negation(self):
        self.use_recode_dictionary()
        self.candidates["饯行"] = ["jmxg", "jmxgu"]
        for message in (
            "践行改为jmxg，饯行顺延",
            "践行改为jmxg，减刑改为jmxgo，顺延其他词",
            "践行改为jmxg，减刑改为jmxg，饯行顺延",
            "践行改为jmxg，践行改为jmxgo，饯行顺延",
            "践行改为jmxg，减刑改为jmxgo，饯行顺延，另删一个词",
            "践行改为jmxg，减刑改为jmxgo，饯行不要顺延",
            "践行改为jmxg，减刑改为jmxgo，饯行顺延？",
            "他说践行改为jmxg，减刑改为jmxgo，饯行顺延",
        ):
            with self.subTest(message=message):
                response = await self.recode_turn(message)
                self.assertNotIn("回复「确认」执行", response)
                self.assertIsNone(self.store.get_record(self.author))
        self.rows.append(dict(self.rows[1], code="jmxgua"))
        self.assertNotIn("回复「确认」执行", await self.recode_turn())
        self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual(self.writes, [])

    async def test_legacy_recode_ticket_can_be_extended_only_with_matching_targets(self):
        self.use_recode_dictionary()
        items = [
            {"action": action, "word": word, "type": "Phrase", "code": code}
            for word, old, target in (("践行", "jmxgo", "jmxg"), ("减刑", "jmxgov", "jmxgo"))
            for action, code in (("Delete", old), ("Create", target))
        ]
        state = server_warning_pending_state(PendingToolConfirm("keytao_batch_add_to_draft", {"items": items}),
                                             {"batchId": "old", "contentVersion": 0, "warningDigest": "e" * 64})
        self.store.set(self.author, state)
        self.store.set(self.other, copy.deepcopy(state))
        original, other = self.store.get_record(self.author), self.store.get_record(self.other)
        await self.recode_turn("践行改为jmxg，减刑改为jmxgu，饯行顺延")
        self.assertIs(self.store.get_record(self.author), original)
        await self.followup("饯行顺延", "不匹配的旧卡", [], {}, default_routes=True, early=True)
        self.assertIs(self.store.get_record(self.author), original)
        preview = await self.recode_turn()
        self.assertIn("减刑：jmxgov", preview)
        self.assertIsNot(self.store.get_record(self.author), original)
        self.assertIs(self.store.get_record(self.other), other)
        self.assertEqual(self.writes, [])

    async def test_pending_recode_amendment_cannot_overwrite_a_new_or_executing_card(self):
        self.use_recode_dictionary()
        for action in ("replace", "execute"):
            with self.subTest(action=action):
                await self.recode_turn("践行改为jmxg，减刑改为jmxgo")
                previous = self.store.get_record(self.author)
                strict = self._strict_batch_add

                async def racing_preview(*args, **kwargs):
                    if action == "replace":
                        self.store.set(self.author, PendingToolConfirm("keytao_submit_batch", {}))
                    else:
                        self.assertTrue(self.store.begin_execution(previous))
                    return await strict(*args, **kwargs)

                with patch.object(self, "_strict_batch_add", side_effect=racing_preview):
                    self.assertIn("已变化", await self.recode_turn("饯行顺延"))
                record = self.store.get_record(self.author)
                if action == "replace":
                    self.assertEqual(record.state.function_name, "keytao_submit_batch")
                else:
                    self.assertIs(record, previous)
                    self.assertTrue(record.execution_id)
                self.assertEqual(self.writes, [])
                self.store.delete(self.author)

    async def test_multiple_shifts_reserve_all_explicit_targets_even_when_interleaved(self):
        self.use_recode_dictionary()
        self.rows.extend([
            {"word": "零度天", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "一等天", "code": "jdtv", "type": "Phrase", "weight": 100},
        ])
        self.candidates.update({"零度天": ["jdt", "jdtv"], "一等天": ["jdt", "jdtv"]})
        preview = await self.recode_turn("饯行顺延，减刑改用jmxgo，一等天改为jdt，践行就用jmxg，顺延零度天")
        self.assertIn("零度天：jdt / 100（词库）→ jdtv", preview)
        self.assertIn("饯行：jmxg / 100（词库）→ jmxgu", preview)
        self.assertEqual(self.writes, [])
        await self.answer("确认")
        self.assertEqual([len(rows) for rows in self.writes], [10])

    async def test_incomplete_code_lookup_cannot_be_treated_as_a_free_destination(self):
        self.use_recode_dictionary()
        real_lookup = self._lookup_codes_raw

        async def failed_lookup(codes):
            data = await real_lookup(codes)
            for row in data["results"]:
                if row["code"] == "jmxgu":
                    row["success"] = False
            return data

        with patch.object(self, "_lookup_codes_raw", side_effect=failed_lookup):
            preview = await self.recode_turn()
        self.assertNotIn("回复「确认」执行", preview)
        self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual(self.writes, [])

    async def test_compact_and_parallel_target_lists_require_complete_pairs(self):
        self.use_recode_dictionary()
        for message in (
            "把践行和减刑分别改为 jmxg 和 jmxgo，饯行顺延",
            "改码：践行 jmxg、减刑 jmxgo，饯行顺延",
            "践行改到jmxg 减刑改为jmxgo 饯行顺延",
        ):
            with self.subTest(message=message):
                preview = await self.recode_turn(message)
                self.assertIn("减刑：jmxgov / 100（词库）→ jmxgo", preview)
                self.assertIn("饯行：jmxg / 100（词库）→ jmxgu", preview)
                self.store.delete(self.author)
        await self.recode_turn("把践行和减刑分别改为 jmxg，饯行顺延")
        self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual(self.writes, [])

    async def test_ambiguous_bare_prefix_cannot_silently_shorten_a_word(self):
        self.use_recode_dictionary()
        self.rows.extend([
            {"word": "将军令", "code": "jlov", "type": "Phrase", "weight": 100},
            {"word": "军令", "code": "jliu", "type": "Phrase", "weight": 100},
        ])
        self.candidates.update({"将军令": ["jl", "jlov"], "军令": ["jl", "jliu"]})
        response = await self.recode_turn("将军令改为jl，践行改为jmxg，减刑改为jmxgo，饯行顺延")
        self.assertNotIn("军令：jliu", response)
        self.assertIsNone(self.store.get_record(self.author))
        quoted = await self.recode_turn("「将军令」改为jl，践行改为jmxg，减刑改为jmxgo，饯行顺延")
        self.assertIn("将军令：jlov", quoted)
        self.assertEqual(self.writes, [])

    async def test_old_card_amendment_rejects_a_changed_source(self):
        self.use_recode_dictionary()
        await self.recode_turn("践行改为jmxg，减刑改为jmxgo")
        original = self.store.get_record(self.author)
        self.rows[1]["code"] = "jmxgoi"
        self.candidates["减刑"].append("jmxgoi")
        response = await self.recode_turn("饯行顺延")
        self.assertNotIn("回复「确认」执行", response)
        self.assertIs(self.store.get_record(self.author), original)
        self.assertEqual(self.writes, [])

    async def test_incomplete_server_preview_cannot_mint_a_complete_card(self):
        self.use_recode_dictionary()
        strict = self._strict_batch_add
        for defect in ("partial", "skipped", "failed"):
            with self.subTest(defect=defect):
                async def preview(platform, user_id, items, **kwargs):
                    reply = await strict(platform, user_id, items, **kwargs)
                    if defect == "partial":
                        reply["effectiveItems"] = items[:-1]
                    else:
                        reply[defect + "Count"] = 1
                    return reply

                with patch.object(self, "_strict_batch_add", side_effect=preview):
                    self.assertNotIn("回复「确认」执行", await self.recode_turn())
                self.assertIsNone(self.store.get_record(self.author))
                self.assertEqual(self.writes, [])

    async def family_receipt(self):
        self.use_prefix_dictionary(ranked=False)
        message = "那你重新排一下 xfbj 系列的这些词条的优先级"
        with patch.object(keytao_review, "compare_word_commonness", AsyncMock(return_value={
            "success": True, "verdict": "not_enough_evidence", "decisionReason": "local_signal_insufficient",
        })):
            reply = await self.followup(message, "", [], raw_operation(
                op="reorder", operands=[], codes=["xfbj"], code_scope="prefix",
            ))
        self.assertIn("范围内共 3 条", reply)
        self.calls.clear()
        return reply, [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]

    async def test_quoted_order_and_deletion_are_one_confirmed_batch(self):
        reply, history = await self.family_receipt()
        message = "暗部 > 安瓿 删除 按不吧"
        preview = await self.followup(message, reply, history, raw_operation(
            op="delete", operands=["按不"], codes=[],
        ))
        token = self.chat._current_turn_message.set(message)
        try:
            self.assertEqual(self.chat._enforce_advertised_reply_contract(preview, self.author), preview)
        finally:
            self.chat._current_turn_message.reset(token)
        self.assertIn("删除「按不」", preview)
        self.assertIn("暗部：xfbjo / 100（词库）→ xfbj / 100", preview)
        self.assertIn("安瓿：xfbjoo / 100（词库）→ xfbjo / 100", preview)
        self.assertIn("回复「确认」执行", preview)
        self.assertIsNone(await self.answer("确认", self.other))
        self.assertEqual(self.writes, [])
        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)
        self.assertCountEqual([(i["action"], i["word"], i["code"]) for i in self.writes[0]], [
            ("Delete", "按不", "xfbj"), ("Delete", "暗部", "xfbjo"), ("Delete", "安瓿", "xfbjoo"),
            ("Create", "暗部", "xfbj"), ("Create", "安瓿", "xfbjo"),
        ])

    async def test_explicit_order_stays_complete_when_the_model_cannot_express_both_clauses(self):
        self.store.set(self.author, create_pending_trusted_word_record("按不", "xfbj", "Phrase"))
        reply, history = await self.family_receipt()
        preview = await self.followup("暗部 > 安瓿 删除 按不吧", reply, history, raw_operation(
            op="other", operands=[], codes=[], frame="none", confidence="low",
        ))
        self.assertIn("删除「按不」", preview)
        self.assertIn("回复「确认」执行", preview)
        self.assertEqual(self.writes, [])

    async def test_spoken_order_uses_the_model_but_requires_an_explicit_deletion_target(self):
        reply, history = await self.family_receipt()
        model = raw_operation(
            op="reorder", relation="explicit_order", operands=["暗部", "安瓿"], codes=[], removed_words=["按不"],
        )
        for text in (
            "别删除按不，安瓿排在暗部后面", "删除暗部，安瓿排在按不后面", "安瓿排在暗部后面，按不先留着",
            "删除按不，安瓿排在暗部后面再添加甲词", "删除按不，安瓿排在暗部后面并清空草稿",
            "删除按不，安瓿瓶排在暗部后面", "删除按不，安瓿排在暗部前面",
        ):
            with self.subTest(text=text):
                result = await self.followup(text, reply, history, model)
                self.assertIn("未写入", result)
                self.assertIsNone(self.store.get_record(self.author))
                self.assertEqual(self.calls, [])
        preview = await self.followup("把按不删掉，安瓿就放在暗部后面吧", reply, history, model)
        self.assertIn("删除「按不」", preview)
        self.assertIn("暗部：xfbjo / 100（词库）→ xfbj / 100", preview)
        self.assertIn("安瓿：xfbjoo / 100（词库）→ xfbjo / 100", preview)
        self.assertEqual(self.writes, [])

    async def test_edit_steps_compose_and_keep_unmentioned_words(self):
        reply, history = await self.family_receipt()
        message = "把安瓿提到最前面，按不这条麻烦删掉，其他照旧"
        model = raw_operation(op="reorder", operands=[], codes=[], edits=[
            {"action": "first", "refs": ["安瓿"], "text": "把安瓿提到最前面"},
            {"action": "remove", "refs": ["按不"], "text": "按不这条麻烦删掉"},
        ])
        preview = await self.followup(message, reply, history, model)
        self.assertIn("安瓿：xfbjoo / 100（词库）→ xfbj / 100", preview)
        self.assertIn("删除「按不」", preview)
        self.assertIn("回复「确认」执行", preview)
        self.assertEqual(self.writes, [])
        await self.answer("确认")
        self.assertEqual(len(self.writes), 1)
        self.assertCountEqual([(i["action"], i["word"], i["code"]) for i in self.writes[0]], [
            ("Delete", "按不", "xfbj"), ("Delete", "安瓿", "xfbjoo"), ("Create", "安瓿", "xfbj"),
        ])

    async def test_position_edits_use_original_indices_and_preserve_all_other_members(self):
        reply, history = await self.family_receipt()
        for text, steps, expected in (
            ("第二个跟最后一个换个位置", [("swap", ["第二个", "最后一个"])], ["按不", "安瓿", "暗部"]),
            ("暗部往后放，排到最后", [("last", ["暗部"])], ["按不", "安瓿", "暗部"]),
            ("安瓿紧挨着按不后边", [("after", ["安瓿", "按不"])], ["按不", "安瓿", "暗部"]),
            ("让安瓿跑到暗部前边", [("before", ["安瓿", "暗部"])], ["按不", "安瓿", "暗部"]),
            ("在暗部前面放安瓿", [("before", ["安瓿", "暗部"])], ["按不", "安瓿", "暗部"]),
            ("把安瓿放在第一位", [("first", ["安瓿"])], ["安瓿", "按不", "暗部"]),
            ("先把第三条挪到开头，再把第一条移到末尾", [
                ("first", ["第三条"]), ("last", ["第一条"]),
            ], ["安瓿", "暗部", "按不"]),
        ):
            with self.subTest(text=text):
                self.store.delete(self.author)
                clauses = text.split("，") if len(steps) > 1 else [text]
                preview = await self.followup(text, "", history, raw_operation(
                    op="reorder", operands=[], codes=[], edits=[
                        {"action": action, "refs": refs, "text": clause}
                        for (action, refs), clause in zip(steps, clauses)
                    ],
                ))
                self.assertIn(" > ".join(expected), preview)
                self.assertIn("回复「确认」执行", preview)
                self.assertIn("members", self.client.create.await_args.kwargs["messages"][-1]["content"])
                self.assertEqual(self.writes, [])
        await self.answer("确认")
        self.assertEqual(len(self.writes), 1)
        self.assertCountEqual([(i["action"], i["word"], i["code"]) for i in self.writes[0]], [
            ("Delete", "按不", "xfbj"), ("Delete", "安瓿", "xfbjoo"),
            ("Create", "安瓿", "xfbj"), ("Create", "按不", "xfbjoo"),
        ])

    async def test_public_prefix_lookup_supports_implicit_followup_without_route_override(self):
        self.use_prefix_dictionary()
        message = "列出 xfbj 系列"
        reply = await self.followup(message, "", [], raw_operation(
            op="query", frame="none", operands=[], codes=["xfbj"], code_scope="prefix",
        ), default_routes=True)
        history = [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        self.client.create.reset_mock()
        preview = await self.followup("最后一条置顶", "", history, raw_operation(
            op="reorder", operands=[], codes=[], edits=[
                {"action": "first", "refs": ["最后一条"], "text": "最后一条置顶"},
            ],
        ), default_routes=True)
        self.assertIn("安瓿 > 按不 > 暗部", preview)
        self.assertEqual(self.client.create.await_count, 1)
        self.assertEqual(self.writes, [])
        self.page.json.return_value["phrases"][2]["weight"] = 110
        await self.answer("确认")
        self.assertEqual(self.writes, [])

    async def test_unsupported_or_contradictory_edits_never_create_partial_tickets(self):
        reply, history = await self.family_receipt()
        front = {"action": "first", "refs": ["安瓿"], "text": "安瓿置顶"}
        for clause, action, refs in (
            ("按不留着", "remove", ["按不"]),
            ("别删按不", "remove", ["按不"]),
            ("按不先别删了", "remove", ["按不"]),
            ("删掉按不然", "remove", ["按不"]),
            ("删除按不词", "remove", ["按不"]),
            ("删倒数第二条", "remove", ["第二条"]),
            ("删除第二条", "remove", ["第一条"]),
            ("删除按不和新词", "remove", ["按不"]),
            ("删掉按不顺带提交", "remove", ["按不"]),
            ("安瓿放最后", "last", ["安瓿"]),
            ("暗部放第一", "first", ["暗部"]),
            ("暗部放到按不后面", "before", ["暗部", "按不"]),
            ("暗部放在安瓿前面", "before", ["暗部", "安瓿"]),
            ("按不和新词垫底", "last", ["按不"]),
            ("暗部瓶放到末尾", "last", ["暗部"]),
            ("在暗部后面放按不", "after", ["暗部", "按不"]),
            ("按不最后", "first", ["按不"]),
            ("暗部也置顶", "last", ["暗部"]),
            ("按不很少用", "last", ["按不"]),
            ("暗部和按不对调", "swap", ["暗部", "暗部"]),
            ("删除第九个", "remove", ["第九个"]),
            ("删掉按不", "remove", ["按不", 42]),
            ("清空草稿", "clear", ["暗部"]),
        ):
            with self.subTest(clause=clause):
                self.store.delete(self.author)
                preview = await self.followup("安瓿置顶，" + clause, reply, history, raw_operation(
                    op="reorder", operands=[], codes=[], edits=[
                        front, {"action": action, "refs": refs, "text": clause},
                    ],
                ))
                self.assertIn("未写入", preview)
                self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual(self.writes, [])

    async def test_one_turn_scope_and_edits_fetch_the_list_instead_of_guessing_its_contents(self):
        self.use_prefix_dictionary()
        message = "xfbj 系列，安瓿置顶，删掉按不"
        model = raw_operation(op="reorder", operands=[], codes=["xfbj"], code_scope="prefix",
                              scope_text="xfbj 系列", edits=[
            {"action": "first", "refs": ["安瓿"], "text": "安瓿置顶"},
            {"action": "remove", "refs": ["按不"], "text": "删掉按不"},
        ])
        for invalid in (
            {"codes": ["jdt"]}, {"scope_text": "xfbj"}, {"code_scope": "extensions"},
            {"submit_after": True}, {"confidence": "low"},
        ):
            with self.subTest(invalid=invalid):
                reply = await self.followup(message, "", [], {**model, **invalid}, default_routes=True)
                self.assertIn("未写入", reply)
                self.assertIsNone(self.store.get_record(self.author))
        self.get.assert_not_awaited()
        self.client.create.reset_mock()
        preview = await self.followup(message, "", [], model, default_routes=True)
        self.assertIn("安瓿：xfbjoo / 100（词库）→ xfbj / 100", preview)
        self.assertIn("删除「按不」", preview)
        self.assertIn("暗部", preview)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.client.create.await_count, 1)
        self.assertIn("edits", self.client.create.await_args.kwargs["messages"][0]["content"])
        await self.answer("确认")
        self.assertEqual(len(self.writes), 1)

    async def test_compound_request_never_falls_through_to_a_single_model_operation(self):
        reply, history = await self.family_receipt()
        single = self.enterContext(patch.object(self.commands, "execute_model_command_direct",
                                                new=AsyncMock(return_value="unexpected isolated operation")))
        for model in (
            raw_operation(op="delete", operands=["按不"], codes=[]),
            raw_operation(op="other", operands=[], codes=[], confidence="low", frame="none"),
            raw_operation(op="reorder", operands=["安瓿"], codes=[]),
            raw_operation(op="reorder", operands=[], codes=[], edits=[
                {"action": "first", "refs": ["安瓿"], "text": "安瓿置顶"},
            ]),
        ):
            for quote in (reply, ""):
                with self.subTest(op=model["op"], quoted=bool(quote)):
                    self.store.delete(self.author)
                    result = await self.followup("安瓿置顶，删掉按不", quote, history, model)
                    self.assertIn("未写入", result)
                    self.assertIsNone(self.store.get_record(self.author))
        single.assert_not_awaited()
        self.assertEqual(self.writes, [])
        self.assertEqual(self.calls, [])

    async def test_final_position_and_source_reference_are_different(self):
        reply, history = await self.family_receipt()
        for text, refs, expected in (
            ("我习惯让安瓿占第二位", ["安瓿", "第二位"], "按不 > 安瓿 > 暗部"),
            ("第三条给我挪去第1个", ["第三条", "第1个"], "安瓿 > 按不 > 暗部"),
            ("第二个词放最后一位", ["第二个", "最后一位"], "按不 > 安瓿 > 暗部"),
        ):
            with self.subTest(text=text):
                self.store.delete(self.author)
                preview = await self.followup(text, reply, history, raw_operation(
                    op="reorder", operands=[], codes=[], edits=[
                        {"action": "at", "refs": refs, "text": text},
                    ],
                ))
                self.assertIn(expected, preview)
                self.assertEqual(self.writes, [])

    async def test_single_delete_prediction_cannot_write_part_of_a_family_instruction(self):
        reply, history = await self.family_receipt()
        async def call(name, args, platform, user_id, **kwargs):
            if name == "keytao_lookup_by_word":
                return json.dumps({"success": True, "word": "安瓿", "phrases": [self.rows[2]]})
            if name == "keytao_batch_add_to_draft":
                return json.dumps(await self._strict_batch_add(platform, user_id, **args))
            if name == "keytao_get_batch_preview":
                return json.dumps({"success": False})
            return await self.call(name, args, platform, user_id, **kwargs)

        self.commands.call_tool_function.side_effect = call
        self.chat.call_tool_function.side_effect = call
        for text in ("暗部置顶，删掉安瓿", "按不和暗部对调，删掉安瓿", "安瓿删掉，暗部垫底",
                     "让暗部坐头把交椅，删掉安瓿", "删掉安瓿，剩下的倒过来", "暗部挪到第1位，删掉安瓿",
                     "删掉安瓿，暗部先于按不", "暗部紧跟按不，删掉安瓿", "删掉安瓿，暗部占第1位",
                     "暗部置顶，安瓿拿掉", "暗部置顶，剔除安瓿", "暗部挪到第1位，去除安瓿",
                     "暗部置顶，安瓿清掉", "暗部置顶，安瓿先留着", "把暗部放到第一，安瓿不要了"):
            for quote in (reply, ""):
                with self.subTest(text=text, quoted=bool(quote)):
                    self.store.delete(self.author)
                    self.writes.clear()
                    result = await self.followup(text, quote, history, raw_operation(
                        op="delete", operands=["安瓿"], codes=[],
                    ))
                    self.assertEqual(self.writes, [])
                    self.assertIsNone(self.store.get_record(self.author))
                    self.assertIn("未写入", result)

    async def test_unbound_or_partial_family_edit_does_not_take_another_route(self):
        reply, history = await self.family_receipt()
        single = self.enterContext(patch.object(self.commands, "execute_model_command_direct",
                                                new=AsyncMock(return_value="unexpected isolated operation")))
        for quote, context, mentioned in (
            (reply, [], ()), (reply, history, ("someone-else",)), (reply + "伪造", history, ()),
        ):
            with self.subTest(quote=quote, mentioned=mentioned):
                for text in ("暗部挪到第1位，删掉安瓿", "暗部先于按不，安瓿拿掉"):
                    result = await self.followup(text, quote, context, raw_operation(
                        op="delete", operands=["安瓿"], codes=[],
                    ), mentioned=mentioned)
                    self.assertIn("未写入", result)
                    self.assertIsNone(self.store.get_record(self.author))
        single.assert_not_awaited()
        for text in ("xfbj 系列，暗部挪到第1位，删掉安瓿", "xfbj 系列，暗部置顶，安瓿拿掉"):
            result = await self.followup(text, "", [], raw_operation(
                op="reorder", operands=[], codes=["xfbj"], code_scope="prefix",
            ))
            self.assertIn("未写入", result)
        self.assertEqual(self.writes, [])
        self.assertIsNone(self.store.get_record(self.author))

    async def test_position_after_removal_counts_remaining_slots_only(self):
        reply, history = await self.family_receipt()
        for clause in ("暗部排在第二位", "暗部排在倒数第一位"):
            with self.subTest(clause=clause):
                self.store.delete(self.author)
                preview = await self.followup("删掉按不，" + clause, reply, history, raw_operation(
                    op="reorder", operands=[], codes=[], edits=[
                        {"action": "remove", "refs": ["按不"], "text": "删掉按不"},
                        {"action": "at", "refs": ["暗部", clause[4:]], "text": clause},
                    ],
                ))
                self.assertIn("安瓿：xfbjoo / 100（词库）→ xfbj / 100", preview)
                self.assertIn("删除「按不」", preview)
                self.assertEqual(self.writes, [])

    async def test_explicit_order_can_precede_or_follow_a_complete_removal(self):
        reply, history = await self.family_receipt()
        model = raw_operation(op="reorder", relation="explicit_order", operands=["暗部", "安瓿"],
                              codes=[], removed_words=["按不"])
        for text in (
            "暗部 > 安瓿，按不删掉吧", "把按不删掉，暗部 > 安瓿", "暗部 > 安瓿，麻烦删掉按不",
            "按不这条请删除。暗部 > 安瓿", "请把按不删掉，暗部优先于安瓿",
        ):
            with self.subTest(text=text):
                self.store.delete(self.author)
                result = await self.followup(text, reply, history, model)
                self.assertIn("删除「按不」", result)
                self.assertIn("暗部：xfbjo / 100（词库）→ xfbj / 100", result)
                self.assertIn("回复「确认」执行", result)
                self.assertEqual(self.writes, [])

    async def test_unfamiliar_position_cue_is_grounded_and_cannot_authorize_removal(self):
        reply, history = await self.family_receipt()
        for text, cue, action, ref in (
            ("请让「安瓿」坐头把交椅", "坐头把交椅", "first", "安瓿"),
            ("麻烦让第一条替大家收个尾", "替大家收个尾", "last", "第一条"),
        ):
            with self.subTest(text=text):
                self.store.delete(self.author)
                result = await self.followup(text, reply, history, raw_operation(
                    op="reorder", operands=[], codes=[], edits=[
                        {"action": action, "refs": [ref], "text": text, "cue": cue},
                    ],
                ))
                self.assertIn("回复「确认」执行", result)
                self.assertIn("安瓿 > 按不 > 暗部" if action == "first" else "暗部 > 安瓿 > 按不", result)
                self.assertEqual(self.writes, [])
        for phrase in ("不要置顶", "往末尾挪", "删掉", "提到前面并提交", "替换成新词", "放最后", "坐头把交椅吗"):
            text = "请让「安瓿」" + phrase
            with self.subTest(phrase=phrase):
                self.store.delete(self.author)
                result = await self.followup(text, reply, history, raw_operation(
                    op="reorder", operands=[], codes=[], edits=[
                        {"action": "first", "refs": ["安瓿"], "text": text, "cue": phrase},
                    ],
                ))
                self.assertIn("未写入", result)
                self.assertIsNone(self.store.get_record(self.author))

    async def test_longer_chain_only_checks_new_encodings_for_entries_that_move(self):
        self.use_prefix_dictionary()
        new_row = {"word": "安保", "code": "xfbjooo", "type": "Phrase", "weight": 100}
        self.page.json.return_value["phrases"].append(dict(new_row, id=4))
        self.page.json.return_value["pagination"]["total"] = 4
        self.candidates = {"安瓿": ["xfbjo", "xfbjoo"], "暗部": ["xfbjo", "xfbjoo"]}
        lookups = []
        original = self._fetch_encode_candidates

        async def fetch(word, requested_code):
            lookups.append(word)
            return await original(word, requested_code)

        self._fetch_encode_candidates = fetch
        reply = await self.followup("列出 xfbj 系列", "", [], raw_operation(
            op="query", frame="none", operands=[], codes=["xfbj"], code_scope="prefix",
        ))
        preview = await self.followup("把第二个和第三个对调", reply,
            [{"role": "assistant", "content": reply}], raw_operation(
                op="reorder", operands=[], codes=[], edits=[
                    {"action": "swap", "refs": ["第二个", "第三个"], "text": "把第二个和第三个对调"},
                ],
            ))
        self.assertIn("按不 > 安瓿 > 暗部 > 安保", preview)
        self.assertCountEqual(lookups, ["安瓿", "暗部"])
        self.assertEqual(self.writes, [])
        await self.answer("确认")
        self.assertCountEqual(lookups, ["安瓿", "暗部"] * 2)
        self.assertEqual(len(self.writes), 1)
        self.assertEqual({item["word"] for item in self.writes[0]}, {"暗部", "安瓿"})

    async def test_complete_standalone_list_commands_keep_their_author_preview(self):
        reply, history = await self.family_receipt()
        preview = await self.followup("重新排序为 安瓿 > 暗部 > 按不", reply, history, raw_operation(
            op="reorder", operands=["安瓿", "暗部", "按不"], codes=[], relation="explicit_order",
        ))
        self.assertIn("安瓿 > 暗部 > 按不", preview)
        self.assertIn("回复「确认」执行", preview)
        self.store.delete(self.author)
        self.commands.call_tool_function.side_effect = None
        self.commands.call_tool_function.return_value = json.dumps({
            "success": True, "word": "安瓿", "phrases": [self.rows[2]],
        })
        preview = await self.followup("删除安瓿", reply, history, raw_operation(
            op="delete", operands=["安瓿"], codes=[],
        ))
        self.assertIn("确认", preview)
        self.assertIn("安瓿", preview)
        self.assertIsInstance(self.store.get_record(self.author).state, PendingToolConfirm)
        self.assertEqual(self.writes, [])

    async def test_family_order_rechecks_all_members_and_draft_version_before_writing(self):
        reply, history = await self.family_receipt()
        message = "暗部 > 安瓿 删除 按不吧"
        model = raw_operation(op="reorder", operands=["暗部", "安瓿"], codes=[], removed_words=["按不"])
        for change in ("removed_word", "conflicting_draft", "new_draft", "missing_destination"):
            with self.subTest(change=change):
                self.store.delete(self.author)
                self.page.json.return_value["phrases"][0]["weight"] = 100
                self.draft_items.clear()
                self.candidates["安瓿"] = ["xfbj", "xfbjo", "xfbjoo"]
                preview = await self.followup(message, reply, history, model)
                self.assertIn("删除「按不」", preview)
                if change == "removed_word":
                    self.page.json.return_value["phrases"][0]["weight"] = 101
                elif change == "missing_destination":
                    self.candidates["安瓿"] = ["xfbj", "xfbjoo"]
                else:
                    self.draft_items.append({
                        "id": 9, "action": "Create", "type": "Phrase", "word": "另词",
                        "code": "xfbj" if change == "conflicting_draft" else "abcd", "weight": 100,
                    })
                result = await self.answer("确认")
                self.assertEqual(self.writes, [], result)
                self.assertNotIn("操作已完成", result)

    async def test_family_order_never_deletes_by_omission_or_unmatched_quote(self):
        reply, history = await self.family_receipt()
        for text, quote in (
            ("暗部 > 安瓿 删除 按不吧", reply + "伪造"),
            ("暗部 > 安瓿 删除 暗部", reply),
            ("暗部 > 安瓿 删除 其他", reply),
            ("暗部 > 安瓿 不要删除按不", reply),
            ("暗部 > 安瓿 删除 按不 并提交", reply),
            ("他说暗部 > 安瓿 删除 按不吧", reply),
        ):
            with self.subTest(text=text):
                result = await self.followup(text, quote, history, raw_operation(
                    op="delete", operands=[], codes=[],
                ))
                self.assertIn("未写入", result)
                self.assertIsNone(self.store.get_record(self.author))
                self.assertEqual(self.calls, [])
                self.assertEqual(self.writes, [])

    async def test_retry_can_quote_the_same_family_after_a_rejected_turn(self):
        reply, history = await self.family_receipt()
        message = "暗部 > 安瓿 删除 按不吧"
        history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": "看到了操作请求，但还没有核对出可执行的词条和编码；本次未写入。\n可发送「查看草稿」。"},
        ])
        model = raw_operation(op="reorder", operands=["暗部", "安瓿"], codes=[])
        rejected = await self.followup("安瓿 > 暗部 删除 按不吧", reply, history, model)
        self.assertIn("未写入", rejected)
        self.assertEqual(self.calls, [])
        preview = await self.followup(message, reply, history, model)
        self.assertIn("删除「按不」", preview)
        self.assertIn("回复「确认」执行", preview)
        self.assertEqual(self.writes, [])

    async def test_incomplete_draft_snapshot_never_advances_to_a_family_preview(self):
        reply, history = await self.family_receipt()
        for fields in ({"count": 3}, {"itemsTruncationNotice": "truncated"}):
            with self.subTest(fields=fields):
                draft = await self._list_draft_items("qq", self.author.actor_id)
                with patch.object(self, "_list_draft_items", AsyncMock(return_value={**draft, **fields})):
                    response = await self.followup("暗部 > 安瓿 删除 按不吧", reply, history, raw_operation(
                        op="reorder", operands=["暗部", "安瓿"], codes=[],
                    ))
                self.assertIn("未写入", response)
                self.assertIsNone(self.store.get_record(self.author))
                self.assertEqual(self.writes, [])

    async def test_group_order_accepts_only_the_authors_reply_mention(self):
        from keytao_bot.plugins.chat_adapters import extract_onebot_mentioned_user_ids, extract_onebot_plaintext

        reply, history = await self.family_receipt()
        for owner in (self.other.actor_id, self.author.actor_id):
            segments = [
                {"type": "at", "data": {"qq": owner}},
                {"type": "text", "data": {"text": " " + reply}},
            ]
            result = await self.followup(
                "暗部 > 安瓿 删除 按不吧", extract_onebot_plaintext(segments), history,
                raw_operation(op="reorder", operands=["暗部", "安瓿"], codes=[]),
                mentioned=extract_onebot_mentioned_user_ids(segments),
            )
            if owner == self.other.actor_id:
                self.assertIn("未写入", result)
                self.assertEqual(self.calls, [])
                self.assertIsNone(self.store.get_record(self.author))
            else:
                self.assertIn("删除「按不」", result)
            self.assertEqual(self.writes, [])

    async def test_extend_last_noop_result_after_the_ticketless_turn(self):
        self.use_prefix_dictionary()
        message = "重排 xfbj"
        with patch.object(keytao_review, "rank_code_chain_by_commonness", AsyncMock(return_value={
            "status": "already_ordered", "proposedOrder": self.rows[:1],
        })):
            _, reply = await self.run_semantic_stage(
                message, raw_operation(op="reorder", operands=[], codes=["xfbj"]),
            )
        self.assertEqual(reply, "编码 xfbj 顺序不变。\n• 按不(100)")
        self.assertIsNone(self.store.get_record(self.author))
        self.client.create.reset_mock()
        response = await self.followup(
            "还有更长的一些编码的都要", reply,
            [{"role": "user", "content": message}, {"role": "assistant", "content": reply}],
            raw_operation(op="reorder", operands=[], codes=[], code_scope="prefix"),
        )
        self.assertIn("暗部：xfbjo / 100（词库）→ xfbj / 100", response)
        self.assertEqual(self.client.create.await_count, 1)
        prompt = self.client.create.await_args.kwargs["messages"][-1]["content"]
        self.assertIn("previous_result", prompt)
        self.assertIn("xfbj", prompt)
        self.assertNotIn("按不", prompt)
        self.assertEqual(self.writes, [])

    async def test_scope_followup_never_becomes_a_new_word(self):
        self.use_prefix_dictionary()
        message = "还有更长的一些编码的都要"
        reply = "编码 xfbj 顺序不变。\n• 按不(100)"
        history = [{"role": "assistant", "content": reply}]
        for model, context in (
            (raw_operation(op="other", operands=[], codes=[], frame="none"), history),
            (raw_operation(op="query", operands=[message], codes=[], frame="none"), history),
            (raw_operation(op="reorder", operands=[], codes=[], code_scope="prefix"), []),
            (raw_operation(op="reorder", operands=[], codes=[], code_scope="prefix"),
             [{"role": "assistant", "content": "编码 jdt 顺序不变。"}]),
        ):
            with self.subTest(model=model, context=context):
                response = await self.followup(message, reply, context, model)
                self.assertIn("编码范围", response)
                self.assertEqual(self.calls, [])
                self.get.assert_not_awaited()
                self.assertIsNone(self.store.get_record(self.author))

    async def test_scope_can_replace_a_lookup_but_not_a_confirmation(self):
        self.use_prefix_dictionary()
        self.store.set(self.author, create_pending_trusted_word_record("午时", "wj", "Phrase"))
        operation = raw_operation(op="reorder", operands=[], codes=["xfbj"], code_scope="prefix")
        response = await self.followup("重排 xfbj 系列", "", [], operation)
        self.assertIn("回复「确认」执行", response)
        ticket = self.store.get_record(self.author)
        self.assertIsInstance(ticket.state, PendingToolConfirm)
        self.calls.clear()
        response = await self.followup("重排 xfbj 系列", "", [], operation)
        self.assertIn("待确认", response)
        self.assertIs(self.store.get_record(self.author), ticket)
        self.assertEqual(self.get.await_count, 1)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.writes, [])

    async def test_prefix_lookup_filters_without_touching_a_draft(self):
        self.use_prefix_dictionary()
        reply = await self.followup(
            "只查 xfbj 开头的长码", "", [],
            raw_operation(op="query", operands=[], codes=["xfbj"], frame="none", code_scope="extensions"),
        )
        self.assertIn("暗部(xfbjo)", reply)
        self.assertIn("安瓿(xfbjoo)", reply)
        self.assertNotIn("按不", reply)
        self.assertEqual(self.calls, [])
        self.assertIsNone(self.store.get_record(self.author))

    async def test_reorder_after_a_family_lookup_reuses_scope_and_refreshes_the_records(self):
        self.use_prefix_dictionary()
        message = "列出 xfbj 系列"
        reply = await self.followup(message, "", [], raw_operation(
            op="query", frame="none", operands=[], codes=["xfbj"], code_scope="prefix",
        ))
        self.assertEqual(self.calls, [])
        preview = await self.followup(
            "把这组按常用程度排一下", reply,
            [{"role": "user", "content": message}, {"role": "assistant", "content": reply}],
            raw_operation(op="reorder", operands=[], codes=[], code_scope="prefix", scope_text="这组"),
        )
        self.assertIn("回复「确认」执行", preview)
        self.assertEqual(self.get.await_count, 2)
        self.assertEqual(self.writes, [])

    async def test_prefix_batch_is_complete_or_fails_closed_before_draft_reads(self):
        self.use_prefix_dictionary()
        page_one = self.page.json.return_value
        page_one["pagination"].update(total=7, totalPages=2)
        page_one["phrases"] += [dict(self.rows[0], word="例" + str(i), id=i) for i in (4, 5, 6)]
        last = dict(self.rows[1], word="末词", id=7)
        second = MagicMock()
        for item, total in (
            (dict(last, id=1), 7), (dict(last, code="abc"), 7), (dict(last, code="xfbj?"), 7),
            (dict(last, word=7), 7), (last, 8), (last, 7),
        ):
            with self.subTest(row=item, total=total):
                self.get.reset_mock()
                self.get.side_effect = [self.page, second]
                second.json.return_value = {
                    "phrases": [item], "pagination": dict(page_one["pagination"], page=2, total=total),
                }
                reply = await self.followup(
                    "列出以 xfbj 开头的编码", "", [],
                    raw_operation(op="query", operands=[], codes=["xfbj"], frame="none", code_scope="prefix"),
                )
                if item == last and total == 7:
                    self.assertIn("末词(xfbjo)", reply)
                    self.assertIn("共 7 条", reply)
                else:
                    self.assertIn("无法核实", reply)
                    self.assertNotIn("按不", reply)
                self.assertEqual(self.calls, [])
                self.assertEqual(self.get.await_count, 2)

    async def test_family_scope_rejects_invented_codes_and_out_of_scope_proposals(self):
        self.use_prefix_dictionary()
        for text, changes in (
            ("重排 xfbj 系列", {"codes": ["xfbj", "xfbjo"]}),
            ("不要重排 xfbj 系列", {}),
            ("只重排 xfbj 这个编码的词条", {}),
            ("重排 xfbj 系列并提交", {}),
            ("只排 xfbj 本码，不含该系列的长码", {}),
            ("重排 xfbj", {"scope_text": "重排"}),
            ("重排 xfbj 系列", {"confidence": "low"}),
            ("重排 xfbj 系列", {"code_scope": "all"}),
            ("重排 xfbj 系列", {"op": "delete"}),
        ):
            with self.subTest(text=text, changes=changes):
                model = raw_operation(op="reorder", operands=[], codes=["xfbj"], code_scope="prefix")
                _, reply = await self.run_semantic_stage(text, {**model, **changes})
                self.assertIn("未写入", reply)
                self.get.assert_not_awaited()
                self.assertEqual(self.calls, [])
        self.candidates["安瓿"] = ["xf", "xfbjoo"]
        _, reply = await self.run_semantic_stage(
            "重排 xfbj 系列", raw_operation(op="reorder", operands=[], codes=["xfbj"], code_scope="prefix"),
        )
        self.assertIn("未生成排序计划", reply)
        self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual(self.writes, [])

    async def test_exact_reorder_does_not_expand_an_explicit_code(self):
        self.rows = [{"word": "按不", "code": "xfbj", "type": "Phrase", "weight": 100}]
        reply = await self.followup(
            "重排 xfbj 这个编码的词条", "", [],
            raw_operation(op="reorder", operands=[], codes=["xfbj"]),
        )
        self.assertIn("编码 xfbj 顺序不变", reply)
        self.assertEqual(self.calls[0], ("keytao_lookup_by_code", {"code": "xfbj"}))

    async def test_model_can_ground_a_new_paraphrase_in_the_users_own_words(self):
        self.use_prefix_dictionary()
        message = "xfbj 后面接了字母的也算进去，按常用程度排排看"
        model = raw_operation(op="reorder", operands=[], codes=["xfbj"], code_scope="prefix")
        _, rejected = await self.run_semantic_stage(message, {**model, "scope_text": "同一系列"})
        self.assertIn("未写入", rejected)
        self.get.assert_not_awaited()
        _, reply = await self.run_semantic_stage(message, {**model, "scope_text": "后面接了字母的也算进去"})
        self.assertIn("暗部：xfbjo / 100（词库）→ xfbj / 100", reply)
        self.assertEqual(self.writes, [])

    def test_code_list_reorder_parser_accepts_natural_forms_and_rejects_unsafe_frames(self):
        parse_list = self.routing._parse_code_list_reorder_command
        parse_chain = self.routing._parse_code_chain_reorder_command

        accepted = {
            "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条": ("jdt", "jdtv", "jdtvo"),
            "重新排序 jdt jdtv jdtvo 三个编码的词条": ("jdt", "jdtv", "jdtvo"),
            "重新排序 jdt jdtv jdtvo": ("jdt", "jdtv", "jdtvo"),
            "重新排序下 jdt jdtv jdtvo": ("jdt", "jdtv", "jdtvo"),
            "重排 jdt、jdtv、jdtvo 这三个编码的词条": ("jdt", "jdtv", "jdtvo"),
            "重排 jdt，jdtv，jdtvo 3个编码下的词条": ("jdt", "jdtv", "jdtvo"),
            "重新排序 jdt、jdtv 和 jdtvo 三个编码的词条": ("jdt", "jdtv", "jdtvo"),
            "把 jdt jdtv jdtvo 三个编码的词条重新排序": ("jdt", "jdtv", "jdtvo"),
            "把 jdt、jdtv、jdtvo 这几个编码的词条按常用度排一下": ("jdt", "jdtv", "jdtvo"),
            "按常用度重新排序 jdt jdtv jdtvo 三个编码的词条": ("jdt", "jdtv", "jdtvo"),
            "jdt jdtv jdtvo 三个编码的词条重新排序": ("jdt", "jdtv", "jdtvo"),
            "请帮我重新排序 JDT JDTV JDTVO 三个编码的词条。": ("jdt", "jdtv", "jdtvo"),
            "重新排序\njdt\njdtv\njdtvo": ("jdt", "jdtv", "jdtvo"),
            "重新排序 ye yo": ("ye", "yo"),
        }
        for message, expected in accepted.items():
            with self.subTest(message=message):
                parsed = parse_list(message)
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed.codes, expected)
                self.assertIsNone(parse_chain(message), "multi-code must never glue into single code")
                understood = understand_message(message)
                self.assertEqual(understood.op, "reorder")
                self.assertEqual(understood.operands, ())
                self.assertEqual(understood.codes, expected)

        for single_msg, code in (
            ("重新排序 mkdr 编码的词条", "mkdr"),
            ("重排 mkdr 这个编码的词条", "mkdr"),
            ("把 mkdr 的词条重新排序", "mkdr"),
        ):
            with self.subTest(single_msg=single_msg):
                self.assertIsNone(parse_list(single_msg))
                parsed = parse_chain(single_msg)
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed.code, code)

        for rejected in (
            "不要重新排序 jdt jdtv jdtvo",
            "别重排 jdt jdtv jdtvo",
            "重新排序 jdt jdtv jdtvo 吗？",
            "他说重新排序 jdt jdtv jdtvo",
            "引用：重新排序 jdt jdtv jdtvo",
            "「重新排序 jdt jdtv jdtvo」",
            "重新排序 jdt jdtv jdtvo 然后提交",
            "重新排序 jdt jdt",
            "重新排序 jdt jdtv7",
            "重新排序 jdt abcdefg",
            "重新排序 jdt",
            "jdt jdtv jdtvo",
            "重新排序 米等 幂等 迷瞪",
        ):
            with self.subTest(rejected=rejected):
                self.assertIsNone(parse_list(rejected))

        rendered = self.commands.render_understood_command(
            OperationRequest(op="reorder", codes=("jdt", "jdtv", "jdtvo")),
        )
        self.assertEqual(rendered, "重新排序 jdt jdtv jdtvo")
        self.assertEqual(
            understand_message(rendered).codes,
            ("jdt", "jdtv", "jdtvo"),
        )
        pair_chain = self.commands.render_understood_command(
            OperationRequest(op="reorder", operands=("茂才", "冒菜"), codes=("mkdr",)),
        )
        self.assertEqual(pair_chain, "调整 mkdr 茂才 和 冒菜")

    async def test_verbatim_production_command_reorders_and_confirms_via_semantic_direct(self):
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": list(self.rows),
            "proposedOrder": [self.rows[1], self.rows[2], self.rows[0]],
            "comparisons": [{"summary": "「一等天」较「零度天」更常用：语料频次 800 vs 20"}],
            "evidenceLines": [
                "「一等天」：语料频次 800，词典收录 3",
                "「二等天」：语料频次 300，词典收录 2",
                "「零度天」：语料频次 20，词典收录 1",
            ],
        }
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            handled, response = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
        self.assertTrue(handled)
        self.assertNotIn("看到了操作请求", response)
        self.assertNotIn("还没有核对出可执行", response)
        self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", response)
        self.assertIn("二等天：jdtvo / 100（词库）→ jdtv / 100", response)
        self.assertIn("零度天：jdt / 100（词库）→ jdtvo / 100", response)
        self.assertIn("回复「确认」执行", response)
        self.assertEqual(self.writes, [])

        record = self.store.get_record(self.author)
        self.assertIsNotNone(record)
        self.assertIsInstance(record.state, PendingToolConfirm)
        self.assertEqual(record.state.function_name, "keytao_shift_phrase_code")
        self.assertEqual(record.state.confirmation_source, "server_warning")

        # Another actor cannot consume the sealed reorder ticket.
        self.assertIsNone(await self.answer("确认", self.other))
        self.assertEqual(self.writes, [])

        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)
        self.assertIn("✅ 操作已完成", confirmed)
        self.assertEqual(
            {(item["action"], item["word"], item["code"]) for item in self.writes[0]},
            {
                ("Delete", "一等天", "jdtv"), ("Create", "一等天", "jdt"),
                ("Delete", "二等天", "jdtvo"), ("Create", "二等天", "jdtv"),
                ("Delete", "零度天", "jdt"), ("Create", "零度天", "jdtvo"),
            },
        )
        self.assertIsNone(self.store.get_record(self.author))

    async def test_stray_prose_operand_and_paraphrase_and_confirm_mode_all_execute(self):
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": list(self.rows),
            "proposedOrder": [self.rows[1], self.rows[0], self.rows[2]],
            "comparisons": [{"summary": "「一等天」较「零度天」更常用"}],
            "evidenceLines": ["「一等天」：语料频次 800", "「零度天」：语料频次 20"],
        }
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            # Case 1: Model copies generic noun "词条" alongside exact codes.
            handled, response = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=["词条"], codes=["jdt", "jdtv", "jdtvo"]),
            )
            self.assertTrue(handled)
            self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", response)
            self.assertNotIn("还没有核对出可执行", response)
            self.store.delete(self.author)

            # Case 2: Free-form paraphrase not matching strict regex.
            handled, response = await self.run_semantic_stage(
                "帮我把 jdt、jdtv、jdtvo 这三个编码里的词排个序",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
            self.assertTrue(handled)
            self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", response)
            self.store.delete(self.author)

            # Case 3: Semantic route without direct_exec seals understood command then shift ticket.
            os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = "reorder"
            handled, prompt = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
            self.assertTrue(handled)
            self.assertIn("重新排序 jdt jdtv jdtvo", prompt)
            self.assertIn("回复「确认」执行", prompt)
            plan_prompt = await self.answer("确认")
            self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", plan_prompt)
            done = await self.answer("确认")
            self.assertIn("✅ 操作已完成", done)
            self.assertEqual(len(self.writes), 1)

    async def test_legacy_deterministic_draft_management_handles_verbatim_command_without_semantic_route(self):
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": list(self.rows),
            "proposedOrder": [self.rows[1], self.rows[0], self.rows[2]],
            "comparisons": [{"summary": "「一等天」较「零度天」更常用"}],
            "evidenceLines": ["「一等天」：语料频次 800", "「零度天」：语料频次 20"],
        }
        intent = self.routing._structural_draft_management_intent(
            "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
        )
        self.assertIsNotNone(intent)
        self.assertEqual(intent.intent, "code_list_reorder")
        self.assertEqual(intent.requested_codes, ("jdt", "jdtv", "jdtvo"))
        self.assertTrue(
            self.routing._is_fresh_current_user_command_intent(
                intent, "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
            )
        )
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            response = await self.commands._try_handle_draft_management_command(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                "qq",
                self.author.actor_id,
                self.author.space_key,
                "Rea",
                command_intent=intent,
            )
        self.assertIsNotNone(response)
        self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", response)
        self.assertNotIn("看到了操作请求", response)

    async def test_distinct_code_ranking_uses_code_length_order_not_unicode_order(self):
        # Unicode order is 一等天 < 二等天 < 零度天, opposite to current chain jdt < jdtv < jdtvo.
        strength = {"零度天": 3, "一等天": 2, "二等天": 1}

        async def compare(front, behind, **_kwargs):
            verdict = "front_more_common" if strength[front] > strength[behind] else "behind_more_common"
            return {
                "success": True,
                "verdict": verdict,
                "decisionReason": "bcc_frequency_ratio",
                "summary": f"{front} vs {behind}",
                "front": {"reference": {"attested": True, "corpusFrequency": strength[front] * 100}},
                "behind": {"reference": {"attested": True, "corpusFrequency": strength[behind] * 100}},
            }

        with patch.object(keytao_review, "compare_word_commonness", side_effect=compare):
            already = await keytao_review.rank_code_chain_by_commonness(self.rows)
        self.assertEqual(already["status"], "already_ordered")
        self.assertEqual([row["word"] for row in already["currentOrder"]], ["零度天", "一等天", "二等天"])

        with patch.object(keytao_review, "compare_word_commonness", side_effect=compare):
            handled, noop_reply = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
        self.assertTrue(handled)
        self.assertIn("编码 jdt 顺序不变：零度天(jdt) → 一等天(jdtv) → 二等天(jdtvo)", noop_reply)
        self.assertIsNone(self.store.get_record(self.author))

        # Flip strengths so 一等天 > 二等天 > 零度天: must detect reorder, NOT already_ordered!
        strength = {"一等天": 3, "二等天": 2, "零度天": 1}
        with patch.object(keytao_review, "compare_word_commonness", side_effect=compare):
            needs_reorder = await keytao_review.rank_code_chain_by_commonness(self.rows)
        self.assertEqual(needs_reorder["status"], "reorder")
        self.assertEqual([row["word"] for row in needs_reorder["proposedOrder"]], ["一等天", "二等天", "零度天"])

    async def test_branching_chain_and_unrelated_extra_code_are_planned_cleanly(self):
        # 零度天 branches to jdta (not jdtv) AND has an unrelated extra code fdt outside jdt*.
        self.rows.append({"word": "零度天", "code": "fdt", "type": "Phrase", "weight": 100})
        self.candidates["零度天"] = ["jdt", "jdta", "jdtao"]
        with (
            patch.object(_DRAFT_TOOLS, "_fetch_encode_candidates", side_effect=self._fetch_encode_candidates),
            patch.object(_DRAFT_TOOLS, "_lookup_words_raw", side_effect=self._lookup_words_raw),
            patch.object(_DRAFT_TOOLS, "_lookup_codes_raw", side_effect=self._lookup_codes_raw),
            patch.object(_DRAFT_TOOLS, "keytao_list_draft_items", side_effect=self._list_draft_items),
        ):
            plan = await _DRAFT_TOOLS._prepare_ranked_reorder_plan(
                "qq", self.author.actor_id, ["一等天", "二等天", "零度天"], "jdt",
            )
        self.assertTrue(plan.get("success"), plan)
        self.assertEqual(
            [(entry["word"], entry["code"]) for entry in plan["proposedState"]],
            [("一等天", "jdt"), ("二等天", "jdtv"), ("零度天", "jdta")],
        )

    async def test_fail_closed_domain_refusals_explain_exact_cause_without_generic_block(self):
        # 1. Empty named code
        self.rows = [row for row in self.rows if row["code"] != "jdtvo"]
        handled, reply = await self.run_semantic_stage(
            "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
            raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
        )
        self.assertTrue(handled)
        self.assertIn("jdtvo", reply)
        self.assertIn("没有词条", reply)
        self.assertNotIn("看到了操作请求", reply)

        # 2. Unrelated candidate chains
        self.rows = [
            {"word": "零度天", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "香蕉", "code": "xj", "type": "Phrase", "weight": 100},
        ]
        self.candidates["香蕉"] = ["xj", "xjo"]
        handled, reply = await self.run_semantic_stage(
            "重新排序 jdt xj",
            raw_operation(op="reorder", operands=[], codes=["jdt", "xj"]),
        )
        self.assertTrue(handled)
        self.assertIn("不在同一候选前缀链", reply)
        self.assertNotIn("看到了操作请求", reply)

        # 3. Mixed phrase types
        self.rows = [
            {"word": "甲", "code": "jdt", "type": "Single", "weight": 10},
            {"word": "一等天", "code": "jdtv", "type": "Phrase", "weight": 100},
        ]
        handled, reply = await self.run_semantic_stage(
            "重新排序 jdt jdtv",
            raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv"]),
        )
        self.assertTrue(handled)
        self.assertIn("词条类型不同", reply)
        self.assertNotIn("看到了操作请求", reply)

    async def test_draft_entry_is_merged_into_code_list_reorder_view(self):
        self.rows = [row for row in self.rows if row["code"] != "jdtvo"]
        self.draft_items = [
            {"id": 501, "action": "Create", "word": "二等天", "code": "jdtvo", "type": "Phrase", "weight": 100},
        ]
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": [
                {"word": "零度天", "code": "jdt", "type": "Phrase", "weight": 100, "source": "live"},
                {"word": "一等天", "code": "jdtv", "type": "Phrase", "weight": 100, "source": "live"},
                {"word": "二等天", "code": "jdtvo", "type": "Phrase", "weight": 100, "source": "draft"},
            ],
            "proposedOrder": [
                {"word": "一等天", "code": "jdtv", "type": "Phrase", "weight": 100, "source": "live"},
                {"word": "零度天", "code": "jdt", "type": "Phrase", "weight": 100, "source": "live"},
                {"word": "二等天", "code": "jdtvo", "type": "Phrase", "weight": 100, "source": "draft"},
            ],
            "comparisons": [{"summary": "「一等天」较「零度天」更常用"}],
            "evidenceLines": ["「一等天」：语料频次 800", "「零度天」：语料频次 20"],
        }
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            handled, response = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
        self.assertTrue(handled)
        self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", response)
        self.assertIn("零度天：jdt / 100（词库）→ jdtv / 100", response)
        self.assertNotIn("没有词条", response)

    async def test_full_delivery_guard_preserves_code_list_reorder_confirmation_ticket(self):
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": list(self.rows),
            "proposedOrder": [self.rows[1], self.rows[2], self.rows[0]],
            "comparisons": [{"summary": "「一等天」较「零度天」更常用"}],
            "evidenceLines": ["「一等天」：语料频次 800", "「零度天」：语料频次 20"],
        }
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            handled, response = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
        self.assertTrue(handled)
        token = self.chat._current_turn_message.set("喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条")
        try:
            guarded = self.chat._enforce_advertised_reply_contract(response, self.author)
        finally:
            self.chat._current_turn_message.reset(token)
        self.assertIn("一等天：jdtv / 100（词库）→ jdt / 100", guarded)
        self.assertIn("回复「确认」执行", guarded)
        self.assertNotIn("没找到要执行的操作", guarded)
        self.assertNotIn("看到了操作请求", guarded)

    async def test_ranked_plan_shows_unchanged_member_and_all_bcc_evidence(self):
        self.rows = [
            {"word": "超导体", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "进度条", "code": "jdtvo", "type": "Phrase", "weight": 100},
        ]
        self.candidates = {
            "超导体": ["jdt", "jdtv", "jdtva", "jdtvai"],
            "基督徒": ["jdt", "jdtv", "jdtvi", "jdtviu"],
            "进度条": ["jdt", "jdtv", "jdtvo", "jdtvou"],
        }
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": list(self.rows),
            "proposedOrder": [self.rows[1], self.rows[0], self.rows[2]],
            "comparisons": [{"summary": "「基督徒」较「超导体」更常用"}],
            "evidenceLines": [
                "「超导体」：BCC 多领域 176（每百万 0.44）；新闻 795（每百万 0.86）；词典收录 3",
                "「基督徒」：BCC 多领域 1,842（每百万 4.56）；新闻 771（每百万 0.83）；词典收录 2",
                "「进度条」：语料频次 3，词典收录 1；现代四频道均未收录；历史补充：古代汉语 未收录；近代汉语 未收录",
            ],
        }
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            handled, response = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
        self.assertTrue(handled)
        self.assertIn("• 基督徒：jdtv / 100（词库）→ jdt / 100", response)
        self.assertIn("• 超导体：jdt / 100（词库）→ jdtv / 100", response)
        self.assertIn("• 进度条：jdtvo / 100（词库，保持不变）", response)
        self.assertIn(
            "依据：关键证据：基督徒 BCC 多领域 4.56/百万，超导体 BCC 多领域 0.44/百万，进度条 语料3/词典1（BCC未收录）",
            response,
        )
        self.assertIn(
            "如需手动排序，可引用本条回复「重新排序为 基督徒 > 超导体 > 进度条」（按你想要的顺序）。",
            response,
        )
        token = self.chat._current_turn_message.set("喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条")
        try:
            guarded = self.chat._enforce_advertised_reply_contract(response, self.author)
        finally:
            self.chat._current_turn_message.reset(token)
        self.assertIn("• 进度条：jdtvo / 100（词库，保持不变）", guarded)
        self.assertIn(
            "如需手动排序，可引用本条回复「重新排序为 基督徒 > 超导体 > 进度条」（按你想要的顺序）。",
            guarded,
        )

    def test_explicit_order_reorder_parser_accepts_natural_forms_and_rejects_unsafe_frames(self):
        parse_explicit = self.routing._parse_explicit_order_reorder_command
        parse_word_list = self.routing._parse_word_list_reorder_command

        accepted = {
            "重新排序为 进度条 > 基督徒 > 超导体": ("进度条", "基督徒", "超导体"),
            "喵喵 重新排序为 进度条 > 基督徒 > 超导体": ("进度条", "基督徒", "超导体"),
            "重新排序为：进度条 ＞ 基督徒 ＞ 超导体": ("进度条", "基督徒", "超导体"),
            "重排为 进度条 → 基督徒 → 超导体": ("进度条", "基督徒", "超导体"),
            "排序为 进度条 -> 基督徒 -> 超导体": ("进度条", "基督徒", "超导体"),
            "顺序改为 进度条、基督徒、超导体": ("进度条", "基督徒", "超导体"),
            "重新排序为 进度条 基督徒 超导体": ("进度条", "基督徒", "超导体"),
            "改为 进度条 > 基督徒 > 超导体": ("进度条", "基督徒", "超导体"),
            "按 进度条 > 基督徒 > 超导体 排序": ("进度条", "基督徒", "超导体"),
            "按 进度条 → 基督徒 → 超导体 重排": ("进度条", "基督徒", "超导体"),
            "进度条 > 基督徒 > 超导体": ("进度条", "基督徒", "超导体"),
            "进度条 → 基督徒 → 超导体": ("进度条", "基督徒", "超导体"),
            "进度条 > 超导体": ("进度条", "超导体"),
            "请帮我重新排序为 进度条 > 基督徒 > 超导体。": ("进度条", "基督徒", "超导体"),
        }
        for message, expected in accepted.items():
            with self.subTest(message=message):
                parsed = parse_explicit(message)
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed.words, expected)
                understood = understand_message(message)
                self.assertEqual(understood.op, "reorder")
                self.assertEqual(understood.operands, expected)
                self.assertEqual(understood.codes, ())
                self.assertEqual(understood.relation, "explicit_order")

        # Commonness-ranked word-list reorder must NOT be hijacked as explicit order.
        for commonness_msg in (
            "重新排序 米等 幂等 迷瞪",
            "重新排序下 米等 幂等 迷瞪",
            "米等 幂等 迷瞪 排一下",
        ):
            with self.subTest(commonness_msg=commonness_msg):
                self.assertIsNone(parse_explicit(commonness_msg))
                self.assertIsNotNone(parse_word_list(commonness_msg))

        for rejected in (
            "不要重新排序为 进度条 > 基督徒 > 超导体",
            "别改为 进度条 > 基督徒 > 超导体",
            "重新排序为 进度条 > 基督徒 > 超导体 吗？",
            "可以重新排序为 进度条 > 基督徒 > 超导体吗",
            "他说重新排序为 进度条 > 基督徒 > 超导体",
            "「重新排序为 进度条 > 基督徒 > 超导体」",
            "重新排序为 进度条 > 进度条 > 超导体",
            "重新排序为 进度条 > 基督徒 > 超导体 然后提交",
            "重新排序为 jdt > jdtv > jdtvo",
            "按 常用度 排序",
            "超导体 → 基督徒",
            "改为 春暖花开",
        ):
            with self.subTest(rejected=rejected):
                self.assertIsNone(parse_explicit(rejected))

        rendered = self.commands.render_understood_command(
            OperationRequest(
                op="reorder",
                operands=("进度条", "基督徒", "超导体"),
                relation="explicit_order",
            ),
        )
        self.assertEqual(rendered, "重新排序为 进度条 > 基督徒 > 超导体")
        self.assertEqual(
            understand_message(rendered).relation,
            "explicit_order",
        )

    async def test_quoted_live_plan_manual_reorder_auto_encodes_and_requires_reconfirmation(self):
        # Exact production setup: 超导体 has both jdt and fly-key wdtv!
        self.rows = [
            {"word": "超导体", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "超导体", "code": "wdtv", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "进度条", "code": "jdtvo", "type": "Phrase", "weight": 100},
        ]
        self.candidates = {
            "超导体": ["jdt", "jdtv", "jdtva", "jdtvai", "wdt", "wdtv", "wdtva", "wdtvai"],
            "基督徒": ["jdt", "jdtv", "jdtvi", "jdtviu"],
            "进度条": ["jdt", "jdtv", "jdtvo", "jdtvou"],
        }
        ranking = {
            "status": "reorder",
            "reason": "comparison_edges",
            "currentOrder": [self.rows[0], self.rows[2], self.rows[3]],
            "proposedOrder": [self.rows[2], self.rows[0], self.rows[3]],
            "comparisons": [{"summary": "「基督徒」较「超导体」更常用"}],
            "evidenceLines": [
                "「基督徒」：BCC 多领域 1,842（每百万 4.56）；词典收录 2",
                "「超导体」：BCC 多领域 176（每百万 0.44）；词典收录 3",
                "「进度条」：语料频次 3，词典收录 1；现代四频道均未收录",
            ],
        }
        with patch.object(
            self.commands.keytao_review,
            "rank_code_chain_by_commonness",
            AsyncMock(return_value=ranking),
        ):
            handled, initial_plan = await self.run_semantic_stage(
                "喵喵 重新排序 jdt jdtv jdtvo 三个编码的词条",
                raw_operation(op="reorder", operands=[], codes=["jdt", "jdtv", "jdtvo"]),
            )
        self.assertTrue(handled)
        self.assertIn("如需手动排序，可引用本条回复「重新排序为 基督徒 > 超导体 > 进度条」", initial_plan)
        self.assertEqual(self.writes, [])

        # Step 2: User quotes the live plan and specifies manual order.
        # Even if the semantic model omits relation="explicit_order", validator promotes it!
        self.client.create.return_value.choices[0].message.content = json.dumps(
            raw_operation(
                op="reorder",
                operands=["进度条", "基督徒", "超导体"],
                codes=[],
                relation="",
            ),
            ensure_ascii=False,
        )
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            normalized_message_text="重新排序为 进度条 > 基督徒 > 超导体",
            conv_key=self.author,
            space_key=self.author.space_key, owner_label="Rea",
            reply_reference=self.chat.ReplyReferenceInfo(
                is_reply=True, is_to_bot=True, text=initial_plan, message_id="msg-plan-1",
            ),
        )
        with patch.dict(os.environ, {
            "KEYTAO_SEMANTIC_ROUTE_OPS": "reorder,direct_exec,pending_release,pending_answer",
            "KEYTAO_SEMANTIC_SHADOW": "0",
        }):
            handled = await self.chat._stage_understand_operation_early(ctx)
        self.assertTrue(handled)
        manual_plan = ctx.response
        self.assertEqual(self.writes, [], "manual reorder must ALWAYS ask for confirmation first")
        self.assertIn("• 进度条：jdtvo / 100（词库）→ jdt / 100", manual_plan)
        self.assertIn("• 基督徒：jdtv / 100（词库，保持不变）", manual_plan)
        self.assertIn("• 超导体：jdt / 100（词库）→ jdtva / 100", manual_plan)
        self.assertIn("依据：按你指定的顺序：进度条 > 基督徒 > 超导体", manual_plan)
        self.assertIn("回复「确认」执行，或「取消」。", manual_plan)

        # Delivery guard must accept the new plan AND its manual-order hint verbatim.
        token = self.chat._current_turn_message.set("重新排序为 进度条 > 基督徒 > 超导体")
        try:
            guarded = self.chat._enforce_advertised_reply_contract(manual_plan, self.author)
        finally:
            self.chat._current_turn_message.reset(token)
        self.assertIn("• 超导体：jdt / 100（词库）→ jdtva / 100", guarded)
        self.assertIn("回复「确认」执行，或「取消」。", guarded)

        # Step 3: User replies 确认 -> exact auto-encoded write executes, wdtv untouched!
        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)
        self.assertIn("✅ 操作已完成", confirmed)
        self.assertEqual(
            {(item["action"], item["word"], item["code"]) for item in self.writes[0]},
            {
                ("Delete", "进度条", "jdtvo"), ("Create", "进度条", "jdt"),
                ("Delete", "超导体", "jdt"), ("Create", "超导体", "jdtva"),
            },
        )
        self.assertIsNone(self.store.get_record(self.author))

    async def test_quoted_expired_plan_and_occupied_destination_auto_encode_and_shift(self):
        # Ticket already expired (store is empty), AND jdtva is occupied by 占位词!
        self.rows = [
            {"word": "超导体", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "超导体", "code": "wdtv", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "进度条", "code": "jdtvo", "type": "Phrase", "weight": 100},
            {"word": "占位词", "code": "jdtva", "type": "Phrase", "weight": 100},
        ]
        self.candidates = {
            "超导体": ["jdt", "jdtv", "jdtva", "jdtvai", "wdt", "wdtv"],
            "基督徒": ["jdt", "jdtv", "jdtvi", "jdtviu"],
            "进度条": ["jdt", "jdtv", "jdtvo", "jdtvou"],
            "占位词": ["jdt", "jdtv", "jdtva", "jdtvai"],
        }
        expired_quote = (
            "🔁 调整计划：\n"
            "• 基督徒：jdtv / 100（词库）→ jdt / 100\n"
            "• 超导体：jdt / 100（词库）→ jdtv / 100\n"
            "• 进度条：jdtvo / 100（词库，保持不变）\n"
            "回复「确认」执行，或「取消」。"
        )
        self.client.create.return_value.choices[0].message.content = json.dumps(
            raw_operation(
                op="reorder",
                operands=["进度条", "基督徒", "超导体"],
                codes=[],
                relation="explicit_order",
            ),
            ensure_ascii=False,
        )
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            normalized_message_text="重新排序为 进度条 > 基督徒 > 超导体",
            conv_key=self.author,
            space_key=self.author.space_key, owner_label="Rea",
            reply_reference=self.chat.ReplyReferenceInfo(
                is_reply=True, is_to_bot=True, text=expired_quote, message_id="expired-msg",
            ),
        )
        with patch.dict(os.environ, {
            "KEYTAO_SEMANTIC_ROUTE_OPS": "reorder,direct_exec,pending_release,pending_answer",
            "KEYTAO_SEMANTIC_SHADOW": "0",
        }):
            handled = await self.chat._stage_understand_operation_early(ctx)
        self.assertTrue(handled)
        self.assertEqual(self.writes, [])
        self.assertIn("• 进度条：jdtvo / 100（词库）→ jdt / 100", ctx.response)
        self.assertIn("• 超导体：jdt / 100（词库）→ jdtva / 100", ctx.response)
        self.assertIn("• 占位词：jdtva→jdtvai（顺延）", ctx.response)
        self.assertIn("回复「确认」执行，或「取消」。", ctx.response)

        confirmed = await self.answer("确认")
        self.assertEqual(len(self.writes), 1, confirmed)
        self.assertIn(("Delete", "占位词", "jdtva"), {(i["action"], i["word"], i["code"]) for i in self.writes[0]})
        self.assertIn(("Create", "占位词", "jdtvai"), {(i["action"], i["word"], i["code"]) for i in self.writes[0]})

    async def test_legacy_path_supersedes_live_reorder_ticket_and_handles_noop(self):
        self.rows = [
            {"word": "超导体", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "进度条", "code": "jdtvo", "type": "Phrase", "weight": 100},
        ]
        self.candidates = {
            "超导体": ["jdt", "jdtv", "jdtva", "jdtvai"],
            "基督徒": ["jdt", "jdtv", "jdtvi", "jdtviu"],
            "进度条": ["jdt", "jdtv", "jdtvo", "jdtvou"],
        }
        # Seed a live PendingToolConfirm ticket.
        self.store.set(
            self.author,
            PendingToolConfirm(
                function_name="keytao_shift_phrase_code",
                args={"word": "基督徒", "target_code": "jdt", "confirmed_plan_digest": "f" * 64, "expected_content_version": 0},
                confirmation_source="server_warning",
            ),
            space_key=self.author.space_key,
            owner_label="Rea",
        )
        msg = "重新排序为 进度条 > 基督徒 > 超导体"
        intent = self.routing._structural_draft_management_intent(msg)
        self.assertIsNotNone(intent)
        self.assertEqual(intent.intent, "explicit_order_reorder")

        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text=msg, normalized_message_text=msg,
            conv_key=self.author, space_key=self.author.space_key, owner_label="Rea",
            current_pending_record=self.store.get_record(self.author),
            generic_command_intent=intent,
        )
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}):
            await self.chat._stage_arbitrate_active_operation(ctx)
            self.assertTrue(ctx.generic_intent_is_fresh_command)
            await self.chat._stage_execute_pending_state(ctx)
            self.assertIsNone(ctx.response)
            await self.chat._stage_handle_draft_management(ctx)
        self.assertIsNotNone(ctx.response)
        self.assertIn("• 进度条：jdtvo / 100（词库）→ jdt / 100", ctx.response)
        self.assertIn("• 超导体：jdt / 100（词库）→ jdtva / 100", ctx.response)
        self.assertEqual(self.writes, [])

        # Already in requested order -> clean no-op, no ticket staged.
        self.store.delete(self.author)
        noop_msg = "重新排序为 超导体 > 基督徒 > 进度条"
        noop_intent = self.routing._structural_draft_management_intent(noop_msg)
        noop_reply = await self.commands._try_handle_draft_management_command(
            noop_msg, "qq", self.author.actor_id, self.author.space_key, "Rea", command_intent=noop_intent,
        )
        self.assertIn("无需调整", noop_reply)
        self.assertIsNone(self.store.get_record(self.author))

    async def test_confirm_and_submit_advertised_and_executes_reorder_then_submits(self):
        self.rows = [
            {"word": "超导体", "code": "jdt", "type": "Phrase", "weight": 100},
            {"word": "超导体", "code": "wdtv", "type": "Phrase", "weight": 100},
            {"word": "基督徒", "code": "jdtv", "type": "Phrase", "weight": 100},
            {"word": "进度条", "code": "jdtvo", "type": "Phrase", "weight": 100},
        ]
        self.candidates = {
            "超导体": ["jdt", "jdtv", "jdtva", "jdtvai", "wdt", "wdtv"],
            "基督徒": ["jdt", "jdtv", "jdtvi", "jdtviu"],
            "进度条": ["jdt", "jdtv", "jdtvo", "jdtvou"],
        }
        submit_calls = []

        original_call = self.call

        async def call_with_submit(name, args, platform, user_id, **kwargs):
            if name == "keytao_submit_batch":
                submit_calls.append(copy.deepcopy(args))
                if args.get("confirmed"):
                    return json.dumps({
                        "success": True,
                        "autoApproved": True,
                        "batchId": "code-list-batch",
                        "batchUrl": "https://offline.invalid/draft/code-list-batch",
                    }, ensure_ascii=False)
                return json.dumps({
                    "success": False,
                    "requiresConfirmation": True,
                    "batchId": "code-list-batch",
                    "batchUrl": "https://offline.invalid/draft/code-list-batch",
                    "contentVersion": self.draft_version + 1,
                    "serverSnapshotDigest": "b" * 64,
                    "warningDigest": "c" * 64,
                    "auditDigest": "d" * 64,
                    "warnings": [],
                    "snapshotItems": copy.deepcopy(self.writes[-1]),
                }, ensure_ascii=False)
            if name == "keytao_pending_items_by_words":
                return json.dumps({"success": True, "complete": True, "items": []}, ensure_ascii=False)
            return await original_call(name, args, platform, user_id, **kwargs)

        with (
            patch.object(self.chat, "call_tool_function", side_effect=call_with_submit),
            patch.object(self.commands, "call_tool_function", side_effect=call_with_submit),
        ):
            msg = "重新排序为 进度条 > 基督徒 > 超导体"
            intent = self.routing._structural_draft_management_intent(msg)
            plan = await self.commands._try_handle_draft_management_command(
                msg, "qq", self.author.actor_id, self.author.space_key, "Rea", command_intent=intent,
            )
            self.assertIn("回复「确认」执行，或「取消」。也可回复「确认并提交」执行并提交。", plan)
            token = self.chat._current_turn_message.set(msg)
            try:
                guarded = self.chat._enforce_advertised_reply_contract(plan, self.author)
            finally:
                self.chat._current_turn_message.reset(token)
            self.assertIn("也可回复「确认并提交」执行并提交。", guarded)

            # Bind origin metadata just as _finish_ai_chat_response does on real delivery.
            record = self.store.get_record(self.author)
            self.assertIsNotNone(record)
            self.store.bind_origin_prompt_digest(
                self.author,
                self.routing._prompt_capability_digest(plan),
            )
            record = self.store.get_record(self.author)
            self.assertTrue(self.store.bind_origin_message_ids(record, ["100001"]))
            canonical = self.commands.render_understood_pending_answer(
                OperationRequest(op="confirm", submit_after=True, refers_to_pending=True, frame="direct"),
                record.state,
                plan,
                "确认并提交",
            )
            self.assertEqual(canonical, "确认并提交")

            # Bound reply 「确认并提交」 executes shift AND submits in one turn.
            ctx = self.chat.TurnContext(
                bot=None, event=None, platform="qq", user_id=self.author.actor_id,
                message_text="确认并提交", normalized_message_text="确认并提交",
                conv_key=self.author, space_key=self.author.space_key, owner_label="Rea",
                history=[{"role": "assistant", "content": plan}],
                reply_reference=self.chat.ReplyReferenceInfo(
                    is_reply=True, is_to_bot=True, text=plan, message_id="100001",
                ),
            )
            with patch.object(self.chat, "get_history", return_value=ctx.history):
                handled = await self.chat._try_bound_pending_reply(ctx)
            self.assertTrue(handled)
            self.assertEqual(len(self.writes), 1)
            self.assertEqual(len(submit_calls), 2)
            self.assertTrue(submit_calls[0].get("preview_only"))
            self.assertTrue(submit_calls[1].get("confirmed"))
            self.assertIn("✅ 操作已完成", ctx.response)
            self.assertIn("已加入词库", ctx.response)
            self.assertIsNone(self.store.get_record(self.author))

        # Non-draft-write confirmations (submit/recall) must NOT advertise 确认并提交.
        submit_prompt = self.commands._format_server_warning_confirmation("keytao_submit_batch", {
            "requiresConfirmation": True, "warnings": [],
        })
        recall_prompt = self.commands._format_server_warning_confirmation("keytao_recall_batch", {
            "requiresConfirmation": True, "pullRequestCount": 2,
        })
        self.assertNotIn("确认并提交", submit_prompt)
        self.assertNotIn("确认并提交", recall_prompt)


if __name__ == "__main__":
    unittest.main()
