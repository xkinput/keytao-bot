"""Offline regressions for B5 submit-ticket preservation and draft deletes."""

import copy
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tests import test_state_machine as harness

from keytao_bot.harness.conversation import ConversationAddress
from keytao_bot.harness.operation_request import OperationRequest
from keytao_bot.harness.state import (
    DraftOperationCoordinator, MemoryConversationStateStore, PendingAddWord, PendingToolConfirm,
    PendingTrustedWordRecord,
)


class B5DeleteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.commands = harness.chat_commands_module
        self.chat = harness.openai_chat_module
        self.store = MemoryConversationStateStore()
        self.author = ConversationAddress.group("qq", "b5-delete-group", "b5-delete-owner")
        self.calls = []
        self.items = []
        self.lookup_rows = []
        self.version = 1
        self.fail_remove = False
        self.delivery_token = self.commands.current_draft_delivery_claims.set([])
        self.addCleanup(self.commands.current_draft_delivery_claims.reset, self.delivery_token)
        self.tool = AsyncMock(side_effect=self.call)
        for context in (
            patch.object(self.chat, "conversation_state_store", self.store),
            patch.object(self.chat, "draft_operation_coordinator", DraftOperationCoordinator()),
            patch.object(self.commands, "call_tool_function", self.tool),
            patch.object(self.commands, "_format_draft_response", AsyncMock(return_value="草稿地址：https://offline.invalid/draft/b5-delete")),
        ):
            context.start()
            self.addCleanup(context.stop)

    def ticket(self):
        self.assertTrue(self.store.set(
            self.author,
            PendingToolConfirm("keytao_submit_batch", {"batch_id": "b5-delete"}),
            space_key=self.author.space_key,
        ))
        return self.store.get_record(self.author)

    def result(self, **changes):
        return {"success": True, "batchId": "b5-delete", "contentVersion": self.version, **changes}

    async def call(self, name, args, platform, user_id, **kwargs):
        self.assertEqual((platform, user_id), ("qq", self.author.actor_id))
        self.calls.append((name, copy.deepcopy(args)))
        if name == "keytao_lookup_by_word":
            result = {"success": True, "phrases": copy.deepcopy(self.lookup_rows)}
        elif name == "keytao_list_draft_items":
            result = self.result(items=copy.deepcopy(self.items))
        elif name == "keytao_batch_remove_draft_items":
            targets = [
                {key: item[key] for key in ("id", "word", "code", "action", "type")}
                for item in self.items if item["id"] in args["ids"]
            ]
            if self.fail_remove:
                result = {"success": False, "message": "offline removal failed"}
            elif not args.get("expected_target_digest"):
                result = self.result(
                    success=False, requiresConfirmation=True, targets=targets,
                    targetDigest="a" * 64, warningDigest="a" * 64, warnings=[],
                )
            else:
                self.items = [item for item in self.items if item["id"] not in args["ids"]]
                self.version += 1
                result = self.result(successCount=len(args["ids"]), failedCount=0)
        else:
            raise AssertionError(f"Unexpected offline tool: {name}")
        return json.dumps(result, ensure_ascii=False)

    async def delete(self, *, model=False):
        if model:
            return await self.commands.execute_model_command_direct(
                OperationRequest(op="delete", operands=("屡有",), codes=("llydav",)),
                ("屡有",), "qq", self.author.actor_id, self.author,
                self.author.space_key, "Offline owner",
            )
        return await self.commands._try_handle_draft_management_command(
            "删除 屡有 @ llydav", "qq", self.author.actor_id,
            self.author.space_key, "Offline owner",
            self.commands.MessageCommandIntent(
                intent="dictionary_delete", confidence=1.0,
                keep_words=("屡有",), requested_code="llydav",
            ),
        )

    async def test_failed_model_delete_preserves_pending_submit(self):
        record = self.ticket()
        response = await self.delete(model=True)
        self.assertIn("没有可删除", response)
        self.assertIs(self.store.get_record(self.author), record)
        self.assertFalse(record.execution_id)

    async def test_prod_delete_sequence_keeps_submit_confirm_executable(self):
        record = self.ticket()
        response = await self.commands.handle_pending_message_core(
            "删除 屡有 @ llydav", "qq", self.author.actor_id, self.author,
            space_key=self.author.space_key, allow_intent_model=False,
        )
        self.assertIsNone(response)
        self.assertIs(self.store.get_record(self.author), record)
        self.assertIn("没有可删除", await self.delete(model=True))
        execute = AsyncMock(return_value="已提交审核")
        with patch.object(self.commands, "_execute_confirmed_tool", execute):
            response = await self.commands.handle_pending_message_core(
                "确认", "qq", self.author.actor_id, self.author,
                space_key=self.author.space_key, allow_intent_model=False,
            )
        self.assertEqual(response, "已提交审核")
        self.assertEqual(execute.await_args.args[0].function_name, "keytao_submit_batch")
        self.assertIsNone(self.store.get_record(self.author))

    async def test_failed_lookup_does_not_read_draft_or_drop_submit(self):
        record = self.ticket()
        self.tool.side_effect = [
            json.dumps({"success": False, "message": "offline lookup failed"}),
        ]
        execute = AsyncMock()
        with patch.object(self.commands, "_execute_confirmed_tool", execute):
            response = await self.delete(model=True)
        self.assertIn("无法取得", response)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "屡有"}, "qq", self.author.actor_id)
        execute.assert_not_awaited()
        self.assertIs(self.store.get_record(self.author), record)

    async def test_unavailable_draft_read_keeps_exact_live_delete_path(self):
        for draft_result in (
            {"success": False, "message": "offline network error"},
            {"success": True},
            {"success": True, "items": None},
            TimeoutError("offline timeout"),
            OSError("offline network error"),
        ):
            with self.subTest(draft_result=draft_result):
                record = self.ticket()
                self.lookup_rows = [{"word": "屡有", "code": "llydav", "type": "Phrase"}]
                draft_read = AsyncMock(
                    side_effect=draft_result if isinstance(draft_result, Exception) else None,
                    return_value=draft_result,
                )
                execute = AsyncMock(return_value="locked delete confirmation")
                with (
                    patch.object(self.commands, "_fetch_current_draft_items", draft_read),
                    patch.object(self.commands, "_execute_confirmed_tool", execute),
                ):
                    response = await self.delete(model=True)
                self.assertEqual(response, "locked delete confirmation")
                self.assertEqual(execute.await_args.args[0].args["items"], [{
                    "action": "Delete", "word": "屡有", "code": "llydav", "type": "Phrase",
                }])
                self.assertEqual(execute.await_args.args[0].confirmation_source, "local_preview")
                draft_read.assert_not_awaited()
                self.assertIs(self.store.get_record(self.author), record)

    async def test_unbound_draft_read_keeps_bind_help_and_pending_submit(self):
        record = self.ticket()
        with patch.object(self.commands, "_fetch_current_draft_items", AsyncMock(return_value={
            "success": False, "not_bound": True,
        })):
            response = await self.delete(model=True)
        self.assertEqual(response, self.commands._BIND_HELP_TEXT)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "屡有"}, "qq", self.author.actor_id)
        self.assertIs(self.store.get_record(self.author), record)

    async def test_unrelated_invalid_command_preserves_pending_submit(self):
        record = self.ticket()
        response = await self.commands.execute_model_command_direct(
            OperationRequest(op="swap", operands=("屡有",)), ("屡有",),
            "qq", self.author.actor_id, self.author, self.author.space_key, "Offline owner",
        )
        self.assertIn("未写入", response)
        self.assertIs(self.store.get_record(self.author), record)
        self.tool.assert_not_awaited()

    async def test_failed_replacement_review_preserves_exact_submit_ticket(self):
        record = self.ticket()
        original = copy.deepcopy(record)

        async def review(word, platform, user_id, conv_key, space_key, owner_label, **kwargs):
            self.store.set(conv_key, PendingAddWord(
                word, "n", [("n", False)], server_candidates=[("n", False)],
                pronunciation_codes={"n": "new"},
            ), space_key=space_key)
            return "offline reviewed candidate"

        self.tool.side_effect = None
        self.tool.return_value = json.dumps({"success": True, "phrases": [
            {"word": "屡有", "code": "llydav", "type": "Phrase"},
        ]})
        with patch.object(self.commands, "_try_handle_simple_single_word_query", side_effect=review):
            response = await self.commands.execute_model_command_direct(
                OperationRequest(op="move", operands=("屡有", "新词"), codes=("llydav",)),
                ("屡有", "新词"), "qq", self.author.actor_id, self.author, self.author.space_key, "Offline owner",
            )
        self.assertIn("本次未生成替换计划", response)
        self.assertIs(self.store.get_record(self.author), record)
        self.assertEqual(record, original)

    async def test_failed_explicit_add_preserves_exact_submit_ticket(self):
        record = self.ticket()
        original = copy.deepcopy(record)
        derived = PendingAddWord(
            "新词", "xk", [("xk", False)], server_candidates=[("xk", False)],
            pronunciation_codes={"xk": "xin ci"},
        )
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({"success": True, "word": "新词", "type": "Phrase"})
        with (
            patch.object(self.commands, "select_candidate_inventory", return_value=SimpleNamespace(
                candidates=[("xk", False)], readings={"xk": "xin ci"},
                statuses=[{"code": "xk", "occupied": False, "words": []}],
            )),
            patch.object(self.commands, "_bind_explicit_pending_code", AsyncMock(return_value=(derived, ""))),
            patch.object(self.commands, "_execute_add_to_draft", AsyncMock(return_value="添加失败：offline rejected")),
        ):
            response = await self.commands.execute_model_command_direct(
                OperationRequest(op="add", operands=("新词",), codes=("xk",)),
                ("新词",), "qq", self.author.actor_id, self.author, self.author.space_key, "Offline owner",
            )
        self.assertIn("添加失败", response)
        self.assertIs(self.store.get_record(self.author), record)
        self.assertEqual(record, original)

    async def test_exact_draft_create_delete_uses_draft_removal(self):
        for model in (False, True):
            with self.subTest(model=model):
                self.items = [
                    {"id": 1, "word": "屡有", "code": "llydav", "action": "Create", "type": "Phrase"},
                    {"id": 2, "word": "屡有", "code": "llyd", "action": "Create", "type": "Phrase"},
                ]
                record = self.ticket()
                self.calls.clear()
                response = await self.delete(model=model)
                self.assertIn("草稿", response)
                self.assertEqual([name for name, _args in self.calls[:2]], ["keytao_lookup_by_word", "keytao_list_draft_items"])
                self.assertEqual([item["id"] for item in self.items], [2])
                removals = [args for name, args in self.calls if name == "keytao_batch_remove_draft_items"]
                self.assertEqual(len(removals), 2)
                self.assertTrue(all(args["ids"] == [1] for args in removals))
                self.assertEqual(removals[-1]["batch_id"], "b5-delete")
                self.assertEqual(removals[-1]["expected_content_version"], self.version - 1)
                self.assertTrue(removals[-1]["expected_target_digest"])
                self.assertNotIn("keytao_batch_add_to_draft", [name for name, _args in self.calls])
                self.assertIs(self.store.get_record(self.author), record)

    async def test_live_delete_wins_when_same_pair_also_exists_in_draft(self):
        self.items = [{"id": 1, "word": "屡有", "code": "llydav", "action": "Create", "type": "Phrase"}]
        self.lookup_rows = [{"word": "屡有", "code": "llydav", "type": "Phrase"}]
        record = self.ticket()
        execute = AsyncMock(return_value="dictionary delete staged")
        with patch.object(self.commands, "_execute_confirmed_tool", execute):
            response = await self.delete(model=True)
        self.assertEqual(response, "dictionary delete staged")
        self.assertEqual([item["id"] for item in self.items], [1])
        execute.assert_awaited_once()
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "屡有"}, "qq", self.author.actor_id)
        self.assertIs(self.store.get_record(self.author), record)

    async def test_failed_draft_remove_preserves_pending_submit(self):
        self.items = [{"id": 1, "word": "屡有", "code": "llydav", "action": "Create", "type": "Phrase"}]
        self.fail_remove = True
        record = self.ticket()
        response = await self.delete(model=True)
        self.assertIn("offline removal failed", response)
        self.assertEqual(len(self.items), 1)
        self.assertIs(self.store.get_record(self.author), record)

    async def test_replacement_ticket_announces_submit_cancellation(self):
        record = self.ticket()
        response = await self.commands.try_handle_model_command(
            OperationRequest(op="delete", operands=("屡有",), codes=("llydav",)),
            "qq", self.author.actor_id, self.author, self.author.space_key, "Offline owner",
        )
        self.assertIn("取消", response)
        self.assertIn("提交", response)
        self.assertIsNot(self.store.get_record(self.author), record)
        self.assertEqual(self.store.get(self.author).function_name, "keytao_understood_command")
        current = self.store.get_record(self.author)
        self.assertIn({
            "platform": "qq", "platformId": self.author.actor_id,
            "operationKind": "ticket_replacement", "nonce": current.nonce, "previousNonce": record.nonce,
        }, self.commands.current_draft_delivery_claims.get())
        memory = harness.ChatMemoryContext(
            platform="qq", user_id=self.author.actor_id, space_type="group", space_id=self.author.space_id,
            speaker_name="Offline owner",
        )
        delivered = self.chat._prepare_user_facing_reply(response, memory)
        self.assertIn("原待确认提交已取消", delivered)

    def test_delivery_acknowledges_only_recall_and_delete_claims(self):
        receipts = self.commands.current_draft_delivery_claims.get()
        receipts.extend({
            "platform": "qq", "platformId": self.author.actor_id, "operationKind": kind, "fingerprint": kind,
        } for kind in ("pending_read", "dictionary_approval", "ticket_replacement", "draft_write", "draft_submit", "recall", "delete"))
        claims = SimpleNamespace(acknowledge=Mock(return_value=True))
        memory_token = self.commands.current_memory_context.set(None)
        try:
            with patch.object(self.commands, "get_default_draft_mutation_claim_store", return_value=claims):
                self.commands._acknowledge_delivered_draft_mutations()
        finally:
            self.commands.current_memory_context.reset(memory_token)
        self.assertEqual([call.args[2] for call in claims.acknowledge.call_args_list], ["recall", "delete"])

    def test_resolved_mutation_capture_preserves_independent_fact_receipts(self):
        facts = [{
            "platform": "qq", "platformId": self.author.actor_id, "operationKind": kind,
        } for kind in ("pending_read", "dictionary_approval", "ticket_replacement")]
        receipts = self.commands.current_draft_delivery_claims.get()
        for status in ("unresolved", "resolved"):
            with self.subTest(status=status):
                receipts[:] = facts
                claims = SimpleNamespace(get=Mock(return_value={
                    "operationKind": "delete", "status": status, "fingerprint": "delete-receipt",
                }))
                with patch.object(self.commands, "get_default_draft_mutation_claim_store", return_value=claims):
                    self.commands._capture_resolved_mutation_delivery(
                        "keytao_remove_draft_item", "qq", self.author.actor_id, {"success": True},
                    )
                self.assertTrue(all(fact in receipts for fact in facts))

    def test_pending_query_receipt_keeps_only_complete_trusted_facts(self):
        item = {
            "source": "submitted", "batchId": "historical", "batchUrl": "https://offline.invalid/batch/historical",
            "batchStatus": "Submitted", "itemStatus": "Pending", "action": "Create",
            "word": "开团", "code": "khtt", "type": "Phrase",
        }
        receipts = []
        token = self.commands.current_draft_delivery_claims.set(receipts)
        try:
            for incomplete in ({"success": False, "complete": True}, {"success": True, "complete": False}):
                self.commands._capture_successful_draft_write_delivery(
                    "keytao_pending_items_by_words", {**incomplete, "items": [item]}, "qq", self.author.actor_id,
                )
            self.assertEqual(receipts, [])
            self.commands._capture_successful_draft_write_delivery(
                "keytao_pending_items_by_words", {"success": True, "complete": True, "items": [
                    item, {**item, "batchUrl": "https://offline.invalid/forged"},
                ]}, "qq", self.author.actor_id,
            )
        finally:
            self.commands.current_draft_delivery_claims.reset(token)
        self.assertEqual(receipts, [{
            "platform": "qq", "platformId": self.author.actor_id, "operationKind": "pending_read",
            "toolName": "keytao_pending_items_by_words", "pendingItems": [item],
        }])

    def test_mutation_preview_captures_pending_facts_without_successful_write(self):
        item = {
            "source": "draft", "batchId": "historical", "batchUrl": "https://offline.invalid/batch/historical",
            "batchStatus": "Draft", "itemStatus": "Pending", "action": "Create",
            "word": "开团", "code": "khtt", "type": "Phrase",
        }
        receipts = []
        token = self.commands.current_draft_delivery_claims.set(receipts)
        try:
            self.commands._capture_successful_draft_write_delivery(
                "keytao_create_phrase", {"success": False, "requiresConfirmation": True, "pendingItems": [item]},
                "qq", self.author.actor_id,
            )
        finally:
            self.commands.current_draft_delivery_claims.reset(token)
        self.assertEqual(receipts, [{
            "platform": "qq", "platformId": self.author.actor_id, "operationKind": "pending_read",
            "toolName": "keytao_create_phrase", "pendingItems": [item],
        }])

    def test_submit_receipt_without_batch_id_still_requires_success(self):
        receipts = self.commands.current_draft_delivery_claims.get()
        for result in (
            {"success": False},
            {"success": False, "partialWrite": True},
            {"success": True, "requiresConfirmation": True},
        ):
            with self.subTest(result=result):
                self.commands._capture_successful_draft_write_delivery(
                    "keytao_submit_batch", result, "qq", self.author.actor_id,
                )
                self.assertEqual(receipts, [])
        self.commands._capture_successful_draft_write_delivery(
            "keytao_submit_batch", {"success": True}, "qq", self.author.actor_id,
        )
        self.assertEqual(receipts, [{
            "platform": "qq", "platformId": self.author.actor_id, "operationKind": "draft_submit",
            "batchId": "", "toolName": "keytao_submit_batch", "autoApproved": False,
        }])


class CompoundEntryTests(unittest.IsolatedAsyncioTestCase):
    from tests.helpers import (
        B19PartialReplyBindingTests_matcher_send as matcher_send,
        B19PartialReplyBindingTests_matcher_finish as matcher_finish,
        B19PartialReplyBindingTests_turn as turn,
        B24DisplaceTests_tearDown as tearDown,
    )

    def setUp(self):
        from tests.helpers import (
            B24DisplaceTests_setUp, DisplaceHTTP, OfflineResponse, TOOLS, urlsplit,
        )

        B24DisplaceTests_setUp(self)

        class CompoundHTTP(DisplaceHTTP):
            def _response(self, method, url, kwargs):
                path = urlsplit(url).path
                if path == "/api/bot/evidence/fetch":
                    self.requests.append((method, path, copy.deepcopy(kwargs.get("json") or {})))
                    return OfflineResponse({"success": False}, 404)
                if path == "/api/phrases/encode":
                    word = (kwargs.get("params") or {})["word"]
                    if word == "盖亚":
                        codes, pinyins, phonetic_codes = ["ghys", "ghyso", "ghysov"], ["gai", "ya"], ("gh", "ys")
                    elif word in {"杨杰", "洋节"}:
                        codes, pinyins, phonetic_codes = ["ypjd", "ypjdv", "ypjdvo"], ["yang", "jie"], ("yp", "jd")
                    else:
                        codes, pinyins, phonetic_codes = ["lwfr", "lwfro", "lwfrov"], ["liang", "wen", "feng"], ("lx", "wf", "fr")
                    self.requests.append((method, path, {"word": word}))
                    return OfflineResponse({
                        "input": word, "type": "二字词", "codes": codes, "altCodes": [],
                        "flyKeyVariants": [], "phrasePinyins": [" ".join(pinyins)],
                        "pronunciationSource": "zdic-phrase", "standardPronunciationStatus": "found",
                        "chars": [{"char": char, "pinyin": pinyin, "pinyins": [pinyin],
                                   "pronunciationLookupStatus": "found", "phoneticCode": code, "shapeCode": "v"}
                                  for char, pinyin, code in zip(word, pinyins, phonetic_codes)],
                    })
                return super()._response(method, url, kwargs)

        self.http = CompoundHTTP()
        self.enterContext(patch.object(TOOLS.http_client, "_keytao_client", self.http))
        self.enterContext(patch.object(TOOLS.httpx, "AsyncClient", side_effect=lambda **_kwargs: self.http, create=True))

    async def test_numbered_same_code_replacement_from_empty_draft(self):
        from tests.helpers import B18RealToolTests_turn, raw_operation

        message = "@喵喵\n1. 删词“改呀”（ghys）。\n2. 加词“盖亚”（ghys）。"
        self.http.entries = [{"word": "改呀", "code": "ghys", "type": "Phrase", "weight": 100}]
        self.assertIsNone(self.replay.store.get_record(self.replay.author))
        self.assertEqual(self.http.rows, [])
        await B18RealToolTests_turn(self, message, raw_operation(op="other", operands=[], codes=[]))

        self.assertEqual(self.http.writes, [])
        record = self.replay.store.get_record(self.replay.author)
        self.assertIsNotNone(record, self.replay.last_response)
        self.assertIsInstance(record.state, PendingToolConfirm, self.replay.last_response)
        self.replay.client.create.assert_not_awaited()
        self.assertIn("改呀", self.replay.last_response)
        self.assertIn("盖亚", self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        self.assertEqual(len(self.http.writes), 1, self.replay.last_response)
        path, batch = self.http.writes[0]
        self.assertEqual(path, "/api/bot/pull-requests/batch-draft")
        self.assertIs(batch["confirmed"], True)
        self.assertCountEqual(
            [(row["action"], row["word"], row["code"]) for row in batch["items"]],
            [("Delete", "改呀", "ghys"), ("Create", "盖亚", "ghys")],
            self.replay.last_response,
        )

    async def test_numbered_replacement_cannot_leave_a_partial_draft(self):
        from tests.helpers import B18RealToolTests_turn, raw_operation

        first = "1. 删词“改呀”（ghys）。"
        second = "2. 加词“盖亚”（ghys）。"
        for case, operation, lines, old_code in (
            ("wrong old code", "delete", (first, second), "ghyso"),
            ("different codes", "delete", (first, second.replace("ghys", "ghyso")), "ghys"),
            ("new word already at code", "delete", (first, second), "ghys"),
            ("extra action", "delete", (first, second, "3. 删词“其他”（ghys）。"), "ghys"),
            ("delete only", "delete", (first,), "ghys"),
            ("add only", "add", (second,), "ghys"),
            ("missing old code", "delete", (first.replace("（ghys）", ""), second), "ghys"),
            ("missing add code", "delete", (first, second.replace("（ghys）", "")), "ghys"),
            ("reported", "delete", ("小王说「", first, second, "」"), "ghys"),
            ("quoted", "delete", ("「", first, second, "」"), "ghys"),
            ("negated", "delete", ("不要执行：", first, second), "ghys"),
            ("add code outside reviewed candidates", "delete",
             (first.replace("ghys", "xxxx"), second.replace("ghys", "xxxx")), "xxxx"),
        ):
            with self.subTest(case=case):
                self.http.rows.clear()
                self.http.writes.clear()
                self.replay.store.delete(self.replay.author)
                self.http.entries = [{"word": "改呀", "code": old_code, "type": "Phrase", "weight": 100}]
                if case == "new word already at code":
                    self.http.entries.append({"word": "盖亚", "code": "ghys", "type": "Phrase", "weight": 200})
                await B18RealToolTests_turn(self, "@喵喵\n" + "\n".join(lines), raw_operation(
                    op=operation, operands=["改呀" if operation == "delete" else "盖亚"], codes=[old_code],
                ))
                self.assertEqual(self.http.writes, [], self.replay.last_response)
                record = self.replay.store.get_record(self.replay.author)
                if case == "new word already at code" and record is not None:
                    self.assertIsInstance(record.state, PendingTrustedWordRecord)
                else:
                    self.assertIsNone(record, self.replay.last_response)
                await self.turn("确认", self.bot.last_id)
                self.assertEqual(self.http.writes, [], self.replay.last_response)
                self.assertEqual(self.http.rows, [])

    async def test_ordered_delete_add_with_live_candidate(self):
        from tests.helpers import raw_operation

        self.http.entries = [{"word": "改呀", "code": "ghys", "type": "Phrase", "weight": 100}]
        await self.bot.deliver(event=None, message="喵喵在。")
        await self.turn("加词 盖亚", self.bot.last_id, raw=raw_operation(
            op="add", operands=["盖亚"], codes=[],
        ))
        record = self.replay.store.get_record(self.replay.author)
        self.assertIsNotNone(record, self.replay.last_response)
        self.assertIsInstance(record.state, PendingAddWord)
        self.assertEqual(record.state.recommended_code, "ghyso")
        self.assertEqual(record.state.server_occupied_words["ghys"], ["改呀"])
        await self.turn("先删词“改呀”，然后加词“盖亚”", self.bot.last_id, raw=raw_operation(
            op="other", operands=[], codes=[],
        ))
        self.assertEqual(self.http.writes, [], self.replay.last_response)
        record = self.replay.store.get_record(self.replay.author)
        self.assertIsInstance(record.state, PendingToolConfirm, self.replay.last_response)
        self.assertIn("改呀", self.replay.last_response)
        self.assertIn("盖亚", self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        self.assertCountEqual(
            [(row["action"], row["word"], row["code"]) for row in self.http.rows],
            [("Delete", "改呀", "ghys"), ("Create", "盖亚", "ghys")],
            self.replay.last_response,
        )
        self.assertEqual(len(self.http.writes), 1)

    async def test_legacy_quoted_assent_cannot_consume_live_candidate(self):
        from tests.helpers import raw_operation

        for message in ("“加入”", "“加入” 谢谢", "- “加入”", "- 「加入」（改呀）", "- 「加入」（盖亚） 谢谢"):
            with self.subTest(message=message):
                self.replay.store.delete(self.replay.author)
                self.http.rows.clear()
                self.http.writes.clear()
                await self.bot.deliver(event=None, message="喵喵在。")
                await self.turn("加词 盖亚", self.bot.last_id, raw=raw_operation(op="add", operands=["盖亚"], codes=[]))
                prior = self.replay.store.get_record(self.replay.author)
                self.assertIsInstance(prior.state, PendingAddWord)
                with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}):
                    await self.turn(message, self.bot.last_id)
                self.assertEqual(self.http.writes, [])
                self.assertIs(self.replay.store.get_record(self.replay.author), prior)
                self.assertIn("引用或转述", self.replay.last_response)

    async def test_legacy_copied_suggestion_requires_exact_live_word(self):
        from tests.helpers import raw_operation
        from keytao_bot.utils.pending_confirmation import render_executable_suggestion

        self.http.entries = [{"word": "改呀", "code": "ghys", "type": "Phrase", "weight": 100}]
        suggestion = render_executable_suggestion("加入", words=("盖亚",))
        for message in (suggestion, suggestion.removeprefix("- ")):
            with self.subTest(message=message):
                self.replay.store.delete(self.replay.author)
                self.http.rows.clear()
                self.http.writes.clear()
                await self.bot.deliver(event=None, message="喵喵在。")
                await self.turn("加词 盖亚", self.bot.last_id, raw=raw_operation(op="add", operands=["盖亚"], codes=[]))
                pending = self.replay.store.get_record(self.replay.author).state
                self.assertIsInstance(pending, PendingAddWord)
                self.assertEqual(pending.recommended_code, "ghyso")
                with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}):
                    await self.turn(message, self.bot.last_id)
                self.assertEqual(len(self.http.writes), 1, self.replay.last_response)
                self.assertEqual([(row["word"], row["code"]) for row in self.http.rows], [("盖亚", "ghyso")])
                self.assertIn("已确认添加到草稿", self.replay.last_response)

    async def test_m3_02_compound_operations_keep_every_clause_and_vacated_slot(self):
        from tests.helpers import OfflineResponse, raw_operation, urlsplit

        for message in (
            "如果这样安排更合适。把「洋节」编码成ypjd，「杨杰」的编码改成 ypjdv。",
            "把「洋节」编码成ypjd，「杨杰」的编码改成 ypjdv。",
            "「杨杰」的编码改成 ypjdv，添加「洋节」ypjd。",
            "删除「梁文峰」，添加「梁文锋」",
        ):
            with self.subTest(message=message):
                self.http.rows.clear()
                self.http.writes.clear()
                self.replay.store.delete(self.replay.author)
                replacing = message.startswith("删除")
                old, new, code = ("梁文峰", "梁文锋", "lwfr") if replacing else ("杨杰", "洋节", "ypjd")
                self.http.entries = [{"word": old, "code": code, "type": "Phrase", "weight": 100}]
                greeting = await self.bot.deliver(event=None, message="喵喵在。")
                await self.turn(message, str(greeting["message_id"]), raw=raw_operation(
                    op="delete" if replacing else "recode", operands=[old],
                    codes=[] if replacing else ["ypjdv"], refers_to_pending=False, confidence="low",
                    note="also add the other word",
                ))
                self.assertEqual(self.http.writes, [], self.replay.last_response)
                self.assertIn(old, self.replay.last_response)
                self.assertIn(new, self.replay.last_response)
                await self.turn("确认", self.bot.last_id)
                expected = [("Delete", old, code), ("Create", new, code)]
                if not replacing:
                    expected.append(("Create", old, "ypjdv"))
                self.assertCountEqual([(row["action"], row["word"], row["code"]) for row in self.http.rows], expected,
                                      self.replay.last_response)
                self.assertEqual(len(self.http.writes), 1, self.replay.last_response)
                if not replacing:
                    self.http.rows = [row for row in self.http.rows if row["word"] != new]
                    await self.turn(f"加词「{new}」{code}。", self.bot.last_id, raw=raw_operation(
                        op="add", operands=[new], codes=[code], refers_to_pending=False,
                    ))
                    record = self.replay.store.get_record(self.replay.author)
                    if record is not None and isinstance(record.state, PendingToolConfirm):
                        await self.turn("确认", self.bot.last_id)
                    self.assertIn(("Create", new, code), [(row["action"], row["word"], row["code"]) for row in self.http.rows],
                                  self.replay.last_response)
        for message in (
            "杨杰编码改成 zzzz，添加洋节 ypjd",
            "杨杰编码改成 ypjdv，添加洋节 ypjd，删除梁文峰",
        ):
            with self.subTest(invalid=message):
                self.http.rows.clear()
                self.http.writes.clear()
                self.http.entries = [{"word": "杨杰", "code": "ypjd", "type": "Phrase", "weight": 100}]
                self.replay.store.delete(self.replay.author)
                greeting = await self.bot.deliver(event=None, message="喵喵在。")
                await self.turn(message, str(greeting["message_id"]), raw=raw_operation(
                    op="recode", operands=["杨杰"], codes=["ypjdv"], refers_to_pending=False, confidence="low",
                ))
                self.assertIsNone(self.replay.store.get_record(self.replay.author), self.replay.last_response)
                await self.turn("确认", self.bot.last_id)
                self.assertEqual(self.http.writes, [], self.replay.last_response)
        self.http.rows.clear()
        self.http.writes.clear()
        self.replay.store.delete(self.replay.author)
        greeting = await self.bot.deliver(event=None, message="喵喵在。")
        await self.turn("加词 洋节", str(greeting["message_id"]), raw=raw_operation(
            op="add", operands=["洋节"], codes=[], refers_to_pending=False,
        ))
        prior = self.replay.store.get_record(self.replay.author)
        self.assertIsNotNone(prior, self.replay.last_response)
        original_response = self.http._response

        def fail_pending(method, url, kwargs):
            if method == "GET" and urlsplit(url).path == "/api/batches":
                return OfflineResponse({"message": "pending lookup unavailable"}, 500)
            return original_response(method, url, kwargs)

        with patch.object(self.http, "_response", fail_pending):
            await self.turn("「杨杰」的编码改成 ypjdv，添加「洋节」ypjd。", self.bot.last_id, raw=raw_operation(
                op="recode", operands=["杨杰"], codes=["ypjdv"], refers_to_pending=False,
            ))
        self.assertIs(self.replay.store.get_record(self.replay.author), prior, self.replay.last_response)
        self.assertEqual(self.http.writes, [], self.replay.last_response)
        self.assertNotIn("将执行", self.replay.last_response)


if __name__ == "__main__":
    unittest.main()
