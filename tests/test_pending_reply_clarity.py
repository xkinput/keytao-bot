"""Pending-card refusals name the card; draft writes say they are not submitted yet."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests import test_state_machine as harness

from keytao_bot.harness.state import (
    DraftOperationCoordinator,
    MemoryConversationStateStore,
    PendingAddWord,
    PendingToolConfirm,
)

GENERIC = "当前还有待确认的操作，请先处理或取消，本次未写入。"
NOTE = "尚未提交，还不会进审核或生效；要提交就发「提交」。"
BATCH = "0b0c0d0e-0000-4000-8000-000000000001"
URL = f"https://keytao.vercel.app/batch/{BATCH}"
# 2026-12-09 15:55 UTC, the numbered multi-op message that hit the generic refusal.
INCIDENT = "1. 加词：示例\n2. 调整编码：荷马 hems"


def call(name, arguments):
    return SimpleNamespace(id="pr-" + name, type="function", function=SimpleNamespace(
        name=name, arguments=json.dumps(arguments, ensure_ascii=False),
    ))


def shift_state():
    return PendingToolConfirm("keytao_shift_phrase_code", {
        "word": "基督徒", "target_code": "jdt", "batch_id": "b1",
        "expected_content_version": 1, "confirmed_plan_digest": "a" * 64,
        "_pending_display": {"shiftPlan": {
            "word": "基督徒", "targetCode": "jdt",
            "currentState": [{"word": "超导体", "code": "jdt"}, {"word": "基督徒", "code": "jdtv"}],
            "proposedState": [{"word": "基督徒", "code": "jdt"}, {"word": "超导体", "code": "jdtv"}],
            "shifted": [{"word": "基督徒", "fromCode": "jdtv", "toCode": "jdt"},
                        {"word": "超导体", "fromCode": "jdt", "toCode": "jdtv"}],
        }},
    }, confirmation_source="server_warning")


def pointer_state():
    # Exactly the args chat_commands stores after a delivered draft write.
    return PendingToolConfirm("keytao_submit_batch", {
        "batch_id": BATCH, "_recent_own_write": True, "_recent_batch_ids": [BATCH],
        "_recent_written_items": [{"id": 6285, "action": "Delete", "word": "和马", "code": "hems", "type": "Phrase"}],
        "_recent_content_version": 3,
    }, confirmation_source="local_preview")


# (kind label, state, delivered card) for every pending kind that can block a turn.
CARDS = (
    ("选编码卡片", lambda: PendingAddWord("盖亚", "ghys", [("ghys", False), ("ghyso", False)]),
     "「盖亚」候选编码：\n1. ghys — 空位\n2. ghyso — 空位\n回复「加入」或「加入并提交」用推荐码，或「取消」。"),
    ("顺延调码确认", shift_state,
     "将执行：「基督徒」jdtv → jdt、「超导体」jdt → jdtv。\n回复「确认」执行，或「取消」。"),
    ("写入草稿确认", lambda: PendingToolConfirm("keytao_batch_add_to_draft", {"items": [
        {"action": "Change", "oldWord": "将人们", "word": "匠人们", "code": "jrmv"}]}),
     "批量替换：\n- 替换「将人们」→「匠人们」@ jrmv\n回复「确认」执行，或「取消」。"),
    ("删除确认", lambda: PendingToolConfirm("keytao_batch_remove_draft_items", {"expected_targets": [
        {"id": 7, "action": "Create", "word": "和马", "code": "hemsu", "type": "Phrase"}]}),
     "删除草稿条目：\n- 「和马」@ hemsu（新增/词组）\n回复「确认」执行，或「取消」。"),
    ("提交确认", lambda: PendingToolConfirm("keytao_submit_batch", {"batch_id": BATCH}),
     f"提交草稿：\n- 「和马」→ hems\n草稿地址：{URL}\n回复「确认」执行，或「取消」。"),
)


class PendingReplyClarityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.chat = harness.openai_chat_module
        self.commands = harness.chat_commands_module
        self.routing = harness.chat_routing_module
        self.store = MemoryConversationStateStore()
        self.memory = harness.ChatMemoryContext(
            platform="qq", user_id="342076716", space_type="group",
            space_id="10001", speaker_name="测试用户",
        )
        self.author = self.memory.conversation_address
        for context in (
            patch.dict(os.environ, {
                "KEYTAO_SEMANTIC_ROUTE_OPS": "pending_release,pending_answer,query,chat,help,direct_exec",
                "KEYTAO_SEMANTIC_SHADOW": "0",
            }),
            patch.object(self.chat, "OPENAI_API_KEY", "offline-key"),
            patch.object(self.chat, "conversation_state_store", self.store),
            patch.object(self.commands, "conversation_state_store", self.store),
            patch.object(self.chat, "draft_operation_coordinator", DraftOperationCoordinator()),
            patch.object(self.commands, "draft_operation_coordinator", DraftOperationCoordinator()),
            patch.object(self.chat, "remember_conversation"),
            patch.object(self.chat, "schedule_memory_compaction"),
            patch.object(self.chat, "build_reply_context", AsyncMock(return_value="")),
            patch.object(self.chat, "_finish_ai_chat_response", new_callable=AsyncMock),
            patch.object(self.chat, "_record_agent_tool_receipt"),
        ):
            context.start()
            self.addCleanup(context.stop)
        token = harness.begin_turn_metrics("qq", "group")
        self.addCleanup(harness.end_turn_metrics, token)

    def seed(self, state, card):
        self.store.set(self.author, state, owner_label="测试用户")
        self.store.bind_origin_prompt_digest(self.author, self.routing._prompt_capability_digest(card))
        return [{"role": "user", "content": "@喵喵 …"}, {"role": "assistant", "content": card}]

    async def blocked_write(self, history, *, released=True):
        """Run the production released-ticket model turn that tries a write."""
        client = harness._FakeClient([
            harness._FakeAIResponse("tool_calls", "", [call("keytao_shift_phrase_code", {"target_code": "hems", "word": "荷马"})]),
            harness._FakeAIResponse("stop", "已处理。"),
        ])
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text=INCIDENT, normalized_message_text=INCIDENT,
            conv_key=self.author, space_key=self.author.space_key,
            memory_context=self.memory, owner_label="测试用户", history=history,
        )
        ctx.command_intent_cache, ctx.command_intent_for = self.routing.command_intent_memoizer(
            ctx.message_text, ctx.normalized_message_text,
        )
        ctx.released_pending_turn = ctx.semantic_pending_released = released
        ctx.current_pending_record = self.store.get_record(self.author)
        with (
            patch.object(self.chat, "AsyncOpenAI", return_value=client),
            patch.object(self.chat, "get_history", return_value=history),
            patch.object(self.chat, "to_me", return_value=AsyncMock(return_value=True)),
        ):
            await self.chat._stage_generate_ai_response(ctx)
        return str(ctx.response)

    async def test_silent_submit_pointer_never_blocks_as_a_pending_card(self):
        """Root cause of the incident refusal: the post-write pointer was treated as a card."""
        history = self.seed(pointer_state(), f"✅ 已加入草稿：删除 和马 @ hems\n草稿地址：{URL}")
        response = await self.blocked_write(history)
        self.assertNotEqual(response, GENERIC)
        self.assertNotIn("待确认", response)
        # Past the pending gate: what remains is the message's own authorization verdict.
        self.assertIn("还没有核对出可执行的词条和编码；本次未写入", response)
        # The pointer survives, so a following 「提交」 still submits that batch.
        record = self.store.get_record(self.author)
        self.assertIsNotNone(record)
        self.assertIs(record.state.args.get("_recent_own_write"), True)
        self.assertEqual(record.state.args["batch_id"], BATCH)

    async def test_every_pending_kind_refusal_shows_owner_kind_and_card(self):
        for kind, make_state, card in CARDS:
            with self.subTest(kind=kind):
                self.store.delete(self.author)
                response = await self.blocked_write(self.seed(make_state(), card))
                self.assertNotEqual(response, GENERIC)
                self.assertIn(f"测试用户 的{kind}", response)
                self.assertIn(card, response)
                self.assertIn("「取消」", response)
                self.assertIn("本次未写入", response)

    async def test_card_missing_from_history_is_rendered_from_the_record(self):
        state = shift_state()
        self.store.set(self.author, state, owner_label="测试用户")
        response = await self.blocked_write([])
        self.assertIn("测试用户 的顺延调码确认", response)
        for fragment in ("基督徒", "超导体", "jdt", "jdtv", "「取消」"):
            self.assertIn(fragment, response)

    async def test_delivered_refusal_keeps_the_card_on_both_platforms(self):
        for platform in ("qq", "telegram"):
            with self.subTest(platform=platform):
                memory = harness.ChatMemoryContext(
                    platform=platform, user_id="342076716", space_type="group",
                    space_id="10001", speaker_name="测试用户",
                )
                address = memory.conversation_address
                _kind, make_state, card = CARDS[1]
                self.store.set(address, make_state(), owner_label="测试用户")
                record = self.store.get_record(address)
                refusal = self.chat._pending_block_reply(record, [{"role": "assistant", "content": card}])
                token = self.chat.current_draft_delivery_claims.set([])
                try:
                    delivered = self.chat._prepare_user_facing_reply(refusal, memory)
                finally:
                    self.chat.current_draft_delivery_claims.reset(token)
                print(f"\n[{platform}] refusal:\n{delivered}")
                self.assertIn("测试用户 的顺延调码确认", delivered)
                self.assertIn("「基督徒」jdtv → jdt", delivered)
                self.assertIn("回复「确认」执行，或「取消」。", delivered)


def write_receipt(items, user_id="342076716", platform="qq"):
    return {
        "platform": platform, "platformId": user_id, "operationKind": "draft_write",
        "fingerprint": "f-" + items[0]["word"], "toolName": "keytao_batch_add_to_draft", "batchId": BATCH,
        "writeReceipt": {"success": True, "batchId": BATCH, "batchUrl": URL, "contentVersion": 4,
                         "writtenItems": items, "updatedItems": []},
    }


def item(identity, word, code, action="Create"):
    return {"id": identity, "action": action, "word": word, "code": code, "type": "Phrase"}


WRITES = (
    ("加词", "✅ 已加入草稿：盖亚 ghys", [item(1, "盖亚", "ghys")], "加入"),
    ("删词", "✅ 已加入草稿：删除 和马 @ hems", [item(2, "和马", "hems", "Delete")], "删词 和马"),
    ("改码", "✅ 已加入草稿", [item(3, "荷马", "hemsi", "Delete"), item(4, "荷马", "hems")], "荷马 改为 hems"),
    ("前移", "✅ 操作已完成", [item(5, "基督徒", "jdtv", "Delete"), item(6, "基督徒", "jdt"),
                              item(7, "超导体", "jdt", "Delete"), item(8, "超导体", "jdtv")], "基督徒 前移"),
    ("顺延", "✅ 已按确认计划写入草稿", [item(9, "盖亚", "ghys"), item(10, "改呀", "ghys", "Delete"),
                                     item(11, "改呀", "ghyso")], "加入1，顺延"),
    ("复合", "✅ 已加入草稿", [item(12, "盖亚", "ghys"), item(13, "和马", "hems", "Delete")], "加词 盖亚，删词 和马"),
)


class UncommittedDraftNoteTests(unittest.TestCase):
    def setUp(self):
        self.chat = harness.openai_chat_module
        self.store = MemoryConversationStateStore()
        for context in (
            patch.object(self.chat, "conversation_state_store", self.store),
            patch.object(self.chat, "draft_operation_coordinator", DraftOperationCoordinator()),
        ):
            context.start()
            self.addCleanup(context.stop)

    def deliver(self, text, receipts, message, platform="qq"):
        memory = harness.ChatMemoryContext(
            platform=platform, user_id="342076716", space_type="group",
            space_id="10001", speaker_name="测试用户",
        )
        token = self.chat.current_draft_delivery_claims.set(receipts)
        turn = self.chat._current_turn_message.set(message)
        try:
            # Production prepares the same reply twice (history write, then send).
            return self.chat._prepare_user_facing_reply(
                self.chat._prepare_user_facing_reply(text, memory), memory,
            )
        finally:
            self.chat._current_turn_message.reset(turn)
            self.chat.current_draft_delivery_claims.reset(token)

    def test_each_write_kind_says_not_submitted_and_how(self):
        for kind, header, items, message in WRITES:
            for platform in ("qq", "telegram"):
                with self.subTest(kind=kind, platform=platform):
                    reply = self.deliver(header, [write_receipt(items, platform=platform)], message, platform)
                    if kind == "加词":
                        print(f"\n[{platform}] write:\n{reply}")
                    lines = reply.splitlines()
                    self.assertEqual(reply.count(NOTE), 1, reply)
                    note = next(i for i, line in enumerate(lines) if NOTE in line)
                    self.assertIn("草稿", lines[0] + lines[note])
                    link = next(i for i, line in enumerate(lines) if line.startswith("草稿地址："))
                    self.assertLess(note, link)
                    self.assertIn(BATCH, lines[link])

    def test_same_turn_submit_reports_submitted_without_the_note(self):
        receipts = [write_receipt([item(1, "盖亚", "ghys")]), {
            "platform": "qq", "platformId": "342076716", "operationKind": "draft_submit",
            "fingerprint": "s", "toolName": "keytao_submit_batch", "batchId": BATCH,
        }]
        reply = self.deliver("✅ 已加入草稿：盖亚 ghys", receipts, "加词 盖亚，加入并提交")
        self.assertIn("已提交审核", reply)
        self.assertNotIn(NOTE, reply)


if __name__ == "__main__":
    unittest.main()
