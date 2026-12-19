"""Pending-card refusals name the card; draft writes say they are not submitted yet."""

import functools
import json
import os
import socket
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests import test_state_machine as harness
from tests.test_semantic_parser import FakeClient, raw_operation
from eval.routing.replay_prod_cases import Replay

from keytao_bot.utils import intent_gate as gate

from keytao_bot.harness.state import (
    DraftOperationCoordinator,
    MemoryConversationStateStore,
    PendingAddWord,
    PendingToolConfirm,
    create_pending_trusted_word_record,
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

    def deliver(self, text, memory):
        token = self.chat.current_draft_delivery_claims.set([])
        try:
            return self.chat._prepare_user_facing_reply(text, memory)
        finally:
            self.chat.current_draft_delivery_claims.reset(token)

    async def test_repeated_refusals_keep_one_header_and_both_quotes_bind(self):
        _kind, make_state, card = CARDS[1]
        for platform in ("qq", "telegram"):
            with self.subTest(platform=platform):
                memory = harness.ChatMemoryContext(
                    platform=platform, user_id="342076716", space_type="group",
                    space_id="10001", speaker_name="测试用户",
                )
                address = memory.conversation_address
                self.store.set(address, make_state(), owner_label="测试用户")
                self.store.bind_origin_prompt_digest(address, self.routing._prompt_capability_digest(card))
                record = self.store.get_record(address)
                self.store.bind_origin_message_ids(record, ["100"])
                history, quotes = [{"role": "assistant", "content": card}], [("100", card)]
                for attempt in range(3):
                    delivered = self.deliver(self.chat._pending_block_reply(record, history), memory)
                    self.assertEqual(delivered.count("本次未写入："), 1, delivered)
                    self.assertTrue(delivered.endswith(card), delivered)
                    # QQ binds each delivered message id the same way it binds the card's.
                    bound = self.chat._pending_reply_record(delivered, memory)
                    if platform == "qq":
                        self.assertIs(bound, record)
                        self.chat._bind_pending_reply_message_ids(bound, {"message_id": f"10{attempt + 1}"})
                    history.append({"role": "assistant", "content": delivered})
                    quotes.append((f"10{attempt + 1}", delivered))
                self.assertEqual(record.origin_prompt_digest, self.routing._prompt_capability_digest(card))
                for message_id, text in quotes:
                    reference = harness.ReplyReferenceInfo(
                        is_reply=True, is_to_bot=True, text=text, message_id=message_id,
                    )
                    self.assertTrue(self.routing._verified_bot_reply_matches_record(reference, record), text)
                    # An unquoted answer checks the latest bot message the same way.
                    self.assertEqual(self.routing._prompt_capability_digest(text), record.origin_prompt_digest)

    async def test_records_without_answer_forms_never_offer_confirm(self):
        records = (
            ("context word", create_pending_trusted_word_record("和马", "hems", "Phrase"), ()),
            ("broken plan", PendingToolConfirm("keytao_understood_command", {"command_text": "加词 盖亚 ghys"}),
             ("测试用户 的指令确认", "加词 盖亚 ghys", "可回复「取消」。")),
            ("broken choice", PendingToolConfirm("keytao_choice_offer", {
                "_choice_reason": "「盖亚」已在词库", "options": [{"label": "A", "description": "保留 ghys"}]}),
             ("测试用户 的方案选择", "「盖亚」已在词库", "A. 保留 ghys", "可回复「取消」。")),
        )
        for name, state, fragments in records:
            with self.subTest(record=name):
                self.store.delete(self.author)
                self.store.set(self.author, state, owner_label="测试用户")
                response = self.chat._pending_block_reply(self.store.get_record(self.author), [])
                self.assertNotIn("「确认」", response)
                self.assertNotIn("待确认\n", response)
                self.assertIn("本次未写入", response)
                for fragment in fragments:
                    self.assertIn(fragment, response)

    async def test_quote_never_refuses_a_displacement_for_a_context_record(self):
        self.store.set(self.author, create_pending_trusted_word_record("和马", "hems", "Phrase"), owner_label="测试用户")
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text="顶替", normalized_message_text="顶替",
            conv_key=self.author, space_key=self.author.space_key,
            memory_context=self.memory, owner_label="测试用户", history=[],
            reply_reference=harness.ReplyReferenceInfo(
                is_reply=True, is_to_bot=True, text="Another unrelated bot message", message_id="999",
            ),
        )
        with (
            patch.object(self.commands, "parse_reviewed_displacement", return_value=object()),
            patch.object(self.commands, "try_handle_reviewed_displacement", AsyncMock(return_value="DISPLACED")),
        ):
            await self.chat._try_reviewed_operand_reply(ctx)
        self.assertEqual(ctx.response, "DISPLACED")

    def _restored_remainder_state(self):
        from keytao_bot.harness.state import _pending_add_word_payload

        candidates = [("fypo", True), ("fypoa", False), ("qypo", True), ("qypoa", False)]
        occupied = {"fypo": ["这一排"], "qypo": ["这一排"]}
        pending_word = PendingAddWord(
            word="遮阳篷",
            recommended_code="fypoa",
            candidates=candidates,
            occupied_words=occupied,
            server_candidates=candidates,
            server_occupied_words=occupied,
            code_remarks={"fypoa": "喵喵审词：读音 zhe yang peng", "qypoa": "喵喵审词：读音 zhe yang peng"},
            pronunciation_codes={code: "zhe yang peng" for code, _ in candidates},
            pronunciation_recommended_codes=["fypoa"],
            needs_manual_review=False,
            manual_review_reason="",
            phrase_type="Phrase",
        )
        return PendingToolConfirm("keytao_batch_add_to_draft", {
            "_reviewed_multi_word": True,
            "_query_words": ["遮阳篷"],
            "items": [{
                "action": "Create", "word": "遮阳篷", "code": "fypoa",
                "type": "Phrase", "remark": "喵喵审词：读音 zhe yang peng",
            }],
            "_candidate_scopes": [{
                "word": "遮阳篷",
                "candidates": json.loads(json.dumps(candidates)),
                "occupiedWords": occupied,
                "orderingAssessments": [],
                "reviewedState": json.loads(json.dumps(_pending_add_word_payload(pending_word))),
                "reviewedPrompt": (
                    "「遮阳篷」未收录：zhe yang peng，可自动通过（开放拼音数据）\n"
                    "1. fypo — 这一排\n2. fypoa — ✅推荐\n3. qypo — 这一排\n4. qypoa — 空位"
                ),
            }],
        }, confirmation_source="local_preview")

    async def test_restored_remainder_refusal_renders_live_card_instead_of_replaying_submit_receipt(self):
        """Dec 19 incident: a refusal must never replay an earlier RestoredCandidateReply receipt."""
        receipt = (
            "✅ 已提交审核，投票 0/3（引用本条回复「同意」）\n"
            f"草稿地址：{URL}"
        )
        self.store.set(self.author, self._restored_remainder_state(), owner_label="测试用户")
        self.store.bind_origin_prompt_digest(self.author, self.routing._prompt_capability_digest(receipt))
        record = self.store.get_record(self.author)
        history = [
            {"role": "assistant", "content": receipt},
            {"role": "user", "content": "颞下颌关节"},
            {"role": "assistant", "content": "「颞下颌关节」未收录：nie xia he guan jie，需管理员审核（读音待核）\nnxhj — ✅推荐"},
        ]

        refusal = self.chat._pending_block_reply(record, history, "这条回复未对应当前待确认操作")
        delivered = self.deliver(refusal, self.memory)

        self.assertNotIn("本次没有可核验的对应操作成功回执", delivered)
        self.assertNotIn("✅ 已提交审核", delivered)
        self.assertIn("这条回复未对应当前待确认操作（测试用户 的写入草稿确认），本次未写入：", delivered)
        self.assertIn("遮阳篷", delivered)
        self.assertIn("fypoa", delivered)
        self.assertIs(self.chat._pending_reply_record(delivered, self.memory), record)

    async def test_quoted_readonly_lookup_after_restored_remainder_refuses_with_remaining_card(self):
        """Quoting a preserved-card read-only lookup with bare 「加入并提交」 shows the live remainder card."""
        receipt = (
            "✅ 已提交审核，投票 0/3（引用本条回复「同意」）\n"
            f"草稿地址：{URL}"
        )
        readonly_lookup = (
            "「颞下颌关节」未收录：nie xia he guan jie，需管理员审核（读音待核）\n"
            "nxhj — ✅推荐\nnxhjv — 空位\nnxhjvv — 空位"
        )
        self.store.set(self.author, self._restored_remainder_state(), owner_label="测试用户")
        self.store.bind_origin_prompt_digest(self.author, self.routing._prompt_capability_digest(receipt))
        record = self.store.get_record(self.author)
        history = [
            {"role": "assistant", "content": receipt},
            {"role": "user", "content": "颞下颌关节"},
            {"role": "assistant", "content": readonly_lookup},
        ]
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text="加入并提交", normalized_message_text="加入并提交",
            conv_key=self.author, space_key=self.author.space_key,
            memory_context=self.memory, owner_label="测试用户", history=history,
            reply_reference=harness.ReplyReferenceInfo(
                is_reply=True, is_to_bot=True, text=readonly_lookup, message_id="1169178585",
            ),
        )

        handled = await self.chat._try_bound_pending_reply(ctx)
        self.assertFalse(handled)
        self.assertIsNotNone(ctx.scoped_pending_response)
        delivered = self.deliver(ctx.scoped_pending_response, self.memory)
        self.assertNotIn("本次没有可核验的对应操作成功回执", delivered)
        self.assertIn("遮阳篷", delivered)
        self.assertIn("fypoa", delivered)
        self.assertIs(self.store.get_record(self.author), record)

    async def test_restored_candidate_vote_receipt_preserves_skipped_and_unselected_notices(self):
        """Compacting a submitted receipt into a vote prompt must keep remainder notices visible."""
        from keytao_bot.utils import community_vote
        from keytao_bot.utils.pending_confirmation import RestoredCandidateReply
        from keytao_bot.utils.reply_copy import community_vote_receipt_matches

        self.store.set(self.author, self._restored_remainder_state(), owner_label="测试用户")
        record = self.store.get_record(self.author)
        raw = RestoredCandidateReply(
            "✅ 批次已提交审核。\n"
            f"草稿地址：{URL}\n"
            "遮阳篷 2（fypo）已有「这一排」，未加入。\n"
            "要顶替请回复「遮阳篷 2，顶替 这一排」\n"
            "未选择：「遮阳篷」；这些词本次未添加。",
            record=record,
        )
        vote_data = {
            "success": True, "batchId": BATCH, "batchUrl": URL, "contentVersion": 2,
            "snapshotItems": [{"action": "Create", "word": "占位符", "code": "qwfii", "type": "Phrase"}],
        }
        pending_token = community_vote._pending_receipts.set([vote_data])
        claims_token = self.chat.current_draft_delivery_claims.set([{
            "platform": "qq", "platformId": self.author.actor_id,
            "operationKind": "draft_submit", "batchId": BATCH, "autoApproved": False,
        }])
        try:
            with patch.dict(os.environ, {"KEYTAO_COMMUNITY_VOTE": "1"}):
                delivered = self.chat._prepare_user_facing_reply(raw, self.memory)
        finally:
            self.chat.current_draft_delivery_claims.reset(claims_token)
            community_vote._pending_receipts.reset(pending_token)

        self.assertIn("✅ 已提交审核，投票 0/3（引用本条回复「同意」）", delivered)
        self.assertTrue(community_vote_receipt_matches(
            delivered, self.chat.render_platform_public_links(URL, "qq"),
        ), delivered)
        self.assertIn("遮阳篷 2（fypo）已有「这一排」，未加入。", delivered)
        self.assertIn("要顶替请回复「遮阳篷 2，顶替 这一排」", delivered)
        self.assertIn("未选择：「遮阳篷」；这些词本次未添加。", delivered)

    async def new_write(self, message, *, released_for_new_command=True, record=None, nonwrite_route="", history=None):
        """A turn the semantic route released to the model, which then tries a write."""
        client = harness._FakeClient([
            harness._FakeAIResponse("tool_calls", "", [call("keytao_create_phrase", {"word": "盖亚", "code": "ghys"})]),
            harness._FakeAIResponse("stop", "已处理。"),
        ])
        ctx = self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text=message, normalized_message_text=message,
            conv_key=self.author, space_key=self.author.space_key,
            memory_context=self.memory, owner_label="测试用户", history=history or [{"role": "assistant", "content": CARDS[1][2]}],
        )
        ctx.command_intent_cache, ctx.command_intent_for = self.routing.command_intent_memoizer(message, message)
        ctx.released_pending_turn = ctx.semantic_pending_released = True
        ctx.released_for_new_command = released_for_new_command
        ctx.semantic_nonwrite_route = nonwrite_route
        ctx.current_pending_record = record or self.store.get_record(self.author)
        tool = AsyncMock(return_value={"success": False, "message": "offline"})
        claims = self.chat.current_draft_delivery_claims.set([])
        try:
            with (
                patch.object(self.chat, "AsyncOpenAI", return_value=client),
                patch.object(self.chat, "get_history", return_value=ctx.history),
                patch.object(self.commands.tool_executor, "_invoke_effective_tool", tool),
            ):
                await self.chat._stage_generate_ai_response(ctx)
            delivered = self.chat._prepare_user_facing_reply(str(ctx.response), self.memory)
        finally:
            self.chat.current_draft_delivery_claims.reset(claims)
        return delivered, tool

    async def test_new_write_command_voids_the_card_and_runs(self):
        _kind, make_state, card = CARDS[1]
        self.seed(make_state(), card)
        with patch.object(gate, "_logger") as logger:
            delivered, tool = await self.new_write("加词 盖亚 ghys")
        self.assertIn("[rule_usage] rule=G8.new_write_replaces_ticket outcome=rewrite",
                      [entry.args[0] for entry in logger.info.call_args_list])
        self.assertIsNone(self.store.get_record(self.author))
        self.assertEqual([entry.args[0] for entry in tool.await_args_list], ["keytao_create_phrase"])
        self.assertTrue(delivered.startswith("之前那张顺延调码确认（将执行：「基督徒」jdtv → jdt…）已作废。\n"), delivered)
        self.assertNotIn("本次未写入：", delivered)
        print(f"\n[qq] replaced:\n{delivered}")

    async def test_card_survives_what_is_not_a_new_write_command(self):
        _kind, make_state, card = CARDS[1]
        cases = (
            ("confirm form", "确认并提交", True),   # the card's own confirm-and-submit answer
            ("cancel form", "撤销", True),           # answers the card like 取消
            ("named confirm", "确认顺延", True),     # names this card's operation
            ("question", "荷马怎么打？", True),
            ("chat route", "加词 盖亚 ghys", False),  # released as a question/chat, not a new command
        )
        for name, message, flagged in cases:
            with self.subTest(case=name):
                self.store.delete(self.author)
                self.seed(make_state(), card)
                record = self.store.get_record(self.author)
                delivered, tool = await self.new_write(message, released_for_new_command=flagged)
                self.assertIs(self.store.get_record(self.author), record)
                self.assertNotIn("已作废", delivered)
                tool.assert_not_awaited()

    async def test_new_write_never_voids_another_users_card(self):
        _kind, make_state, card = CARDS[1]
        other = harness.ChatMemoryContext(
            platform="qq", user_id="other-user", space_type="group", space_id="10001", speaker_name="别人",
        ).conversation_address
        self.store.set(other, make_state(), owner_label="别人")
        theirs = self.store.get_record(other)
        delivered, _tool = await self.new_write("加词 盖亚 ghys", record=theirs)
        self.assertIs(self.store.get_record(other), theirs)
        self.assertIsNone(theirs.execution_id or None)
        self.assertNotIn("已作废", delivered)

    async def test_fast_path_command_voids_the_card_and_says_so_even_when_it_fails(self):
        _kind, make_state, card = CARDS[1]
        for message, raw, writes in (
            ("加词 午时 wj", raw_operation(op="add", operands=["午时"], codes=["wj"]), [("keytao_create_phrase", "午时")]),
            ("清空草稿", raw_operation(op="draft_clear", operands=[], codes=[]), []),  # the clear itself fails
        ):
            with self.subTest(message=message):
                replay = Replay({
                    "sender": "owner", "candidate_facts": {"午时": {"recommended": "wj", "codes": ["wj", "wja"], "pinyin": "wu shi"}},
                    "draft": [{"action": "Create", "word": "发薪日", "code": "fxra", "type": "Phrase"}],
                    "live_ticket": {"type": "tool", "function_name": "keytao_shift_phrase_code", "args": make_state().args, "prompt": card},
                }, harness, FakeClient)
                with ExitStack() as stack:
                    for context in replay.patches():
                        stack.enter_context(context)
                    stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("Offline only")))
                    logger = stack.enter_context(patch.object(gate, "_logger"))
                    stack.enter_context(patch.dict(gate._SEEN_BY_TURN, clear=True))
                    await replay.seed()
                    claims = self.chat.current_draft_delivery_claims.set([])
                    try:
                        await replay.turn({"message": message, "to_me": True}, raw)
                        delivered = self.chat._prepare_user_facing_reply(replay.last_response, replay.memory)
                    finally:
                        self.chat.current_draft_delivery_claims.reset(claims)
                self.assertIsNone(replay.store.get_record(replay.author))
                self.assertIn("[rule_usage] rule=G8.new_write_replaces_ticket outcome=rewrite",
                              [entry.args[0] for entry in logger.info.call_args_list])
                self.assertTrue(delivered.startswith("之前那张顺延调码确认（将执行：「基督徒」jdtv → jdt…）已作废。\n"), delivered)
                self.assertEqual([(name, args.get("word")) for name, args in replay.writes], writes)
                print(f"\n[qq] fast path {message}:\n{delivered}")

    async def test_card_after_a_void_notice_still_answers_plain_and_quoted(self):
        _kind, make_state, card = CARDS[1]
        for quoted in (False, True):
            with self.subTest(quoted=quoted):
                replay = Replay({
                    "sender": "owner", "dictionary": [{"word": "荷马", "code": "hems", "type": "Phrase"}],
                    "live_ticket": {"type": "tool", "function_name": "keytao_shift_phrase_code", "args": make_state().args, "prompt": card},
                }, harness, FakeClient)

                def remember(key, memory, message, response, replay=replay):
                    # As remember_conversation does: history keeps the delivered reply.
                    replay.history.extend([{"role": "user", "content": message}, {
                        "role": "assistant", "content": self.chat._prepare_user_facing_reply(str(response), memory),
                    }])

                with ExitStack() as stack:
                    for context in replay.patches():
                        stack.enter_context(context)
                    stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("Offline only")))
                    stack.enter_context(patch.object(self.chat, "remember_conversation", side_effect=remember))
                    await replay.seed()
                    claims = self.chat.current_draft_delivery_claims.set([])
                    try:
                        await replay.turn({"message": "把荷马顺延到hems", "to_me": True}, raw_operation(
                            op="move", operands=["荷马"], codes=["hems"], confidence="medium"))
                        delivered = self.chat._prepare_user_facing_reply(replay.last_response, replay.memory)
                    finally:
                        self.chat.current_draft_delivery_claims.reset(claims)
                    replacement = replay.store.get_record(replay.author)
                    self.assertEqual(delivered.splitlines()[0], "之前那张顺延调码确认（将执行：「基督徒」jdtv → jdt…）已作废。")
                    self.assertEqual(replacement.state.function_name, "keytao_understood_command")
                    self.assertEqual(replacement.origin_prompt_digest, self.chat._chat_routing._prompt_capability_digest(delivered))
                    replay.prompt = delivered  # what the author sees, and quotes
                    replay.calls.clear()
                    await replay.turn({"message": "确认", "to_me": True, **({"quote_target": "ticket"} if quoted else {})},
                                      raw_operation(op="confirm", operands=[], codes=[], refers_to_pending=True))
                self.assertIsNot(replay.store.get_record(replay.author), replacement)
                self.assertIn("keytao_list_draft_items", [name for name, _args in replay.calls])

    async def test_chat_never_voids_the_card_even_when_it_reads_like_a_write(self):
        message = "喵喵 删了吧哈哈"  # keyword-only (not @), reads like a write, the model reads chat
        self.assertTrue(self.chat.message_authorizes_mutation(message))
        _kind, make_state, card = CARDS[1]
        # Whole route: the tool-free conversation route answers it and the card stays.
        replay = Replay({
            "sender": "owner",
            "live_ticket": {"type": "tool", "function_name": "keytao_shift_phrase_code", "args": make_state().args, "prompt": card},
        }, harness, FakeClient)

        class Model(harness._FakeClient):
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        model = Model([harness._FakeAIResponse("stop", "哈哈，那就先放着。")])
        core = self.chat.get_ai_response_core  # the real one, under Replay's stub
        with ExitStack() as stack:
            for context in replay.patches():
                stack.enter_context(context)
            stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("Offline only")))
            stack.enter_context(patch.object(self.chat, "get_ai_response_core", core))
            stack.enter_context(patch.object(self.chat, "AsyncOpenAI", return_value=model))
            logger = stack.enter_context(patch.object(gate, "_logger"))
            await replay.seed()
            claims = self.chat.current_draft_delivery_claims.set([])
            try:
                await replay.turn({"message": message, "to_me": False}, raw_operation(op="chat", operands=[], codes=[], frame="none"))
                delivered = self.chat._prepare_user_facing_reply(replay.last_response, replay.memory)
            finally:
                self.chat.current_draft_delivery_claims.reset(claims)
        self.assertEqual(delivered, "哈哈，那就先放着。")
        self.assertEqual([call.get("tools") for call in model.completions.calls], [None])
        self.assertIs(replay.store.get_record(replay.author), replay.prior_record)
        self.assertNotIn("[rule_usage] rule=G8.new_write_replaces_ticket outcome=rewrite",
                         [entry.args[0] for entry in logger.info.call_args_list])
        # The G8 entry itself: a conversation-only turn never voids, even when released as new.
        self.seed(make_state(), card)
        record = self.store.get_record(self.author)
        with patch.object(gate, "_logger") as logger:
            delivered, tool = await self.new_write(message, nonwrite_route="chat")
        self.assertIs(self.store.get_record(self.author), record)
        self.assertNotIn("已作废", delivered)
        self.assertNotIn("[rule_usage] rule=G8.new_write_replaces_ticket outcome=rewrite",
                         [entry.args[0] for entry in logger.info.call_args_list])
        tool.assert_not_awaited()

    async def test_new_write_never_voids_an_executing_card(self):
        _kind, make_state, card = CARDS[1]
        self.seed(make_state(), card)
        record = self.store.get_record(self.author)
        self.assertTrue(self.store.begin_execution(record))
        delivered, tool = await self.new_write("加词 盖亚 ghys")
        self.assertIs(self.store.get_record(self.author), record)
        self.assertIn("正在执行（测试用户 的顺延调码确认）", delivered)
        self.assertNotIn("已作废", delivered)
        tool.assert_not_awaited()

    async def test_new_write_keeps_a_live_submit_card_and_refuses_the_write(self):
        """Submit cards keep their own path, as chat_commands._void_card_for_new_command does."""
        kind, make_state, card = CARDS[4]
        record_history = self.seed(make_state(), card)
        record = self.store.get_record(self.author)
        with patch.object(gate, "_logger") as logger:
            delivered, tool = await self.new_write("加词 盖亚 ghys", history=record_history)
        self.assertIs(self.store.get_record(self.author), record)
        self.assertFalse(record.execution_id)
        self.assertNotIn("已作废", delivered)
        self.assertNotIn("[rule_usage] rule=G8.new_write_replaces_ticket outcome=rewrite",
                         [entry.args[0] for entry in logger.info.call_args_list])
        tool.assert_not_awaited()
        self.assertIn(f"测试用户 的{kind}", delivered)
        self.assertIn(card.split("\n草稿地址")[0], delivered)  # delivery rewrites the link host
        self.assertIn("本次未写入", delivered)

    async def test_turn_that_cannot_write_never_voids_the_card(self):
        """W6: an image turn cannot write, so voiding there would lose the card and write nothing."""
        _kind, make_state, card = CARDS[1]
        history = self.seed(make_state(), card)
        record = self.store.get_record(self.author)
        client = harness._FakeClient([
            harness._FakeAIResponse("tool_calls", "", [call("keytao_create_phrase", {"word": "盖亚", "code": "ghys"})]),
            harness._FakeAIResponse("stop", "已处理。"),
        ])
        tool = AsyncMock(return_value={"success": False, "message": "offline"})
        with (
            patch.object(self.chat, "AsyncOpenAI", return_value=client),
            patch.object(self.commands.tool_executor, "_invoke_effective_tool", tool),
            patch.object(gate, "_logger") as logger,
        ):
            await self.chat.get_ai_response_core(
                "加词 盖亚 ghys", "qq", self.author.actor_id, history, "", self.memory,
                visual_context="图片文字：加词 盖亚 ghys", visual_image_count=1,
                preserve_pending=True, preserved_record=record, released_for_new_command=True,
            )
        self.assertIs(self.store.get_record(self.author), record)
        self.assertFalse(record.execution_id)
        self.assertNotIn("[rule_usage] rule=G8.new_write_replaces_ticket outcome=rewrite",
                         [entry.args[0] for entry in logger.info.call_args_list])
        tool.assert_not_awaited()

    async def test_executing_record_says_it_is_running_not_how_to_confirm(self):
        _kind, make_state, card = CARDS[1]
        history = self.seed(make_state(), card)
        record = self.store.get_record(self.author)
        self.assertTrue(self.store.begin_execution(record))
        response = self.chat._pending_block_reply(record, history)
        self.assertIn("正在执行（测试用户 的顺延调码确认）", response)
        self.assertIn("「基督徒」jdtv → jdt", response)
        self.assertNotIn("「确认」", response)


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

    def test_warning_that_mentions_the_dictionary_keeps_the_note(self):
        reply = self.deliver(
            "✅ 已加入草稿：盖亚 ghys\n⚠️ 「盖亚」已入库，编码重复",
            [write_receipt([item(1, "盖亚", "ghys")])], "加词 盖亚 ghys",
        )
        self.assertEqual(reply.count(NOTE), 1, reply)

    def test_no_write_or_skipped_only_adds_no_note(self):
        for name, extra in (("noWrite", {"noWrite": True}), ("skipped", {"skipped": [{"word": "盖亚", "reason": "duplicate"}]})):
            with self.subTest(result=name):
                receipt = write_receipt([item(1, "盖亚", "ghys")])
                receipt["writeReceipt"].update(writtenItems=[], **extra)
                reply = self.deliver("ℹ️ 草稿里已有「盖亚」ghys，未重复写入。", [receipt], "加词 盖亚")
                self.assertNotIn(NOTE, reply)
                self.assertNotIn("已写入草稿", reply)

    def test_unverified_claim_with_live_card_states_pending_reminder_idempotently(self):
        address = self.chat.ConversationAddress.group("qq", "10001", "342076716")
        add_card = self.chat.PendingAddWord(
            word="翔安", recommended_code="xxxfoo", candidates=[("xxxf", True), ("xxxfoo", False)],
        )
        try:
            for state, expected_reminder in (
                (add_card, "翔安 的选码卡仍待确认。"),
                (shift_state(), "顺延调码确认仍待确认。"),
            ):
                self.chat.conversation_state_store.delete(address)
                self.chat.conversation_state_store.set(
                    address, state, space_key=address.space_key, owner_label="测试用户",
                )
                record = self.chat.conversation_state_store.get_record(address)
                for fake in ("好的，已为你提交。", "好的，已经顺延了。", "已为你将「翔安」编码改为 xxxf。"):
                    with self.subTest(reminder=expected_reminder, fake=fake):
                        reply = self.deliver(fake, [], "提交")
                        self.assertEqual(
                            reply,
                            f"本次没有可核验的对应操作成功回执，无法确认操作已完成；请查看草稿核对。\n{expected_reminder}",
                        )
                        self.assertIs(self.chat.conversation_state_store.get_record(address), record)
        finally:
            self.chat.conversation_state_store.delete(address)


if __name__ == "__main__":
    unittest.main()


from tests import test_intent_batch_a as batch_a  # module import: its TestCases are not re-collected here

# 12-06 06:07: the author quoted a bot message that is not the live card (QQ id 999) and said 「提交」.
OTHER_BOT_MESSAGE = "草稿里有 1 条待提交：\n- 新增「义举」@ ykjl\n要提交就发「提交」。"


class QuotedSubmitTests(unittest.IsolatedAsyncioTestCase):
    """Quoting another bot message and saying 「提交」 submits the author's own draft.

    Real keytao-draft, lookup and review tools; only HTTP and the semantic parse are fake.
    """
    setUp = batch_a.XiangAnReplyTests.setUp
    seed = batch_a.XiangAnReplyTests.seed
    tearDown = batch_a.B18RealToolTests_tearDown

    def own_row(self):
        self.http.rows.append({"action": "Create", "word": "义举", "code": "ykjl", "type": "Phrase",
                               "id": 1, "status": "Pending", "weight": 100, "needsManualReview": False})
        self.http.version = 1

    async def quoted(self, message, *, message_id="999", quote=OTHER_BOT_MESSAGE, mentioned=(), is_to_bot=True, sender_id=""):
        chat, sent = self.replay.chat, []
        before = set(chat.background_draft_tasks)
        real_ref = harness.ReplyReferenceInfo

        async def deliver(bot, event, user_id, memory, text, *args, **kwargs):
            sent.append(chat._prepare_user_facing_reply(text, memory))
            return True

        def reference(*_args, **_kwargs):
            return real_ref(
                is_reply=True, is_to_bot=is_to_bot, text=quote,
                message_id=message_id, mentioned_user_ids=mentioned, sender_id=sender_id,
            )

        with (
            patch.object(harness, "ReplyReferenceInfo", side_effect=reference),
            patch.object(chat, "_send_event_response", side_effect=deliver),
            patch.object(chat, "_finish_ai_chat_response", side_effect=deliver),
            # The background submit remembers with a generation token and sends only when that succeeds.
            patch.object(chat, "remember_conversation",
                         side_effect=lambda *args, **_kwargs: self.replay.remember(*args) or True),
        ):
            await self.replay.turn({"message": message, "to_me": True, "quote_target": quote or " "},
                                   raw_operation(op="draft_submit", operands=[], codes=[]))
            for task in chat.background_draft_tasks - before:
                await task
        if sent:
            self.replay.last_response = sent[-1]
            return "\n".join(sent)
        return str(self.replay.last_response)

    def assert_card_kept(self, response):
        record = self.replay.store.get_record(self.replay.author)
        self.assertIs(record, self.ticket_record, response)
        self.assertFalse(record.execution_id, response)
        self.assertNotIn("已作废", response)

    async def test_incident_quoted_submit_submits_own_draft_and_keeps_add_card(self):
        from keytao_bot.utils.reply_copy import community_vote_receipt_matches

        for vote in ("0", "1"):
            with self.subTest(community_vote=vote), patch.dict(os.environ, {"KEYTAO_COMMUNITY_VOTE": vote}):
                self.http.rows.clear()
                self.http.writes.clear()
                self.http.submissions = 0
                self.replay.store.delete(self.replay.author)
                self.seed()
                self.own_row()
                response = await self.quoted("提交")
                print(f"\n[qq] quoted 提交 (vote={vote}):\n{response}")
                self.assertNotIn("未对应", response)
                self.assertEqual(self.http.submissions, 1, response)
                self.assertEqual([path for path, _body in self.http.writes], ["/api/bot/batches/offline-batch/submit"], response)
                self.assert_card_kept(response)
                self.assertEqual(response.count("翔安 的选码卡仍待确认。"), 1, response)
                if vote == "1":
                    self.assertTrue(
                        community_vote_receipt_matches(response, "https://keytao.rea.ink/batch/offline-batch"),
                        response,
                    )
                self.replay.client.create.assert_not_awaited()  # a closed command: no model call, as in production
                follow_up = self.replay.chat._prepare_user_facing_reply("普通回复。", self.replay.memory)
                self.assertNotIn("仍待确认", follow_up)

    def pointer(self):
        return PendingToolConfirm("keytao_submit_batch", {
            "batch_id": "offline-batch", "_recent_own_write": True, "_recent_batch_ids": ["offline-batch"],
            "_recent_written_items": [{"id": 1, "action": "Create", "word": "义举", "code": "ykjl", "type": "Phrase"}],
            "_recent_content_version": 1,
        }, confirmation_source="local_preview")

    async def unquoted(self, message):
        before = set(self.replay.chat.background_draft_tasks)
        await self.replay.turn({"message": message, "to_me": True}, raw_operation(op="draft_submit", operands=[], codes=[]))
        for task in self.replay.chat.background_draft_tasks - before:
            await task
        return self.replay.last_response

    async def test_current_card_outsider_and_unquoted_submit_are_unchanged(self):
        """Pinned on 3461189: only the quote of a message other than the author's card changed."""
        submit_card = lambda: PendingToolConfirm("keytao_submit_batch", {"batch_id": "offline-batch"})
        for kind, make, how, submitted, kept in (
            ("add", None, "current", 1, False),     # the card's own quote: replaced as a new command
            ("add", None, "unquoted", 1, False),
            ("pointer", self.pointer, "current", 1, False),
            ("pointer", self.pointer, "unquoted", 1, False),
            ("pointer", self.pointer, "outsider", 0, True),
            ("submit card", submit_card, "current", 1, True),
            ("submit card", submit_card, "unquoted", 1, True),
            ("submit card", submit_card, "outsider", 0, True),
        ):
            with self.subTest(record=kind, quote=how):
                self.http.rows.clear()
                self.http.writes.clear()
                self.http.submissions = 0
                self.own_row()
                if make is None:
                    self.replay.store.delete(self.replay.author)
                    self.seed()
                else:
                    self.reseed(make())
                card = self.ticket_record
                if how == "current":
                    response = await self.quoted("提交", message_id=batch_a.CARD_MESSAGE_ID,
                                                 quote=self.card if make is None else "提交草稿")
                elif how == "outsider":  # the quoted bot message names another user's card
                    response = await self.quoted("提交", mentioned=("other-user",))
                else:
                    response = await self.unquoted("提交")
                self.assertEqual(self.http.submissions, submitted, response)
                self.assertEqual(self.replay.store.get_record(self.replay.author) is card, kept, response)
                self.assertNotIn("仍待确认", response)
                if how == "outsider":
                    self.assertIn("这条回复未对应当前待确认操作", response)
                if kind == "add":
                    self.assertIn("已作废", response)

    def reseed(self, state):
        store = self.replay.store
        store.delete(self.replay.author)
        self.assertTrue(store.set(self.replay.author, state, owner_label="Offline owner"))
        record = self.ticket_record = store.get_record(self.replay.author)
        self.assertTrue(store.bind_origin_message_ids(record, [batch_a.CARD_MESSAGE_ID]))
        return record

    async def test_incident_quoted_submit_with_live_submit_ticket(self):
        for name, state in (
            ("recent write pointer", self.pointer()),
            ("submit card", PendingToolConfirm("keytao_submit_batch", {"batch_id": "offline-batch"})),
        ):
            with self.subTest(record=name):
                self.http.rows.clear()
                self.http.writes.clear()
                self.http.submissions = 0
                self.own_row()
                self.reseed(state)
                response = await self.quoted("提交")
                print(f"\n[qq] quoted 提交 with {name}:\n{response}")
                self.assertNotIn("未对应", response)
                self.assertEqual(self.http.submissions, 1, response)
                # As an unquoted 「提交」 leaves it: the pointer is consumed, a submit card stays.
                self.assertEqual(self.replay.store.get_record(self.replay.author) is self.ticket_record,
                                 name == "submit card", response)
                self.assertNotIn("仍待确认", response)

    async def test_quoted_other_human_message_submit_is_refused(self):
        for name, make in (("add card", None), ("recent write pointer", self.pointer)):
            with self.subTest(record=name):
                self.http.rows.clear()
                self.http.writes.clear()
                self.http.submissions = 0
                self.own_row()
                if make is None:
                    self.replay.store.delete(self.replay.author)
                    self.seed()
                else:
                    self.reseed(make())
                card = self.ticket_record
                response = await self.quoted(
                    "提交", message_id="776", quote="路人甲发的一条普通群消息",
                    is_to_bot=False, sender_id="other-human",
                )
                self.assertEqual(self.http.submissions, 0, response)
                self.assertEqual(self.http.writes, [], response)
                self.assertIs(self.replay.store.get_record(self.replay.author), card, response)
                self.assertFalse(card.execution_id, response)
                self.assertIn("这条回复未对应当前待确认操作", response)

    async def test_quoted_qq_get_msg_failure_submit_fails_closed(self):
        for name, make in (("add card", None), ("recent write pointer", self.pointer)):
            with self.subTest(record=name):
                self.http.rows.clear()
                self.http.writes.clear()
                self.http.submissions = 0
                self.own_row()
                if make is None:
                    self.replay.store.delete(self.replay.author)
                    self.seed()
                else:
                    self.reseed(make())
                card = self.ticket_record
                response = await self.quoted("提交", message_id="777", quote="", is_to_bot=False, mentioned=())
                self.assertEqual(self.http.submissions, 0, response)
                self.assertEqual(self.http.writes, [], response)
                self.assertIs(self.replay.store.get_record(self.replay.author), card, response)
                self.assertFalse(card.execution_id, response)
                self.assertIn("这条回复未对应当前待确认操作", response)

    async def test_quoted_other_users_live_bot_card_without_mentions_is_refused(self):
        other = harness.ConversationAddress.group(
            self.replay.author.platform, self.replay.author.space_id, "other-user",
        )
        other_state = PendingAddWord(
            "盖亚", "ghys", [("ghys", False)], server_candidates=[("ghys", False)],
        )
        for binding in ("message_id", "digest_only"):
            for name, make in (("add card", None), ("recent write pointer", self.pointer)):
                with self.subTest(binding=binding, record=name):
                    self.http.rows.clear()
                    self.http.writes.clear()
                    self.http.submissions = 0
                    self.own_row()
                    self.replay.store.delete(other)
                    self.assertTrue(self.replay.store.set(
                        other, other_state, space_key=self.replay.author.space_key, owner_label="Other user",
                    ))
                    other_record = self.replay.store.get_record(other)
                    other_card = self.replay.chat._render_live_single_candidate_record(other_record)
                    self.assertTrue(other_card)
                    if binding == "message_id":
                        self.assertTrue(self.replay.store.bind_origin_message_ids(other_record, ["888"]))
                    else:
                        self.assertTrue(self.replay.store.bind_origin_prompt_digest(
                            other, self.replay.chat._prompt_capability_digest(other_card),
                        ))
                    if make is None:
                        self.replay.store.delete(self.replay.author)
                        self.seed()
                    else:
                        self.reseed(make())
                    own_card = self.ticket_record
                    response = await self.quoted(
                        "提交", message_id="888" if binding == "message_id" else "",
                        quote=other_card, is_to_bot=True, mentioned=(),
                    )
                    self.assertEqual(self.http.submissions, 0, response)
                    self.assertEqual(self.http.writes, [], response)
                    self.assertIs(self.replay.store.get_record(self.replay.author), own_card, response)
                    self.assertFalse(own_card.execution_id, response)
                    self.assertIs(self.replay.store.get_record(other), other_record, response)
                    self.assertFalse(other_record.execution_id, response)
                    self.assertIn("这条回复未对应当前待确认操作", response)
        self.replay.store.delete(other)

    async def test_foreground_queue_failure_preserves_failure_notice_and_card_reminder(self):
        chat = self.replay.chat
        self.own_row()
        with patch.object(chat, "_schedule_background_draft_operation", return_value=False):
            response = await self.quoted("提交")
        self.assertEqual(self.http.submissions, 0, response)
        self.assert_card_kept(response)
        self.assertIn("后台任务启动失败；草稿未由本次后台任务提交", response)
        self.assertIn("翔安 的选码卡仍待确认。", response)
        self.assertNotIn("没找到要执行的操作", response)

        # Also verify clean state rollback when _stage_submit_current_draft returns False with no response.
        ctx = chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.replay.author.actor_id,
            normalized_message_text="提交", conv_key=self.replay.author,
            space_key=self.replay.author.space_key, memory_context=self.replay.memory,
        )
        ctx.semantic_pending_released = True
        original_intent = ctx.generic_command_intent
        self.assertFalse(await chat._submit_own_draft_beside_card(ctx, self.ticket_record))
        self.assertEqual(ctx.submit_reminder, "")
        self.assertEqual(ctx.generic_command_intent, original_intent)

    async def test_quoted_other_users_background_awaiting_confirmation_submit_is_refused(self):
        other = harness.ConversationAddress.group(
            self.replay.author.platform, self.replay.author.space_id, "other-user",
        )
        coordinator = self.replay.chat.draft_operation_coordinator
        cases = (
            (
                "submit_warning",
                "submit",
                PendingToolConfirm(
                    "keytao_submit_batch", {"batch_id": "other-batch"},
                    confirmation_source="server_warning",
                ),
                "提交草稿存在 1 项待人工确认警告：词条「盖亚」（ghys）需要人工复核。确认继续提交吗？",
            ),
            (
                "add_and_submit_warning",
                "add_and_submit",
                PendingToolConfirm(
                    "keytao_create_phrase", {"word": "盖亚", "code": "ghys"},
                    confirmation_source="server_warning",
                ),
                "词条「盖亚」（ghys）存在重码警告，确认继续加入并提交吗？",
            ),
        )
        try:
            for op_case, op_kind, other_pending, warning_prompt in cases:
                for name, make in (("add card", None), ("recent write pointer", self.pointer)):
                    with self.subTest(op_case=op_case, record=name):
                        self.http.rows.clear()
                        self.http.writes.clear()
                        self.http.submissions = 0
                        self.own_row()
                        self.replay.store.delete(other)
                        coordinator.clear(other)
                        op = coordinator.begin(other, op_kind)
                        self.assertIsNotNone(op)
                        self.assertTrue(coordinator.mark_awaiting_confirmation(
                            other, op.operation_id, other_pending, warning_prompt,
                        ))
                        if make is None:
                            self.replay.store.delete(self.replay.author)
                            self.seed()
                        else:
                            self.reseed(make())
                        own_card = self.ticket_record
                        response = await self.quoted(
                            "提交", message_id="", quote=op.prompt_text,
                            is_to_bot=True, mentioned=(),
                        )
                        self.assertEqual(self.http.submissions, 0, response)
                        self.assertEqual(self.http.writes, [], response)
                        self.assertIs(self.replay.store.get_record(self.replay.author), own_card, response)
                        self.assertFalse(own_card.execution_id, response)
                        live_op = coordinator.get(other)
                        self.assertIs(live_op, op, response)
                        self.assertEqual(live_op.status, "awaiting_confirmation", response)
                        self.assertEqual(live_op.pending_state, other_pending, response)
                        self.assertIn("这条回复未对应当前待确认操作", response)
        finally:
            coordinator.clear(other)

    async def test_quoted_other_users_reviewed_add_card_text_without_digest_or_id_is_refused(self):
        other = harness.ConversationAddress.group(
            self.replay.author.platform, self.replay.author.space_id, "other-user",
        )
        gaia_payload = dict(batch_a.TICKET, word="盖亚")
        gaia_ticket = batch_a._pending_add_word_from_payload(batch_a.copy.deepcopy(gaia_payload))
        legacy_quote = (
            "是否以编码 xxxfoo 将「翔安」加入草稿？\n"
            "1. xxxf — 已占用（想按）\n"
            "2. xxxfo — 已占用（心胸狭窄）\n"
            "3. xxxfoo — 空位（推荐）"
        )
        try:
            for variant, other_ticket, custom_quote in (
                ("rendered_same_word", batch_a.ticket(), ""),
                ("rendered_other_word", gaia_ticket, ""),
                ("text_parsed_legacy_card", batch_a.ticket(), legacy_quote),
            ):
                for name, make in (("add card", None), ("recent write pointer", self.pointer)):
                    with self.subTest(variant=variant, record=name):
                        self.http.rows.clear()
                        self.http.writes.clear()
                        self.http.submissions = 0
                        self.own_row()
                        self.replay.store.delete(other)
                        self.assertTrue(self.replay.store.set(
                            other, other_ticket, space_key=self.replay.author.space_key, owner_label="Other user",
                        ))
                        other_record = self.replay.store.get_record(other)
                        self.assertEqual(other_record.origin_message_id, "")
                        self.assertEqual(other_record.origin_prompt_digest, "")
                        other_card = custom_quote or self.replay.chat._render_live_single_candidate_record(other_record)
                        self.assertTrue(other_card)
                        if make is None:
                            self.replay.store.delete(self.replay.author)
                            self.seed()
                        else:
                            self.reseed(make())
                        own_card = self.ticket_record
                        response = await self.quoted(
                            "提交", message_id="", quote=other_card,
                            is_to_bot=True, mentioned=(),
                        )
                        self.assertEqual(self.http.submissions, 0, response)
                        self.assertEqual(self.http.writes, [], response)
                        self.assertIs(self.replay.store.get_record(self.replay.author), own_card, response)
                        self.assertFalse(own_card.execution_id, response)
                        self.assertIs(self.replay.store.get_record(other), other_record, response)
                        self.assertFalse(other_record.execution_id, response)
                        self.assertIn("这条回复未对应当前待确认操作", response)
        finally:
            self.replay.store.delete(other)

    async def test_cross_space_message_id_collision_does_not_block_own_quoted_submit(self):
        other_group_user = harness.ConversationAddress.group(
            self.replay.author.platform, "different-group-9999", "other-user",
        )
        other_state = PendingAddWord(
            "盖亚", "ghys", [("ghys", False)], server_candidates=[("ghys", False)],
        )
        original_memory = self.replay.memory
        original_author = self.replay.author
        dm_memory = harness.ChatMemoryContext(
            platform=original_memory.platform,
            user_id=original_memory.user_id,
            space_type="private",
            space_id=original_memory.user_id,
            speaker_name=original_memory.speaker_name,
        )
        try:
            self.replay.store.delete(other_group_user)
            self.assertTrue(self.replay.store.set(
                other_group_user, other_state, space_key=other_group_user.space_key, owner_label="Other group user",
            ))
            other_record = self.replay.store.get_record(other_group_user)
            self.assertTrue(self.replay.store.bind_origin_message_ids(other_record, ["999"]))

            for scope_name, memory in (("group_vs_other_group", original_memory), ("private_dm_vs_other_group", dm_memory)):
                self.replay.memory = memory
                self.replay.author = memory.conversation_address
                for name, make in (("add card", None), ("recent write pointer", self.pointer)):
                    with self.subTest(scope=scope_name, record=name):
                        self.http.rows.clear()
                        self.http.writes.clear()
                        self.http.submissions = 0
                        self.own_row()
                        if make is None:
                            self.replay.store.delete(self.replay.author)
                            self.seed()
                        else:
                            self.reseed(make())
                        response = await self.quoted(
                            "提交", message_id="999", quote=OTHER_BOT_MESSAGE,
                            is_to_bot=True, mentioned=(),
                        )
                        self.assertEqual(self.http.submissions, 1, response)
                        self.assertNotIn("未对应", response)
                        if make is None:
                            self.assert_card_kept(response)
                            self.assertIn("翔安 的选码卡仍待确认。", response)
                        else:
                            self.assertIsNone(self.replay.store.get_record(self.replay.author), response)
                        self.assertIs(self.replay.store.get_record(other_group_user), other_record, response)
        finally:
            self.replay.store.delete(dm_memory.conversation_address)
            self.replay.store.delete(other_group_user)
            self.replay.memory = original_memory
            self.replay.author = original_author

    async def test_foreground_queue_failure_exception_cleans_up_claims_and_remediation_context(self):
        from keytao_bot.harness import orchestrator

        chat = self.replay.chat
        self.own_row()
        self.replay.store.delete(self.replay.author)
        self.seed()
        ctx = chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.replay.author.actor_id,
            normalized_message_text="提交", conv_key=self.replay.author,
            space_key=self.replay.author.space_key, memory_context=self.replay.memory,
        )
        msg_token = chat._current_turn_message.set("提交")
        claims_token = chat.current_draft_delivery_claims.set([])
        prev_remediation = orchestrator._binding_remediation_reply.get()
        orchestrator._binding_remediation_reply.set(None)
        try:
            with (
                patch.object(chat, "_schedule_background_draft_operation", return_value=False),
                patch.object(chat, "remember_conversation", return_value=True),
                patch.object(
                    chat, "_finish_ai_chat_response",
                    batch_a.AsyncMock(side_effect=RuntimeError("simulated send crash")),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated send crash"):
                    await chat._submit_own_draft_beside_card(ctx, self.ticket_record)
            self.assertEqual(chat.current_draft_delivery_claims.get(), [])
            self.assertIsNone(orchestrator._binding_remediation_reply.get())
            self.assertFalse(chat.matches_binding_remediation_reply(ctx.response, "提交"))
        finally:
            orchestrator._binding_remediation_reply.set(prev_remediation)
            chat.current_draft_delivery_claims.reset(claims_token)
            chat._current_turn_message.reset(msg_token)

    async def test_live_card_queries_keep_original_card_without_issuing_new_card(self):
        """B2 Batch C: querying words while holding a live card returns only lookup info and keeps the card."""
        from contextlib import ExitStack
        from eval.routing.replay_prod_cases import Replay
        from tests.test_semantic_parser import FakeClient

        tickets = (
            ("add_card", {"type": "add", "word": "翔安", "codes": ["xxxf", "xxxfo", "xxxfoo"], "recommended": "xxxfoo"}),
            ("shift_card", {
                "type": "confirm", "function_name": "keytao_shift_phrase_code",
                "args": {"word": "基督徒", "target_code": "jdt"},
                "prompt": "将执行：「基督徒」jdtv → jdt。\n回复「确认」执行，或「取消」。",
            }),
        )
        for ticket_name, ticket_spec in tickets:
            for case_name, message, raw, off in (
                ("single_missing_query", "发薪", raw_operation(op="query", operands=["发薪"], codes=[], frame="none"), False),
                ("multi_missing_query", "荷马 和马", raw_operation(op="query", operands=["荷马", "和马"], codes=[], frame="none"), False),
                ("swap_not_split_by_g10", "交换 荷马 和马", raw_operation(op="swap", operands=["荷马", "和马"], codes=[], frame="direct"), False),
                ("semantic_off_multi_fallback", "荷马 和马", raw_operation(op="chat", operands=[], codes=[], frame="none"), True),
            ):
                with self.subTest(ticket=ticket_name, case=case_name):
                    replay = Replay({
                        "id": f"c-{ticket_name}-{case_name}", "sender": "owner",
                        "dictionary": [
                            {"word": "荷马", "code": "hems", "type": "Phrase"},
                            {"word": "和马", "code": "hemsv", "type": "Phrase"},
                        ] if case_name == "swap_not_split_by_g10" else [
                            {"word": "荷马", "code": "hems", "type": "Phrase"},
                        ],
                        "candidate_facts": {
                            "发薪": {"codes": ["fsxb", "fsxba"], "recommended": "fsxb", "pinyin": "fa xin"},
                            "和马": {"codes": ["hems", "hemsv"], "recommended": "hemsv", "pinyin": "he ma"},
                        },
                        "live_ticket": ticket_spec,
                    }, harness, FakeClient)
                    with ExitStack() as stack:
                        for ctx_mgr in replay.patches():
                            stack.enter_context(ctx_mgr)
                        if off:
                            stack.enter_context(patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}))
                        await replay.seed()
                        original_record = replay.store.get_record(replay.author)
                        self.assertIsNotNone(original_record)
                        outcome = await replay.turn({"message": message, "to_me": True}, raw)
                        if case_name == "swap_not_split_by_g10":
                            self.assertNotIn("2 个词的候选", replay.last_response)
                            self.assertNotIn("3 个词的候选", replay.last_response)
                        else:
                            self.assertEqual(outcome["write_count"], 0)
                            self.assertIs(replay.store.get_record(replay.author), original_record, replay.last_response)
                            self.assertFalse(original_record.execution_id)
                            self.assertNotIn("已作废", replay.last_response)
                            for expected_word in ("发薪",) if "single" in case_name else ("荷马", "和马"):
                                self.assertIn(expected_word, replay.last_response)
