"""Offline checks for exact public phrase history queries and their chat entry points."""

import json
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_state_machine as harness

from keytao_bot.harness.tools import MUTATING_TOOL_NAMES, ToolContext
from keytao_bot.utils import phrase_history as history


CHAT = harness.openai_chat_module
TOOL = "keytao_phrase_history"
BATCH_ID = "550e8400-e29b-41d4-a716-446655440000"
BASE = "https://keytao.vercel.app"


class PhraseHistoryTests(unittest.IsolatedAsyncioTestCase):
    def test_whole_message_query_preserves_the_exact_operand(self):
        cases = {
            "词条履历 吃席": ("word", "吃席"),
            "查吃席的词条履历": ("word", "吃席"),
            "查「hot dog」的修改记录": ("word", "hot dog"),
            "吃席怎么打，之前有改过码吗？": ("word", "吃席"),
            "吃席什么时候收录的？": ("word", "吃席"),
            "吃席是什么时候收录的": ("word", "吃席"),
            "这个词以前是不是另一个码？": ("reference", ""),
            "编码 jjes 的修改记录": ("code", "jjes"),
            "码位 ;; 的修改记录": ("code", ";;"),
            "查词 吃席": None,
            "吃席怎么打": None,
            "把吃席收录了吗": None,
            "加词吃席同步了吗": None,
            "把吃席改成 jjes 然后看修改记录": None,
            "词库同步状态": None,
            "他说吃席以前是什么码": None,
        }
        for message, target in cases.items():
            with self.subTest(message=message):
                self.assertEqual(history.parse_phrase_history_query(message), target)

    async def test_web_separates_current_dictionary_item_approval_and_sync(self):
        synced_batch = {"id": BATCH_ID, "status": "Approved", "published": True, "syncedAt": "2026-12-02T02:00:00Z"}
        entries = [
            {"action": "Change", "word": "吃席", "oldWord": "吃酒席", "code": "jjes", "status": "Approved",
             "createAt": "2026-12-01T02:30:00Z", "batch": synced_batch, "remark": "ignored remark"},
            {"action": "Delete", "word": "吃席", "code": "jje", "status": "Rejected", "batch": synced_batch},
            {"action": "Create", "word": "吃席", "code": "jjeso", "status": "Approved",
             "batch": {"status": "Approved", "published": False}},
            {"action": "Create", "word": "吃席", "code": "jjesv", "status": "Approved",
             "batch": {"status": "Submitted", "published": False}},
            {"action": "Delete", "word": "吃席", "code": "hidden", "status": "Approved", "batch": synced_batch},
        ]
        responses = {
            "/api/phrases/by-word": {"phrases": [{"word": "吃席", "code": "jjes"}]},
            "/api/phrases/history": {"entries": entries, "current": [{"word": "吃席", "code": "stale"}]},
        }
        read = AsyncMock(side_effect=lambda path, **params: responses[path])
        with (
            patch.object(history, "_public_json", read),
            patch.object(CHAT, "OPENAI_API_KEY", ""),
            patch.object(CHAT, "remember_conversation"),
        ):
            memory = harness.ChatMemoryContext(
                platform="web-anon", user_id="user", space_type="private", space_id="user",
            )
            reply = await CHAT.handle_web_chat_turn("吃席怎么打，之前有改过码吗？", memory, history=[])
        self.assertEqual({call.args[0]: call.kwargs for call in read.await_args_list}, {
            "/api/phrases/by-word": {"word": "吃席"}, "/api/phrases/history": {"word": "吃席"},
        })
        self.assertIn("当前词库编码：jjes。", reply)
        self.assertIn("修改 「吃酒席」→「吃席」 jjes · 已通过，Git 同步完成于 2026-12-02 10:00", reply)
        self.assertIn("删除 「吃席」 jje · 词条已拒绝", reply)
        self.assertIn("jjeso · 已通过，Git 同步尚未完成", reply)
        self.assertIn("jjesv · 词条已通过，批次待审核", reply)
        self.assertIn(f"{BASE}/batch/{BATCH_ID}", reply)
        self.assertIn(f"{BASE}/phrases/history?word=%E5%90%83%E5%B8%AD", reply)
        for unverified in ("stale", "ignored remark", "hidden", "已发布"):
            self.assertNotIn(unverified, reply)

    async def test_qq_followup_routes_to_ai_when_enabled_and_binds_offline_fallback(self):
        message = "这个词以前是什么码？"
        # AI-primary default: let the main AI call keytao_phrase_history using quoted context.
        ctx_ai = CHAT.TurnContext(bot=object(), event=object(), platform="qq", user_id="user",
                                  normalized_message_text=message,
                                  reply_reference=CHAT.ReplyReferenceInfo(is_reply=True, is_to_bot=True,
                                      text="「吃席」已在词库（jjes）。"))
        with patch.object(CHAT, "OPENAI_API_KEY", "offline-key"), patch.object(
            CHAT, "enabled_semantic_routes", return_value=frozenset(),
        ), patch.object(history, "keytao_phrase_history") as read:
            self.assertFalse(await CHAT._stage_understand_operation_early(ctx_ai))
        read.assert_not_called()

        # Offline fallback (OPENAI_API_KEY empty): deterministic single-word binding still works.
        ctx = CHAT.TurnContext(bot=object(), event=object(), platform="qq", user_id="user",
                               normalized_message_text=message,
                               reply_reference=CHAT.ReplyReferenceInfo(is_reply=True, is_to_bot=True,
                                   text="「吃席」已在词库（jjes）。"))
        with patch.object(CHAT, "OPENAI_API_KEY", ""), patch.object(
            history, "keytao_phrase_history", return_value={"summary": "公开履历"},
        ) as read, patch.object(
            CHAT, "_finish_ai_chat_response", new_callable=AsyncMock,
        ) as deliver, patch.object(CHAT, "remember_conversation"):
            self.assertTrue(await CHAT._stage_understand_operation_early(ctx))
            read.assert_awaited_once_with("word", "吃席")
            deliver.assert_awaited_once()
            reply = await history.phrase_history_reply(message, reference=lambda: "已在词库：吃席 jjes、吃饭 irfj")
            self.assertIn("想查哪个词", reply)
            read.assert_awaited_once()

    async def test_model_tool_reads_exact_code_and_does_not_infer_empty_history_on_failure(self):
        self.assertIsNotNone(CHAT.skills_manager.get_tool_schema(TOOL))
        self.assertNotIn(TOOL, MUTATING_TOOL_NAMES)
        read = AsyncMock(side_effect=lambda path, **params: (
            {"at": [{"word": "吃席", "code": "jjes"}], "after": [{"word": "吃酒席", "code": "jjeso"}]}
            if path == "/api/phrases/context" else {}
        ))
        with patch.object(history, "_public_json", read):
            result = await CHAT.tool_executor.call(TOOL, {"search_by": "code", "query": "jjes"}, ToolContext())
        summary = json.loads(result)["summary"]
        self.assertEqual({call.args[0]: call.kwargs for call in read.await_args_list}, {
            "/api/phrases/context": {"code": "jjes", "count": 1}, "/api/phrases/history": {"code": "jjes"},
        })
        self.assertIn("「吃席」", summary)
        self.assertNotIn("吃酒席", summary)
        self.assertIn("暂时查不到公开变更记录", summary)
