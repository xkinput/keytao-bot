"""Offline checks for public dictionary status queries and chat routing."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tests import test_state_machine as harness

from keytao_bot.harness.tools import MUTATING_TOOL_NAMES, ToolContext
from keytao_bot.utils import dictionary_status as status


chat = harness.openai_chat_module
TOOL_NAME = "keytao_dictionary_status"
PUBLIC_BASE = "https://keytao.vercel.app"
BATCH_ID = "550e8400-e29b-41d4-a716-446655440000"
PR_URL = "https://github.com/xkinput/KeyTao/pull/42"
RELEASE_URL = "https://github.com/xkinput/KeyTao/releases/download/v1.4.2/keytao-v1.4.2.zip"


class DictionaryStatusTests(unittest.IsolatedAsyncioTestCase):
    def test_explicit_system_questions_and_scope_boundaries(self):
        cases = {
            "词库动态": "overview",
            "近期系统更新词库记录": "updates",
            "词库最新版怎么下载？": "updates",
            "上批 Git 同步批次信息": "sync",
            "近期有多少待审草稿": "pending",
            "目前还有多少个批次待审核": "pending",
            "最近 GitHub 同步如何，还有多少待审草稿？": "overview",
            "查看草稿": None,
            "我的草稿还有多少待审": None,
            "小王还有多少待审核草稿": None,
            "当前有多少条词待审": None,
            "把词条提交，同时查上批 Git 同步": None,
            "触发 GitHub 同步": None,
            "「词库更新」怎么打？": None,
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(status.parse_dictionary_status_topic(message), expected)

    async def test_web_overview_uses_only_public_gets_and_keeps_release_separate(self):
        responses = {
            "/api/install/latest-release": {
                "version": "v1.4.2", "publishedAt": "2026-12-02T02:01:00Z",
                "downloadUrl": RELEASE_URL,
                "body": "### 更新统计\n\n- 总计：**4** 条词条\n\nprivate-looking prose",
            },
            "/api/sync-to-github/tasks": {"tasks": [{
                "status": "Completed", "completedAt": "2026-12-02T02:00:20Z",
                "githubPrUrl": PR_URL, "batches": [{"id": BATCH_ID}],
                "totalStats": {"add": 4, "change": 0, "delete": 1},
            }]},
            "/api/batches": {"pagination": {"total": 0}},
        }
        def respond(url, *, params, timeout):
            return Mock(**{"json.return_value": responses[url.removeprefix(PUBLIC_BASE)]})

        client = SimpleNamespace(get=AsyncMock(side_effect=respond))
        with patch.object(status.http_client, "get_keytao_client", return_value=client), patch.object(
            status.http_client, "get_keytao_url", return_value=PUBLIC_BASE,
        ), patch.object(chat, "OPENAI_API_KEY", ""), patch.object(chat, "remember_conversation"):
            memory = harness.ChatMemoryContext(
                platform="web-anon", user_id="fixture-user", space_type="private", space_id="fixture-user",
            )
            reply = await chat.handle_web_chat_turn("词库动态", memory, history=[])
        self.assertEqual({call.args[0]: call.kwargs for call in client.get.await_args_list}, {
            f"{PUBLIC_BASE}/api/install/latest-release": {"params": {"platform": "github"}, "timeout": 5},
            f"{PUBLIC_BASE}/api/sync-to-github/tasks": {"params": {"page": 1, "pageSize": 6}, "timeout": 5},
            f"{PUBLIC_BASE}/api/batches": {"params": {"status": "Submitted", "pageSize": 1}, "timeout": 5},
        })
        for fact in ("10:01（UTC+8）发布", "10:00（UTC+8）已完成", "记录了 4 条词条变更",
                     "提案包含新增 4、修改 0、删除 1", "0 个已提交待审核", RELEASE_URL, PR_URL):
            self.assertIn(fact, reply)
        self.assertNotIn("private-looking prose", reply)

    async def test_qq_routes_pending_status_to_ai_when_enabled_and_falls_back_offline(self):
        message = "近期有多少待审草稿？"
        # AI-primary default: let the main AI call keytao_dictionary_status directly.
        ctx_ai = chat.TurnContext(bot=object(), event=object(), platform="qq", user_id="fixture-user",
                                  normalized_message_text=message)
        with patch.object(chat, "OPENAI_API_KEY", "offline-key"), patch.object(
            chat, "enabled_semantic_routes", return_value=frozenset(),
        ), patch.object(status, "_public_json") as read:
            self.assertFalse(await chat._stage_understand_operation_early(ctx_ai))
        read.assert_not_called()

        # Offline fallback (OPENAI_API_KEY empty): deterministic reply still works.
        ctx = chat.TurnContext(bot=object(), event=object(), platform="qq", user_id="fixture-user",
                               normalized_message_text=message)
        with patch.object(chat, "OPENAI_API_KEY", ""), patch.object(
            status, "_public_json", return_value={"pagination": {"total": 7}},
        ) as read, patch.object(
            chat, "_finish_ai_chat_response", new_callable=AsyncMock,
        ) as deliver, patch.object(chat, "remember_conversation"):
            self.assertTrue(await chat._stage_understand_operation_early(ctx))
        read.assert_awaited_once_with("/api/batches", status="Submitted", pageSize=1)
        deliver.assert_awaited_once()
        self.assertIn("7 个已提交待审核", ctx.response)

    async def test_registered_tool_distinguishes_latest_attempt_and_completed_sync(self):
        self.assertIsNotNone(chat.skills_manager.get_tool_schema(TOOL_NAME))
        self.assertNotIn(TOOL_NAME, MUTATING_TOOL_NAMES)
        tasks = [
            {"status": "Failed", "createAt": "2026-12-02T02:00:00Z", "error": "internal details"},
            {"status": "Completed", "completedAt": "2026-11-29T02:00:00Z", "githubPrUrl": PR_URL,
             "batches": [{"id": BATCH_ID, "totalPullRequests": 5, "description": "raw contributor text"}]},
        ]
        with patch.object(status, "_public_json", return_value={"tasks": tasks}) as read:
            result = await chat.tool_executor.call(TOOL_NAME, {"topic": "sync"}, ToolContext())
        summary = json.loads(result)["summary"]
        read.assert_awaited_once_with("/api/sync-to-github/tasks", page=1, pageSize=6)
        self.assertIn("最近发起的 GitHub 同步 2026-12-02 10:00（UTC+8）失败", summary)
        self.assertIn("最近完成的 GitHub 同步 2026-11-29 10:00（UTC+8）已完成", summary)
        self.assertIn(f"5 条提案 {PUBLIC_BASE}/batch/{BATCH_ID}", summary)
        self.assertNotIn("internal details", summary)
        self.assertNotIn("raw contributor text", summary)

    async def test_unavailable_count_is_not_zero(self):
        for payload in ({}, {"pagination": {"total": False}}):
            with self.subTest(payload=payload), patch.object(status, "_public_json", return_value=payload):
                summary = (await status.keytao_dictionary_status("pending"))["summary"]
            self.assertIn("暂时查不到", summary)
            self.assertNotIn("0 个", summary)
