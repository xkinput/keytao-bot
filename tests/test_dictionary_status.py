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

    def test_release_topic_parsing_and_dictionary_lookup_exclusions(self):
        cases = {
            "最新版": "release",
            "最新版本": "release",
            "现在KeyTao最新版是多少": "release",
            "KeyTao最新版是多少？": "release",
            "键道最新版": "release",
            "KeyTao App最新版": "release",
            "客户端最新版本是多少": "release",
            "最新版怎么下载": "release",
            "词库最新版怎么下载？": "updates",
            "查词 最新版": None,
            "「最新版」怎么打？": None,
            "最新版怎么打": None,
            "最新版 编码": None,
            "最新版是什么意思": None,
            "版本": None,
            "发布新版本 v1.4.11": None,
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(status.parse_dictionary_status_topic(message), expected)

    async def test_release_topic_combines_scheme_and_app_releases(self):
        cdn_zip = "https://dl.keytao.rea.ink/schemes/keytao/keytao-v1.4.10.zip"
        app_stable_url = "https://github.com/xkinput/keytao-app/releases/tag/v1.2.0"
        app_alpha_url = "https://github.com/xkinput/keytao-app/releases/tag/v1.3.0-alpha.1"

        async def fake_public_json(path, **params):
            if path == "/api/install/latest-release":
                return {
                    "version": "v1.4.10",
                    "publishedAt": "2026-12-30T02:00:00Z",
                    "body": "### 更新统计\n\n- 总计：**12** 条词条\n\n### 其他更新\n\n- fix: 修复候选排序\n\nraw prose",
                    "cdn": {"version": "v1.4.10", "downloadUrl": cdn_zip},
                    "github": {"version": "v1.4.10", "downloadUrl": RELEASE_URL},
                    "gitee": None,
                }
            if path == "/api/install/app-release":
                return {
                    "stable": {"tag": "v1.2.0", "publishedAt": "2026-12-20T01:00:00Z", "releaseUrl": app_stable_url},
                    "alpha": {"tag": "v1.3.0-alpha.1", "publishedAt": "2026-12-28T01:00:00Z", "releaseUrl": app_alpha_url},
                }
            raise AssertionError(f"unexpected path: {path}")

        with patch.object(status, "_public_json", side_effect=fake_public_json):
            summary = (await status.keytao_dictionary_status("release"))["summary"]

        for expected in (
            "KeyTao 词库/方案包最新版：v1.4.10（2026-12-30 10:00 UTC+8 发布）",
            "词条变更：总计 12 条",
            "fix: 修复候选排序",
            "https://github.com/xkinput/KeyTao/releases/tag/v1.4.10",
            f"通用方案包（国内直链）：{cdn_zip}",
            f"正式版：v1.2.0（2026-12-20） {app_stable_url}",
            f"测试版：v1.3.0-alpha.1（2026-12-28） {app_alpha_url}",
            f"{PUBLIC_BASE}/install",
        ):
            self.assertIn(expected, summary)
        self.assertNotIn("raw prose", summary)

    async def test_release_topic_prefers_newer_github_over_stale_cdn(self):
        gh_zip = "https://github.com/xkinput/KeyTao/releases/download/v1.4.11/keytao-v1.4.11.zip"
        stale_cdn = "https://dl.keytao.rea.ink/schemes/keytao/keytao-v1.4.10.zip"

        async def fake_public_json(path, **params):
            if path == "/api/install/latest-release" and not params:
                return {
                    "version": "v1.4.10",
                    "publishedAt": "2026-12-29T02:00:00Z",
                    "cdn": {"version": "v1.4.10", "downloadUrl": stale_cdn},
                    "github": {"version": "v1.4.11", "downloadUrl": gh_zip},
                    "gitee": None,
                }
            if path == "/api/install/latest-release" and params == {"platform": "github"}:
                return {
                    "version": "v1.4.11",
                    "publishedAt": "2026-12-30T03:00:00Z",
                    "body": "### 更新内容\n\n- 新增双拼优化",
                    "downloadUrl": gh_zip,
                }
            if path == "/api/install/app-release":
                return {}
            raise AssertionError(f"unexpected call: {path} {params}")

        with patch.object(status, "_public_json", side_effect=fake_public_json):
            summary = (await status.keytao_dictionary_status("release"))["summary"]

        self.assertIn("KeyTao 词库/方案包最新版：v1.4.11（2026-12-30 11:00 UTC+8 发布）", summary)
        self.assertIn("新增双拼优化", summary)
        self.assertIn(f"通用方案包（GitHub）：{gh_zip}", summary)
        self.assertNotIn(stale_cdn, summary)

    async def test_latest_version_and_github_urls_route_as_ai_tool_read_queries(self):
        for msg in (
            "最新版",
            "现在KeyTao最新版是多少",
            "https://github.com/xkinput/KeyTao/pull/199",
            "https://github.com/xkinput/KeyTao/releases/tag/v1.4.10",
        ):
            with self.subTest(msg=msg):
                self.assertTrue(chat._is_ai_tool_read_query(msg))

        for url in (
            "https://github.com/xkinput/KeyTao/pull/199",
            "https://github.com/xkinput/KeyTao/releases/tag/v1.4.10",
        ):
            intent = await chat._chat_routing._classify_message_command_intent(url)
            self.assertEqual(intent.intent, "none")
            self.assertIs(intent.has_operation_intent, True)

        # Offline fallback still answers bare 最新版 deterministically.
        ctx = chat.TurnContext(
            bot=object(), event=object(), platform="qq", user_id="fixture-user",
            normalized_message_text="最新版",
        )
        with patch.object(chat, "OPENAI_API_KEY", ""), patch.object(
            status, "keytao_dictionary_status", new_callable=AsyncMock,
            return_value={"summary": "KeyTao 词库/方案包最新版：v1.4.10"},
        ) as query, patch.object(
            chat, "_finish_ai_chat_response", new_callable=AsyncMock,
        ) as deliver, patch.object(chat, "remember_conversation"):
            self.assertTrue(await chat._stage_understand_operation_early(ctx))
        query.assert_awaited_once_with("release")
        deliver.assert_awaited_once()
        self.assertIn("v1.4.10", ctx.response)

    def test_web_fetch_github_rest_supports_pr_and_releases(self):
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            "web_search_tools_under_test",
            Path(__file__).parents[1] / "keytao_bot" / "skills" / "web-search" / "tools.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(
            module._github_api_target("https://github.com/xkinput/KeyTao/pull/199"),
            ("https://api.github.com/repos/xkinput/KeyTao/pulls/199", "pull"),
        )
        self.assertEqual(
            module._github_api_target("https://github.com/xkinput/KeyTao/releases/tag/v1.4.10"),
            ("https://api.github.com/repos/xkinput/KeyTao/releases/tags/v1.4.10", "release"),
        )
        self.assertEqual(
            module._github_api_target("https://github.com/xkinput/KeyTao/releases/latest"),
            ("https://api.github.com/repos/xkinput/KeyTao/releases/latest", "release"),
        )

        rel_title, _, rel_text = module._render_github_payload(
            {
                "tag_name": "v1.4.10",
                "name": "KeyTao v1.4.10",
                "published_at": "2026-12-30T02:00:00Z",
                "body": "### 更新统计\n- 总计：**5** 条词条",
                "assets": [
                    {
                        "name": "keytao-v1.4.10.zip",
                        "browser_download_url": "https://github.com/xkinput/KeyTao/releases/download/v1.4.10/keytao-v1.4.10.zip",
                    }
                ],
                "html_url": "https://github.com/xkinput/KeyTao/releases/tag/v1.4.10",
            },
            "release",
            4000,
        )
        self.assertEqual(rel_title, "KeyTao v1.4.10")
        self.assertIn("Tag: v1.4.10", rel_text)
        self.assertIn("keytao-v1.4.10.zip", rel_text)

        pr_title, _, pr_text = module._render_github_payload(
            {
                "number": 199,
                "title": "Update dictionaries",
                "state": "closed",
                "merged_at": "2026-12-30T01:00:00Z",
                "user": {"login": "Rea"},
                "commits": 2,
                "changed_files": 1,
                "additions": 10,
                "deletions": 2,
                "body": "词库更新摘要",
                "html_url": "https://github.com/xkinput/KeyTao/pull/199",
            },
            "pull",
            4000,
        )
        self.assertEqual(pr_title, "PR #199 Update dictionaries")
        self.assertIn("State: merged", pr_text)
        self.assertIn("词库更新摘要", pr_text)
