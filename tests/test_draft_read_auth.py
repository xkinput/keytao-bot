import hashlib
import hmac
import json
import unittest
from unittest.mock import AsyncMock, patch
from urllib.parse import urlsplit

from tests.helpers import OfflineResponse, completed_draft_undo, harness, http_client

chat_commands = harness.openai_chat_module._chat_commands


class DraftReadAuthTests(unittest.IsolatedAsyncioTestCase):
    def assert_bot_request(self, headers, method, path, platform, actor):
        self.assertEqual(headers["X-Bot-Token"], "test-token")
        if platform == "web":
            fields = (
                method, path, platform, actor, headers["X-Bot-User-Ts"],
                headers["X-Bot-User-Nonce"], hashlib.sha256(b"").hexdigest(),
            )
            self.assertEqual(headers["X-Bot-User-Sig"], hmac.new(
                b"test-secret", "\n".join(fields).encode(), hashlib.sha256,
            ).hexdigest())
        else:
            self.assertNotIn("X-Bot-User-Sig", headers)

    async def test_snapshot_uses_only_authenticated_list_and_preserves_nullable_weight(self):
        tools = harness._draft_tools
        items = [
            {"id": item_id, "word": word, "code": "abc", "type": "Phrase", "action": "Create",
             "weight": 100, "persistedWeight": persisted, "targetPhraseId": target,
             "targetFingerprint": fingerprint, "userId": 7}
            for item_id, word, persisted, target, fingerprint in (
                (1, "旧词", None, None, None), (2, "新词", 12, 42, "target-hash"),
            )
        ]
        response = OfflineResponse({
            "success": True, "batchId": "my-draft", "batchStatus": "Draft", "creatorId": 7,
            "contentVersion": 3, "count": 2, "items": items,
        })

        async def get(url, *, headers, params):
            path = urlsplit(url).path
            self.assertEqual(path, "/api/bot/batches/latest-draft/items")
            self.assertEqual(params, {"platform": "qq", "platformId": "actor", "batchId": "my-draft"})
            self.assert_bot_request(headers, "GET", path, "qq", "actor")
            return response

        client = AsyncMock()
        client.__aenter__.return_value.get.side_effect = get
        with (
            patch.object(http_client, "get_bot_token", return_value="test-token"),
            patch.object(tools.httpx, "AsyncClient", return_value=client, create=True),
            patch.object(http_client, "keytao_json", side_effect=AssertionError("Unexpected raw PR read")),
        ):
            identity = {"platform": "qq", "platform_id": "actor"}
            listed = await tools.keytao_list_draft_items(**identity, batch_id="my-draft")
            for actual, original in zip(listed["items"], items):
                self.assertEqual({field: actual[field] for field in original}, original)
            snapshot = await completed_draft_undo._read_snapshot(tools.keytao_list_draft_items, identity, "my-draft")
            self.assertEqual(snapshot["batchStatus"], "Draft")
            self.assertEqual([row["weight"] for row in snapshot["items"]], [None, 12])
            self.assertEqual(snapshot["items"][1]["_targetPhraseId"], 42)
            self.assertEqual(snapshot["items"][1]["_targetFingerprint"], "target-hash")

            changed = {**listed, "contentVersion": listed["contentVersion"] + 1}
            raced = AsyncMock(side_effect=[listed, changed])
            self.assertIsNone(await completed_draft_undo._read_snapshot(raced, identity, "my-draft"))

    async def test_preview_and_authorship_send_bot_headers_for_each_platform(self):
        tools = harness._draft_tools
        row = {"id": 1, "action": "Create", "word": "旧词", "code": "abc", "type": "Phrase", "userId": 7}
        ticket = {"batchId": "my-draft", "contentVersion": 3, "snapshotItems": [row],
                  "snapshotDigest": "a" * 64, "warningDigest": "b" * 64, "auditDigest": "c" * 64}
        actor = "7"
        for platform in ("qq", "telegram", "web"):
            with self.subTest(platform=platform):
                async def get(url, *, headers, params, platform=platform):
                    path = urlsplit(url).path
                    self.assertEqual(path, "/api/bot/batches/my-draft/preview")
                    self.assertEqual(params, {"platform": platform, "platformId": actor})
                    self.assert_bot_request(headers, "GET", path, platform, actor)
                    return OfflineResponse({"preview": {"summary": {}}})

                async def detail(method, path, *, headers, params, platform=platform, **kwargs):
                    self.assertEqual((method, path), ("GET", "/api/bot/batches/my-draft"))
                    self.assertEqual(params, {"platform": platform, "platformId": actor})
                    self.assert_bot_request(headers, method, path, platform, actor)
                    return {"batch": {"id": "my-draft", "contentVersion": 3, "status": "Draft",
                                      "creatorId": 7, "pullRequests": [row]}}

                client = AsyncMock()
                client.__aenter__.return_value.get.side_effect = get
                with (
                    patch.object(http_client, "get_bot_token", return_value="test-token"),
                    patch.dict("os.environ", {"BOT_IDENTITY_SECRET": "test-secret"}),
                    patch.object(tools.httpx, "AsyncClient", return_value=client, create=True),
                    patch.object(http_client, "keytao_json", side_effect=detail),
                ):
                    self.assertTrue((await tools.keytao_get_batch_preview(platform, actor, "my-draft"))["success"])
                    self.assertTrue(await chat_commands._submit_preview_is_authors_own(ticket, platform, actor))

    async def test_created_draft_survives_submit_failure_and_provisional_copy(self):
        batch_url = "https://keytao.vercel.app/batch/real-draft"
        provisional = {"batchId": "temp-draft", "batchIdProvisional": True}
        create = {"success": True, "batchId": "real-draft", "batchUrl": batch_url}
        failed = chat_commands.DraftActionResult(
            "提交失败\n草稿地址：待确认后生成", data={"success": False, "reason": "submit-failed"},
        )
        with (
            patch.object(chat_commands, "call_tool_function", AsyncMock(return_value=json.dumps(create))),
            patch.object(chat_commands, "_perform_submit_current_draft", AsyncMock(return_value=failed)),
            patch.object(chat_commands, "_ticket_shown_others_submitted", return_value=False),
        ):
            response = await chat_commands._perform_add_to_draft_and_submit(
                "新词", "abc", "qq", "actor", confirmed_create=True,
            )
        result = chat_commands._preserve_action_result_link(response, provisional)
        self.assertEqual(result.data["batchId"], "real-draft")
        self.assertEqual(result.data["batchUrl"], batch_url)
        self.assertEqual(result.data["reason"], "submit-failed")
        self.assertEqual([line for line in result.text.splitlines() if line.startswith("草稿地址：")],
                         [f"草稿地址：{batch_url}"])

    async def test_group_explicit_slash_bind_does_not_require_mention(self):
        import sys
        import types
        from keytao_bot.plugins import account_bind

        self.assertTrue(account_bind._is_explicit_slash_bind("/bind 26PZWH"))
        self.assertTrue(account_bind._is_explicit_slash_bind("/bind"))
        self.assertFalse(account_bind._is_explicit_slash_bind("bind 26PZWH"))
        self.assertFalse(account_bind._is_explicit_slash_bind("/bind 关于绑定"))
        self.assertFalse(account_bind._is_explicit_slash_bind("/bind@other_bot 26PZWH"))

        class DummyQQBot:
            pass

        class DummyQQPrivateEvent:
            pass

        class DummyQQGroupEvent:
            def __init__(self, text: str, tome: bool = False):
                self._text = text
                self._tome = tome
            def get_plaintext(self) -> str:
                return self._text
            def is_tome(self) -> bool:
                return self._tome

        class DummyTGBot:
            async def get_me(self):
                return types.SimpleNamespace(id=999, username="miaomiao_bot")

        class DummyTGPrivateEvent:
            pass

        class DummyTGGroupEvent:
            def __init__(self, text: str):
                self._text = text
                self.reply_to_message = None
                self.original_message = []
                self.message = []
            def get_plaintext(self) -> str:
                return self._text

        async def fake_to_me_rule(_bot, event, _state):
            return event.is_tome()

        ob_v11 = types.ModuleType("nonebot.adapters.onebot.v11")
        ob_v11.Bot = DummyQQBot
        ob_v11_event = types.ModuleType("nonebot.adapters.onebot.v11.event")
        ob_v11_event.PrivateMessageEvent = DummyQQPrivateEvent
        ob_v11_event.GroupMessageEvent = DummyQQGroupEvent
        tg_mod = types.ModuleType("nonebot.adapters.telegram")
        tg_mod.Bot = DummyTGBot
        tg_event = types.ModuleType("nonebot.adapters.telegram.event")
        tg_event.PrivateMessageEvent = DummyTGPrivateEvent
        tg_event.GroupMessageEvent = DummyTGGroupEvent
        rule_mod = types.ModuleType("nonebot.rule")
        rule_mod.to_me = lambda: fake_to_me_rule

        modules = {
            "nonebot.adapters.onebot": types.ModuleType("nonebot.adapters.onebot"),
            "nonebot.adapters.onebot.v11": ob_v11,
            "nonebot.adapters.onebot.v11.event": ob_v11_event,
            "nonebot.adapters.telegram": tg_mod,
            "nonebot.adapters.telegram.event": tg_event,
            "nonebot.rule": rule_mod,
        }
        with patch.dict(sys.modules, modules):
            qq_bot = DummyQQBot()
            tg_bot = DummyTGBot()
            self.assertTrue(await account_bind.should_handle_bind(qq_bot, DummyQQGroupEvent("/bind 26PZWH")))
            self.assertTrue(await account_bind.should_handle_bind(qq_bot, DummyQQGroupEvent("/bind")))
            self.assertFalse(await account_bind.should_handle_bind(qq_bot, DummyQQGroupEvent("bind 26PZWH")))
            self.assertFalse(await account_bind.should_handle_bind(qq_bot, DummyQQGroupEvent("/bind 关于绑定")))
            self.assertTrue(await account_bind.should_handle_bind(qq_bot, DummyQQGroupEvent("bind 26PZWH", tome=True)))

            self.assertTrue(await account_bind.should_handle_bind(tg_bot, DummyTGGroupEvent("/bind 26PZWH")))
            self.assertFalse(await account_bind.should_handle_bind(tg_bot, DummyTGGroupEvent("bind 26PZWH")))
            self.assertFalse(await account_bind.should_handle_bind(tg_bot, DummyTGGroupEvent("/bind@other_bot 26PZWH")))
