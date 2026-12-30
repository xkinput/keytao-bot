"""HTTP contract tests for POST /api/keytao/releases/notify."""

import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient


PATH = "/api/keytao/releases/notify"
AUTH = {"Authorization": "Bearer test-web-api-key"}


class ReleaseNotifyEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = FastAPI()
        web_api_spec = importlib.util.find_spec("keytao_bot.plugins.web_api")
        cls.web_api = importlib.util.module_from_spec(web_api_spec)
        driver = SimpleNamespace(
            config=SimpleNamespace(
                web_api_key="test-web-api-key",
                keytao_sync_notify_group_ids="10001,10002",
            )
        )
        import nonebot

        with (
            patch.object(nonebot, "get_driver", return_value=driver),
            patch.object(nonebot, "get_app", return_value=cls.app, create=True),
            patch.dict(sys.modules, {"keytao_bot.plugins.openai_chat": Mock()}),
        ):
            web_api_spec.loader.exec_module(cls.web_api)

    def setUp(self):
        self.client = self.enterContext(TestClient(self.app))

    def test_requires_bearer_auth(self):
        with patch.object(self.web_api.group_notify, "send_group_notification", new_callable=AsyncMock) as send:
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                response = self.client.post(PATH, json={"tagName": "v1.4.11"}, headers=headers)
                self.assertEqual(401, response.status_code)
            send.assert_not_called()

    def test_rejects_invalid_tag_and_foreign_release_url(self):
        with patch.object(self.web_api.group_notify, "send_group_notification", new_callable=AsyncMock) as send:
            for payload in (
                {"tagName": "1.4.11"},
                {"tagName": "v1.4.11", "releaseUrl": "https://evil.example/releases/tag/v1.4.11"},
                {"tagName": "v1.4.11", "unexpected": True},
            ):
                response = self.client.post(PATH, json=payload, headers=AUTH)
                self.assertEqual(422, response.status_code, response.text)
            send.assert_not_called()

    def test_broadcasts_release_announcement_to_configured_groups(self):
        send_mock = AsyncMock(return_value={"sent": ["10001", "10002"], "failed": [], "chunks": 1})
        with patch.object(self.web_api.group_notify, "send_group_notification", send_mock):
            response = self.client.post(
                PATH,
                json={
                    "tagName": "v1.4.11",
                    "previousTag": "v1.4.10",
                    "releaseUrl": "https://github.com/xkinput/KeyTao/releases/tag/v1.4.11",
                    "message": "词库与脚本更新",
                    "commits": ["feat: 优化顶功逻辑"],
                    "contributors": ["Rea"],
                },
                headers=AUTH,
            )

        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["sent"], ["10001", "10002"])
        send_mock.assert_awaited_once()
        sent_text, target_groups = send_mock.await_args.args
        self.assertEqual(target_groups, ["10001", "10002"])
        self.assertIn("KeyTao 新版本 v1.4.11 已发布！", sent_text)
        self.assertIn("版本说明：词库与脚本更新", sent_text)
        self.assertIn("feat: 优化顶功逻辑", sent_text)
        self.assertIn("Rea", sent_text)

    def test_skips_cleanly_when_no_groups_configured(self):
        with (
            patch.object(self.web_api, "_notify_group_ids_from_config", return_value=[]),
            patch.object(self.web_api.group_notify, "send_group_notification", new_callable=AsyncMock) as send,
        ):
            response = self.client.post(PATH, json={"tagName": "v1.4.11"}, headers=AUTH)

        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertFalse(body["success"])
        self.assertTrue(body["skipped"])
        send.assert_not_called()

    def test_returns_503_when_qq_delivery_fails_for_all_groups(self):
        send_mock = AsyncMock(return_value={"sent": [], "failed": ["10001", "10002"], "chunks": 0})
        with patch.object(self.web_api.group_notify, "send_group_notification", send_mock):
            response = self.client.post(PATH, json={"tagName": "v1.4.11"}, headers=AUTH)

        self.assertEqual(503, response.status_code, response.text)


if __name__ == "__main__":
    unittest.main()
