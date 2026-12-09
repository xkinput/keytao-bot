"""2026-12-06 02:43Z: 加入并提交 added the word, then the pre-submit undo
snapshot could not be read and the reply contradicted the add.

Real keytao-draft tools and dispatch; only keytao-next HTTP is faked.
"""
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from tests.helpers import (
    B18RealToolTests_setUp,
    B18RealToolTests_tearDown,
    OfflineResponse,
    TOOLS,
    b18_rest_real_tools_FACTS,
    b19_partial_reply_binding_DraftHTTP,
    completed_draft_undo,
    harness,
)

chat_commands = harness.openai_chat_module._chat_commands
_SNAPSHOT_CONTRACT = ("persistedWeight", "targetPhraseId", "targetFingerprint", "userId")


class PreContractListHTTP(b19_partial_reply_binding_DraftHTTP):
    """keytao-next before ec5e9a4: draft rows without persisted/target fields."""

    def _response(self, method, url, kwargs):
        response = super()._response(method, url, kwargs)
        if urlsplit(url).path.endswith("/latest-draft/items"):
            response.payload.pop("batchStatus", None)
            response.payload.pop("creatorId", None)
            for item in response.payload["items"]:
                for field in _SNAPSHOT_CONTRACT:
                    item.pop(field, None)
        return response


class FailingListHTTP(b19_partial_reply_binding_DraftHTTP):
    def _response(self, method, url, kwargs):
        if urlsplit(url).path.endswith("/latest-draft/items"):
            self.requests.append((method, urlsplit(url).path, kwargs.get("params") or {}))
            return OfflineResponse({"success": False, "message": "获取失败：db timeout"}, 500)
        return super()._response(method, url, kwargs)


class SubmitSnapshotUnavailableTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        B18RealToolTests_setUp(self)
        self.enterContext(patch.dict(b18_rest_real_tools_FACTS, {
            "惜才": ("xkcho", ["xkch", "xkcho", "xkchov"], "xi cai"),
        }))
        self.key = harness.ConversationAddress.group("qq", "s-snapshot-group", "b18-owner")
        self.logger = self.enterContext(patch.object(completed_draft_undo, "logger", create=True))

    tearDown = B18RealToolTests_tearDown

    def use_http(self, http):
        self.http = http
        self.enterContext(patch.object(TOOLS.httpx, "AsyncClient", side_effect=lambda **_kwargs: http, create=True))
        self.enterContext(patch.object(TOOLS.http_client, "_keytao_client", http))

    def submit_posts(self):
        return [body for method, path, body in self.http.requests
                if method == "POST" and path.endswith("/submit") and body.get("confirmed")]

    def logged_reasons(self):
        return " ".join(str(call.args[0]) for call in self.logger.warning.call_args_list)

    async def test_add_and_submit_reply_keeps_added_word_and_offers_resubmit(self):
        self.use_http(PreContractListHTTP())
        completed_draft_undo.start_operation_turn(self.key)

        result = await chat_commands._perform_add_to_draft_and_submit(
            "惜才", "xkcho", "qq", "b18-owner", auto_confirm=True,
        )

        self.assertEqual(self.created(), [("惜才", "xkcho")], result.text)
        self.assertEqual(self.submit_posts(), [], "fail closed: nothing may be submitted")
        self.assertIn("✅ 已加入草稿：惜才 xkcho", result.text)
        self.assertNotIn("本次未写入", result.text, "contradicts the add on the line above")
        self.assertIn("没有提交", result.text)
        self.assertIn("- 「提交」", result.text)
        self.assertIn(f"/batch/{self.http.batch_id}", result.text)
        self.assertIn("reason=batch_status:None", self.logged_reasons())

    async def test_unreadable_draft_fails_closed_with_next_step(self):
        self.use_http(FailingListHTTP())
        completed_draft_undo.start_operation_turn(self.key)
        args = {
            "platform": "qq", "platform_id": "b18-owner", "confirmed": True,
            "batch_id": self.http.batch_id, "expected_content_version": 1,
            "expected_server_snapshot_digest": "b" * 64, "expected_warning_digest": "a" * 64,
            "expected_audit_digest": "c" * 64,
        }

        result = await completed_draft_undo.invoke_with_operation_journal(
            "keytao_submit_batch", args, TOOLS.keytao_submit_batch, TOOLS.TOOL_FUNCTIONS.get,
        )

        self.assertIs(result["success"], False)
        self.assertNotIn("uncertain", result)
        self.assertEqual(self.submit_posts(), [])
        self.assertIn("没有提交", result["message"])
        self.assertIn("- 「提交」", result["message"])
        self.assertEqual(result["batchId"], self.http.batch_id)
        self.assertIn("reason=list_failed", self.logged_reasons())

    created = lambda self: [(row["word"], row["code"]) for row in self.http.rows if row["action"] == "Create"]


if __name__ == "__main__":
    unittest.main()
