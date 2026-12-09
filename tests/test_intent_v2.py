"""B1: typed semantic failures and their user-visible replies on the 翔安 ticket fixture."""

import unittest
from unittest.mock import AsyncMock, patch

from keytao_bot.harness.semantic_parser import SemanticParse, classify_failure
from keytao_bot.utils.observability import begin_turn_metrics, end_turn_metrics, mark_turn_outcome
from tests.test_intent_batch_a import BUSY, RateLimitError, XiangAnReplyTests

CONFIG = "语义服务配置异常，这条指令暂时无法处理，本次未写入，已记录错误供排查。"
UNAVAILABLE = "服务暂时不可用，本次未写入。"
WRITE_SHAPED = "翔安先用第一个编码，原来那个往后挪一下"


def status_error(name, status):
    """Offline stand-in for an OpenAI SDK APIStatusError subclass."""
    error = type(name, (Exception,), {})(f"{status} offline")
    error.status_code = status
    return error


class FailureKindTests(unittest.TestCase):
    def test_status_codes_and_sdk_names_map_to_kinds(self):
        cases = (
            (RateLimitError("429"), "rate_limit"),
            (status_error("RateLimitError", 429), "rate_limit"),
            (TimeoutError(), "timeout"),
            (type("APITimeoutError", (Exception,), {})(), "timeout"),
            (status_error("InternalServerError", 503), "server_error"),
            (status_error("APIStatusError", 402), "payment_required"),
            (status_error("BadRequestError", 400), "config_error"),
            (status_error("AuthenticationError", 401), "config_error"),
            (type("APIConnectionError", (Exception,), {})(), "connection"),
            (RuntimeError("offline"), "error"),
        )
        for error, kind in cases:
            with self.subTest(error=type(error).__name__, status=getattr(error, "status_code", None)):
                self.assertEqual(classify_failure(error), kind)

    def test_outcome_is_exactly_one_of_raw_or_failure(self):
        for kwargs in ({}, {"raw": {"op": "chat"}, "failure": "timeout"}, {"failure": "unknown_kind"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SemanticParse(**kwargs)
        self.assertFalse(SemanticParse(failure="invalid_output").unavailable)
        self.assertTrue(SemanticParse(failure="config_error").persistent)
        self.assertFalse(SemanticParse(failure="rate_limit").persistent)


class FailureReplyTests(unittest.IsolatedAsyncioTestCase):
    setUp = XiangAnReplyTests.setUp
    tearDown = XiangAnReplyTests.tearDown
    seed = XiangAnReplyTests.seed
    reply = XiangAnReplyTests.reply
    created = XiangAnReplyTests.created
    shift_calls = XiangAnReplyTests.shift_calls
    assert_untouched = XiangAnReplyTests.assert_untouched

    async def metered_reply(self, message, error):
        token = begin_turn_metrics("qq", "group")
        try:
            return await self.reply(message, model_error=error)
        finally:
            end_turn_metrics(token)

    async def test_persistent_errors_do_not_ask_for_a_retry(self):
        for error in (status_error("AuthenticationError", 401), status_error("BadRequestError", 400),
                      status_error("APIStatusError", 402)):
            with self.subTest(status=error.status_code):
                self.replay.store.delete(self.replay.author)
                self.card = self.seed()
                response = await self.reply(WRITE_SHAPED, model_error=error)
                self.assertEqual(response, CONFIG)
                self.assertNotIn("稍后", response)
                self.assert_untouched(response)

    async def test_transient_error_on_a_write_shaped_turn_keeps_the_busy_reply(self):
        response = await self.reply(WRITE_SHAPED, model_error=status_error("InternalServerError", 503))
        self.assertEqual(response, BUSY)
        self.assert_untouched(response)

    async def test_chat_and_questions_on_a_live_card_are_not_called_busy(self):
        for message in ("你好呀", "这个词怎么读"):
            with self.subTest(message=message):
                response = await self.metered_reply(message, RateLimitError("429"))
                self.assertEqual(response, "这是离线解释。")
                self.assert_untouched(response)

    async def test_failed_free_form_answer_on_a_live_card_only_says_unavailable(self):
        async def failing_generation(*args, **kwargs):
            # The orchestrator marks a transport failure on the turn and returns its remediation.
            mark_turn_outcome("error")
            return "AI 服务暂时未能完成这轮处理；本轮没有成功写入任何数据"

        generation = AsyncMock(side_effect=failing_generation)
        with patch.object(self.replay.chat, "get_ai_response_core", generation):
            response = await self.metered_reply("你好呀", RateLimitError("429"))
        self.assertEqual(response, UNAVAILABLE)
        self.assertTrue(generation.await_args.kwargs.get("preserve_pending"))
        self.assert_untouched(response)
