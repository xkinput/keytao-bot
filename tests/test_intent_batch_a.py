"""Batch A regressions: owner-bound quotes, faithful remediation, honest semantic failure, shift hint.

Reproduces the 2026-12-09 翔安 incident with the production ticket payload and a
synthetic sender: a reply to the ticket's own card saying 「加入1，顺延“想按”」
must shift exactly like 「加入1，顺延想按」.
"""

import copy
import functools
import unittest
from collections import OrderedDict
from unittest.mock import AsyncMock, patch

from keytao_bot.harness.state import _pending_add_word_from_payload
from tests.helpers import (
    REAL_CALL_TOOL,
    REAL_REVIEW_READS,
    TOOLS,
    B18RealToolTests_created,
    B18RealToolTests_setUp,
    B18RealToolTests_tearDown,
    OfflineResponse,
    b19_partial_reply_binding_DraftHTTP,
    harness,
    raw_operation,
    review,
    urlsplit,
)

# Captured at import: other suites in one discover process can leave this patched.
REAL_LOOKUP_CODES = review.lookup_codes
CARD_MESSAGE_ID = "865007764"
REMARK = (
    "喵喵审词：读音 Xiáng ān；来源 开放词典数据（CC-CEDICT）；开放拼音数据（large_pinyin）；\n"
    "权威来源、编码和常用度证据一致，允许本喵自动通过"
)
TICKET = {
    "word": "翔安",
    "phraseType": "Phrase",
    "recommendedCode": "xxxfoo",
    "candidates": [["xxxf", True], ["xxxfo", True], ["xxxfoo", False]],
    "serverCandidates": [["xxxf", True], ["xxxfo", True], ["xxxfoo", False]],
    "occupiedWords": {"xxxf": ["想按"], "xxxfo": ["心胸狭窄"]},
    "serverOccupiedWords": {"xxxf": ["想按"], "xxxfo": ["心胸狭窄"]},
    "serverEntriesByCode": {"xxxf": [["想按", 100]], "xxxfo": [["心胸狭窄", 100]]},
    "pronunciationCodes": {"xxxf": "Xiáng ān", "xxxfo": "Xiáng ān", "xxxfoo": "Xiáng ān"},
    "pronunciationRecommendedCodes": ["xxxfoo"],
    "codeRemarks": {code: REMARK for code in ("xxxf", "xxxfo", "xxxfoo")},
    "needsManualReview": False,
    "manualReviewReason": "权威来源、编码和常用度证据一致，允许本喵自动通过",
    "serverOrderingAssessments": [
        {"freeCode": "xxxfoo", "newCode": "xxxfoo", "newWord": "翔安", "occupantCode": "xxxf",
         "occupantWord": "想按", "summary": "现代语料频次不足以支持重排，维持现有排序",
         "verdict": "not_enough_evidence"},
        {"freeCode": "xxxfoo", "newCode": "xxxfoo", "newWord": "翔安", "occupantCode": "xxxfo",
         "occupantWord": "心胸狭窄", "summary": "常用度接近", "verdict": "close"},
    ],
    "shownOthersSubmitted": [],
}
SHIFTED = (sorted([("翔安", "xxxf"), ("想按", "xxxfv")]), [("想按", "xxxf")])
BUSY = "语义服务暂时繁忙，这条指令我没能理解，本次未写入，请稍后再发一次。"


class RateLimitError(Exception):
    """Offline stand-in named like the OpenAI SDK's 429 error."""


def ticket():
    return _pending_add_word_from_payload(copy.deepcopy(TICKET))


class XiangAnHTTP(b19_partial_reply_binding_DraftHTTP):
    FACTS = {
        "翔安": (["xxxf", "xxxfo", "xxxfoo"], "xiang an"),
        "想按": (["xxxf", "xxxfv", "xxxfva"], "xiang an"),
    }

    def __init__(self):
        super().__init__()
        self.entries = [
            {"word": "想按", "code": "xxxf", "type": "Phrase", "weight": 100},
            {"word": "心胸狭窄", "code": "xxxfo", "type": "Phrase", "weight": 100},
        ]

    def _response(self, method, url, kwargs):
        path = urlsplit(url).path
        if path == "/api/bot/evidence/fetch":
            return OfflineResponse({}, 404)
        if path == "/api/phrases/encode":
            word = (kwargs.get("params") or {})["word"]
            self.requests.append((method, path, {"word": word}))
            codes, pinyin = self.FACTS[word]
            return OfflineResponse({
                "input": word, "type": "二字词", "codes": codes, "altCodes": [],
                "flyKeyVariants": [], "phrasePinyins": pinyin.split(),
                "pronunciationSource": "zdic-phrase", "standardPronunciationStatus": "found",
                "chars": [{"char": char, "pinyin": syllable, "pinyins": [syllable],
                           "pronunciationLookupStatus": "found",
                           "phoneticCode": codes[0][index * 2:index * 2 + 2], "shapeCode": codes[1][4:]}
                          for index, (char, syllable) in enumerate(zip(word, pinyin.split()))],
            })
        return super()._response(method, url, kwargs)


class XiangAnReplyTests(unittest.IsolatedAsyncioTestCase):
    tearDown = B18RealToolTests_tearDown
    created = B18RealToolTests_created

    def setUp(self):
        B18RealToolTests_setUp(self)
        self.http = XiangAnHTTP()
        self.enterContext(patch.object(TOOLS.http_client, "_keytao_client", self.http))
        self.enterContext(patch.multiple(review, **REAL_REVIEW_READS, lookup_codes=REAL_LOOKUP_CODES))
        functions = {**harness._lookup_tools.TOOL_FUNCTIONS,
                     **harness._review_tools.TOOL_FUNCTIONS, **TOOLS.TOOL_FUNCTIONS}
        self.enterContext(patch.object(self.replay.chat.tool_executor, "_get_tool_function", functions.get))
        self.enterContext(patch.object(review.http_client, "guarded_fetch", AsyncMock(return_value=OfflineResponse({}, 404))))
        self.enterContext(patch.object(review, "_review_cache", OrderedDict()))
        self.enterContext(patch.object(review, "_evidence_host_failures", {}))
        self.tool_calls = []

        async def spy(name, args, *rest, **kwargs):
            self.tool_calls.append((name, copy.deepcopy(args)))
            return await REAL_CALL_TOOL(name, args, *rest, **kwargs)

        self.enterContext(patch.object(self.replay.chat, "call_tool_function", spy))
        self.warnings = self.enterContext(patch.object(
            self.replay.chat.logger, "warning", wraps=self.replay.chat.logger.warning,
        ))
        self.card = self.seed()

    def seed(self):
        store, chat = self.replay.store, self.replay.chat
        self.assertTrue(store.set(self.replay.author, ticket()))
        record = store.get_record(self.replay.author)
        card = chat._render_live_single_candidate_record(record)
        self.assertTrue(card)
        self.assertTrue(store.bind_origin_prompt_digest(self.replay.author, chat._prompt_capability_digest(card)))
        self.assertTrue(store.bind_origin_message_ids(record, [CARD_MESSAGE_ID, "548729332"]))
        self.replay.history[:] = [{"role": "assistant", "content": card}]
        self.ticket_record = record
        return card

    async def reply(self, message, *, model_error=None, message_id=CARD_MESSAGE_ID, quote=None):
        if model_error is not None:
            self.replay.client.create.side_effect = model_error
        with patch.object(harness, "ReplyReferenceInfo",
                          functools.partial(harness.ReplyReferenceInfo, message_id=message_id)):
            await self.replay.turn(
                {"message": message, "to_me": True, "quote_target": quote or self.card},
                raw_operation(op="other", refers_to_pending=True),
            )
        return self.replay.last_response

    def deleted(self):
        return [(row["word"], row["code"]) for row in self.http.rows if row["action"] == "Delete"]

    def shift_calls(self):
        return [args for name, args in self.tool_calls if name == "keytao_shift_phrase_code"]

    def assert_shifted(self, response):
        self.assertEqual((sorted(self.created()), self.deleted()), SHIFTED, response)
        # Preview then digest-bound confirm: both calls carry the same plan target.
        self.assertEqual({(args["word"], args["target_code"]) for args in self.shift_calls()},
                         {("翔安", "xxxf")}, response)
        self.assertIn("想按", response)
        self.assertIn("xxxfv", response)

    def assert_untouched(self, response):
        self.assertEqual(self.http.writes, [], response)
        self.assertEqual(self.shift_calls(), [], response)
        self.assertIs(self.replay.store.get_record(self.replay.author), self.ticket_record, response)

    async def test_incident_quoted_occupant_shifts_like_unquoted(self):
        self.assert_shifted(await self.reply("加入1，顺延“想按”"))

    async def test_incident_quoted_occupant_shifts_while_model_rate_limited(self):
        self.assert_shifted(await self.reply("加入1，顺延“想按”", model_error=RateLimitError("429")))

    async def test_unquoted_reference_shift(self):
        self.assert_shifted(await self.reply("加入1，顺延想按"))

    async def test_card_hint_command_shifts(self):
        hint = "要顺延占位词：「加入1，顺延 想按」"
        self.assertIn(hint, self.card.splitlines())
        self.assert_shifted(await self.reply("加入1，顺延 想按"))

    async def test_delivered_card_carries_hint_and_quoted_reply_shifts(self):
        self.replay.store.delete(self.replay.author)
        self.replay.history.clear()
        await self.replay.turn({"message": "加词 翔安", "to_me": True},
                               raw_operation(op="add", operands=["翔安"], codes=[]))
        card = self.replay.last_response
        self.assertIn("要顺延占位词：「加入1，顺延 想按」", card.splitlines())
        await self.replay.turn({"message": "加入1，顺延“想按”", "to_me": True, "quote_target": card},
                               raw_operation(op="other", refers_to_pending=True))
        self.assertEqual((sorted(self.created()), self.deleted()), SHIFTED, self.replay.last_response)
        self.assertIn("想按 xxxf→xxxfv", self.replay.last_response)

    async def test_explicit_report_marker_is_still_refused_without_action_changing_fix(self):
        response = await self.reply("他说加入1，顺延“想按”")
        self.assert_untouched(response)
        self.assertNotIn("「加入」（翔安）", response)

    async def test_owner_bound_quote_is_not_called_reported_speech(self):
        response = await self.reply("加入1，顺延“非连”")
        self.assert_untouched(response)
        self.assertNotIn("引用或转述", response)

    async def test_quoted_reply_to_another_message_is_not_executed(self):
        self.assert_untouched(await self.reply(
            "加入1，顺延“想按”", message_id="999", quote="「心胸狭窄」已在词库：xxxfo",
        ))

    async def test_semantic_failure_with_live_ticket_is_reported_honestly(self):
        response = await self.reply("翔安先用第一个编码，原来那个往后挪一下", model_error=RateLimitError("429"))
        self.assertEqual(response, BUSY)
        self.assert_untouched(response)
        self.assertTrue(any(
            "[semantic_parse] failed=RateLimitError user_visible=1" in str(call.args[0])
            for call in self.warnings.call_args_list
        ), self.warnings.call_args_list)

    async def test_closed_card_reply_is_unaffected_by_semantic_failure(self):
        response = await self.reply("加入", model_error=RateLimitError("429"))
        self.assertEqual(self.created(), [("翔安", "xxxfoo")], response)
        self.assertNotIn(BUSY, response)


class RemediationTests(unittest.TestCase):
    def setUp(self):
        from keytao_bot.plugins import chat_routing

        self.routing = chat_routing
        self.state = ticket()

    def rejection(self, message):
        return self.routing._pending_assent_rejection_response(self.state, message) or ""

    def test_question_with_selection_and_shift_gets_no_action_changing_suggestion(self):
        response = self.rejection("加入1，顺延“想按”？")
        self.assertTrue(response)
        self.assertNotIn("「加入」（", response)

    def test_extra_action_gets_no_action_changing_suggestion(self):
        response = self.rejection("加入，然后删除心胸狭窄")
        self.assertTrue(response)
        self.assertNotIn("「加入」（", response)

    def test_plain_question_still_suggests_plain_assent(self):
        self.assertIn("「加入」（翔安）", self.rejection("加入吗？"))


def load_tests(loader, standard_tests, pattern):
    return unittest.TestSuite(
        loader.loadTestsFromTestCase(case) for case in (XiangAnReplyTests, RemediationTests)
    )


if __name__ == "__main__":
    unittest.main()
