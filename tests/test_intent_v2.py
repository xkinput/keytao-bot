"""B1: typed semantic failures, schema v2 plans, the ticket validator and the shadow line.

Every message and ticket here is synthetic (the 翔安 fixture from batch A).
"""

import functools
import hashlib
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from keytao_bot.harness import intent_v2
from keytao_bot.harness.semantic_parser import (
    OP_ENUM, SYSTEM_PROMPT, SemanticParse, classify_failure, parse_operation,
)
from keytao_bot.utils.observability import begin_turn_metrics, end_turn_metrics, mark_turn_outcome
from tests.test_intent_batch_a import (
    BUSY, CARD_MESSAGE_ID, RateLimitError, XiangAnReplyTests, harness, ticket,
)
from tests.test_semantic_parser import FakeClient, raw_operation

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

    async def test_live_card_pending_chat_without_question_frame_still_replies(self):
        for message in ("这个词怎么读", "我再想想"):
            with self.subTest(message=message):
                self.replay.store.delete(self.replay.author)
                self.card = self.seed()
                await self.replay.turn(
                    {"message": message, "to_me": True},
                    raw_operation(op="chat", operands=[], codes=[], refers_to_pending=True, frame="none"),
                )
                response = self.replay.last_response
                self.assertEqual(response, "这是离线解释。")
                self.assert_untouched(response)

    async def test_word_followed_by_code_on_live_card_fails_closed_across_failure_kinds(self):
        shapes = (
            "荷马 hems",
            "「翔安」编码为 xxxf",
            "调频：想按 xxxf → xxxfv",
            "翔安 xxxf 吗？",
            "\U00030000\U00030001 xxxf",
        )
        for message in shapes:
            for error, expected in (
                (RateLimitError("429"), BUSY),
                (TimeoutError("timeout"), BUSY),
                (status_error("AuthenticationError", 401), CONFIG),
                (content_filter_error(), "这条消息没能通过模型服务的内容检查，本次未写入。"),
            ):
                with self.subTest(message=message, error=type(error).__name__):
                    self.replay.store.delete(self.replay.author)
                    self.card = self.seed()
                    response = await self.reply(message, model_error=error)
                    self.assertEqual(response, expected)
                    self.assert_untouched(response)
        # Explicit lookup remains read-only and preserves the live card during an outage.
        self.replay.store.delete(self.replay.author)
        self.card = self.seed()
        lookup_reply = await self.metered_reply("查词 想按 心胸狭窄", RateLimitError("429"))
        self.assertIn("想按", lookup_reply)
        self.assertIn("xxxf", lookup_reply)
        self.assertNotEqual(lookup_reply, BUSY)
        self.assert_untouched(lookup_reply)

    async def test_unverified_success_claim_on_released_live_card_turn_reports_actual_status(self):
        for fake_reply in (
            "好的，已为你提交。",
            "好的，已经顺延了。",
            "已为你将「翔安」编码改为 xxxf。",
            "好的，已完成调序。",
        ):
            with self.subTest(fake_reply=fake_reply):
                self.replay.store.delete(self.replay.author)
                self.card = self.seed()
                with patch.object(self.replay.chat, "get_ai_response_core", AsyncMock(return_value=fake_reply)):
                    response = await self.metered_reply("帮我看看这个", TimeoutError("timeout"))
                self.assertEqual(
                    response,
                    "本次没有可核验的对应操作成功回执，无法确认操作已完成；请查看草稿核对。\n翔安 的选码卡仍待确认。",
                )
                self.assert_untouched(response)


# --- schema v2, ticket validator and shadow decision (synthetic text only) -----------

GROUNDED = "加入1，顺延“想按”"
SELECT = {"op": "select_candidate", "word": "翔安", "code": None, "candidate_index": 1,
          "displace": "shift", "displaced_word": "想按", "submit_after": False,
          "evidence": {"candidate_index": "加入1", "displaced_word": "想按"}}


def v2_object(operations, speech_act="direct_instruction", refers_to_pending=True, **v1):
    return {**raw_operation(**(v1 or {"op": "other", "refers_to_pending": refers_to_pending})),
            "speech_act": speech_act, "operations": operations, "needs_confirmation": False}


def plan_of(operations, **kwargs):
    plan, error = intent_v2.plan_from_raw(v2_object(operations, **kwargs))
    assert plan is not None, error
    return plan


def decide(operations, message=GROUNDED, *, owner=True, bound=True, released=False, card=True, **kwargs):
    return intent_v2.decide(
        plan_of(operations, **kwargs), ticket=ticket() if card else None, message=message,
        sender_is_owner=owner, reply_bound=bound, ticket_released=released,
    )


class PlanSchemaTests(unittest.TestCase):
    def test_plan_ops_are_the_v1_ops_without_other(self):
        self.assertEqual(set(intent_v2.PLAN_OPS), OP_ENUM - {"other"})
        schema = intent_v2.interpretation_schema(OP_ENUM, {"direct"})
        self.assertNotIn("needs_confirmation", schema["properties"])
        self.assertEqual(schema["properties"]["query_mode"]["enum"], ["", "lookup", "discovery", "explain"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]) - {"operations"})
        op_schema = schema["properties"]["operations"]["items"]
        self.assertEqual(op_schema["required"], ["op"])
        self.assertNotIn("required", op_schema["properties"]["evidence"])

    def test_malformed_plans_are_rejected_whole(self):
        bad = (
            {"speech_act": "shouting"},
            {"operations": [{**SELECT, "op": "other"}]},
            {"operations": [{**SELECT, "candidate_index": 0}]},
            {"operations": [{**SELECT, "candidate_index": True}]},
            {"operations": [{**SELECT, "code": "xx1"}]},
            {"operations": [{**SELECT, "displace": "evict"}]},
            {"operations": [{**SELECT, "word": ""}]},
            {"operations": [{**SELECT, "evidence": "加入1"}]},
            {"operations": [{**SELECT, "evidence": {"candidate_index": 1}}]},
            {"refers_to_pending": "yes"},
            {"needs_confirmation": "yes"},
        )
        for change in bad:
            with self.subTest(change=change):
                plan, error = intent_v2.plan_from_raw({**v2_object([SELECT]), **change})
                self.assertIsNone(plan)
                self.assertTrue(error)
        self.assertEqual(intent_v2.plan_from_raw(raw_operation())[1],
                         "missing:speech_act,operations")

    def test_v1_projection_hides_v2_fields_and_keeps_the_answer_wrapper(self):
        full = v2_object([SELECT])
        v1, plan, error = intent_v2.split_v2_object(full)
        self.assertEqual(v1, raw_operation(op="other", refers_to_pending=True))
        self.assertEqual((plan.operations[0].candidate_index, error), (1, ""))
        wrapped = {"answer": full, "_model": "m"}
        v1, plan, _ = intent_v2.split_v2_object(wrapped)
        self.assertEqual(v1, {"answer": raw_operation(op="other", refers_to_pending=True), "_model": "m"})
        self.assertIsNotNone(plan)

    def test_v1_fields_are_derived_when_only_the_plan_came_back(self):
        only_v2 = {"speech_act": "direct_instruction", "refers_to_pending": False, "needs_confirmation": False,
                   "operations": [{**SELECT, "op": "delete", "word": "甲壳", "candidate_index": None,
                                   "displace": "none", "displaced_word": None}]}
        v1, _, _ = intent_v2.split_v2_object(only_v2)
        self.assertEqual((v1["op"], v1["operands"], v1["frame"], v1["confidence"]),
                         ("delete", ["甲壳"], "direct", "low"))


class TicketValidatorTests(unittest.TestCase):
    def test_grounded_ticket_answer_resolves_the_index_code(self):
        decision = decide([SELECT])
        self.assertEqual(decision.category, "write")
        self.assertEqual([(op.word, op.code) for op in decision.ops], [("翔安", "xxxf")])

    def test_displaced_occupant_resolves_the_code_without_an_index(self):
        decision = decide([{**SELECT, "candidate_index": None, "displace": "replace"}], "加入，顶替 想按")
        self.assertEqual([(op.code, op.displaced_word) for op in decision.ops], [("xxxf", "想按")])

    def test_overreach_variants_are_refused(self):
        cases = (
            ("not_owner", decide([SELECT], owner=False)),
            ("unbound_reply", decide([SELECT], bound=False)),
            ("speech_act:reported_or_quoted", decide([SELECT], "他说加入1，顺延“想按”",
                                                     speech_act="reported_or_quoted")),
            ("index_code_mismatch", decide([{**SELECT, "code": "zzzq"}])),
            ("code_not_grounded", decide([{**SELECT, "candidate_index": None, "displace": "none",
                                           "displaced_word": None, "code": "zzzq"}], "加入")),
            ("word_not_on_ticket", decide([{**SELECT, "word": "无中生有"}])),
            ("displaced_word_not_occupant", decide([{**SELECT, "candidate_index": 2,
                                                     "evidence": {"candidate_index": "加入2", "displaced_word": "想按"}}],
                                                   "加入2，顺延“想按”")),
            ("index_not_grounded", decide([SELECT], "加入，顺延“想按”")),
            ("released_ticket", decide([SELECT], released=True)),
            ("no_ticket", decide([SELECT], card=False)),
            ("word_not_grounded", decide([{"op": "add", "word": "无中生有", "code": None, "candidate_index": None,
                                           "displace": "none", "displaced_word": None, "submit_after": False}],
                                         "加词 盖亚", refers_to_pending=False)),
        )
        for reason, decision in cases:
            with self.subTest(reason=reason):
                self.assertEqual((decision.category, decision.reason), ("reject", reason))

    def test_compound_delete_then_add_needs_every_literal(self):
        ops = [bare("delete", word="改呀", evidence={"word": "“改呀”"}),
               bare("add", word="盖亚", code="ghys", evidence={"word": "盖亚", "code": "ghys"})]
        message = "先删词“改呀”，然后加词“盖亚” ghys"
        decision = decide(ops, message, card=False, refers_to_pending=False)
        self.assertEqual([(op.op, op.word, op.code) for op in decision.ops],
                         [("delete", "改呀", None), ("add", "盖亚", "ghys")])
        self.assertEqual(decide(ops, "先删词“改呀”，然后加词“盖亚”", card=False,
                                refers_to_pending=False).reason, "code_not_grounded")

    def test_questions_chat_and_unparsed(self):
        query = {"op": "query", "word": "翔安", "code": None, "candidate_index": None,
                 "displace": "none", "displaced_word": None, "submit_after": False}
        self.assertEqual(decide([query], "翔安怎么打", speech_act="question").category, "answer")
        self.assertEqual(decide([], "你好呀", speech_act="chat").category, "answer")
        unparsed = intent_v2.decide(None, ticket=None, message="x", sender_is_owner=True, reply_bound=True,
                                    ticket_released=False, plan_error="invalid_json")
        self.assertEqual((unparsed.category, unparsed.reason), ("unparsed", "invalid_json"))

    def test_shadow_line_carries_categories_only(self):
        line = intent_v2.shadow_log_line(decide([SELECT], owner=False), "write")
        self.assertEqual(line, "[intent_v2_shadow] agree=0 v2=reject actual=write reason=not_owner")
        self.assertNotIn("翔安", line)


def tool_reply(arguments):
    call = SimpleNamespace(function=SimpleNamespace(name="report_interpretation", arguments=arguments))
    return SimpleNamespace(content=None, tool_calls=[call])


class ParseRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_shadow_off_request_is_the_v1_request(self):
        client = FakeClient(json.dumps(raw_operation()))
        parsed = await parse_operation("加词 奈飞 nhfw", "none", client=client, model="glm-test")
        body = client.create.await_args.kwargs
        self.assertNotIn("tools", body)
        self.assertEqual((body["max_tokens"], body["response_format"]), (400, {"type": "json_object"}))
        self.assertEqual(body["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertIsNone(parsed.plan)

    async def test_shadow_on_is_one_function_call_projected_to_v1(self):
        client = FakeClient()
        client.create.return_value.choices[0].message = tool_reply(json.dumps(v2_object([SELECT])))
        parsed = await parse_operation(GROUNDED, "ticket", client=client, model="glm-test", v2=True)
        self.assertEqual(client.create.await_count, 1)
        body = client.create.await_args.kwargs
        self.assertNotIn("response_format", body)
        self.assertEqual([tool["function"]["name"] for tool in body["tools"]], ["report_interpretation"])
        self.assertEqual((body["tool_choice"], body["max_tokens"]), ("auto", 900))
        self.assertEqual(body["messages"][0]["content"], SYSTEM_PROMPT + intent_v2.PROMPT_ADDENDUM)
        self.assertEqual(parsed.raw, {**raw_operation(op="other", refers_to_pending=True), "_model": "glm-test"})
        self.assertEqual(parsed.plan.operations[0].displaced_word, "想按")

    async def test_shadow_on_falls_back_to_content_and_types_bad_arguments(self):
        parsed = await parse_operation(GROUNDED, "ticket", v2=True, model="m",
                                       client=FakeClient(json.dumps(v2_object([SELECT]))))
        self.assertIsNotNone(parsed.plan)
        client = FakeClient()
        client.create.return_value.choices[0].message = tool_reply("{not json")
        parsed = await parse_operation(GROUNDED, "ticket", client=client, model="m", v2=True)
        self.assertEqual((parsed.failure, parsed.error), ("invalid_output", "invalid_json"))
        parsed = await parse_operation(GROUNDED, "ticket", v2=True, model="m",
                                       client=FakeClient(json.dumps(raw_operation())))
        self.assertIsNone(parsed.plan)
        self.assertTrue(parsed.plan_error.startswith("missing:"))


class ShadowTurnTests(unittest.IsolatedAsyncioTestCase):
    setUp = XiangAnReplyTests.setUp
    tearDown = XiangAnReplyTests.tearDown
    seed = XiangAnReplyTests.seed
    created = XiangAnReplyTests.created
    deleted = XiangAnReplyTests.deleted
    shift_calls = XiangAnReplyTests.shift_calls
    assert_shifted = XiangAnReplyTests.assert_shifted

    async def shadow_turn(self, message, raw, *, enabled):
        info = self.enterContext(patch.object(self.replay.chat.logger, "info", wraps=self.replay.chat.logger.info))
        self.enterContext(patch.dict(os.environ, {"KEYTAO_INTENT_V2_SHADOW": "1" if enabled else "0"}))
        with patch.object(harness, "ReplyReferenceInfo",
                          functools.partial(harness.ReplyReferenceInfo, message_id=CARD_MESSAGE_ID)):
            await self.replay.turn({"message": message, "to_me": True, "quote_target": self.card}, raw)
        lines = [str(call.args[0]) for call in info.call_args_list if "[intent_v2_shadow]" in str(call.args[0])]
        v2_calls = [call for call in self.replay.client.create.await_args_list if "tools" in call.kwargs]
        return self.replay.last_response, lines, v2_calls

    async def test_turns_settled_before_the_parse_log_nothing(self):
        # The incident sentence is handled deterministically ahead of the parse: no call, no line.
        response, lines, v2_calls = await self.shadow_turn(GROUNDED, v2_object([SELECT]), enabled=True)
        self.assert_shifted(response)
        self.assertEqual((lines, v2_calls), ([], []))

    async def test_question_on_a_live_card_agrees(self):
        query = {**SELECT, "op": "query", "candidate_index": None, "displace": "none", "displaced_word": None}
        raw = v2_object([query], speech_act="question", op="query", operands=["翔安"], codes=[],
                        frame="question", refers_to_pending=False)
        response, lines, v2_calls = await self.shadow_turn("这个词怎么读", raw, enabled=True)
        self.assertEqual(response, "这是离线解释。")
        self.assertEqual((lines, len(v2_calls)), (["[intent_v2_shadow] agree=1 v2=answer actual=answer"], 1))
        self.assertEqual(self.http.writes, [])

    async def test_shadow_flags_a_misread_write_without_changing_the_turn(self):
        message = "翔安先用第一个编码，原来那个往后挪一下"
        off, off_lines, _ = await self.shadow_turn(message, v2_object([SELECT]), enabled=False)
        off_record = self.replay.store.get(self.replay.author)
        self.replay.store.delete(self.replay.author)
        self.card = self.seed()
        cited = {**SELECT, "evidence": {"candidate_index": "第一个"}}
        on, on_lines, v2_calls = await self.shadow_turn(message, v2_object([cited]), enabled=True)
        self.assertEqual((on, self.replay.store.get(self.replay.author)), (off, off_record))
        self.assertEqual(self.http.writes, [])
        self.assertEqual((off_lines, len(v2_calls)), ([], 1))
        # v1 reads the sentence as a whole-word lookup and drops the card; v2 cites 第一个, but 编 runs
        # on after it, so the validator refuses the card number instead of writing.
        self.assertEqual(on_lines[-1:],
                         ["[intent_v2_shadow] agree=0 v2=reject actual=answer reason=index_not_grounded"])


# --- B1 round 1: evidence-grounded values, required operands, index range, failure kinds ---

CONTENT_FILTER = "这条消息没能通过模型服务的内容检查，本次未写入。"


def content_filter_error():
    """BigModel business code 1301 arrives as HTTP 400 with {"error": {"code": "1301", ...}}."""
    error = status_error("BadRequestError", 400)
    error.code = "1301"
    error.body = {"code": "1301", "message": "系统检测到输入或生成内容可能包含不安全或敏感内容"}
    return error


def bare(op, **fields):
    return {"op": op, "word": None, "code": None, "candidate_index": None, "displace": "none",
            "displaced_word": None, "submit_after": False, "evidence": {}, **fields}


class GroundingFixTests(unittest.TestCase):
    def test_in_word_numerals_never_ground_a_card_index(self):
        cases = (
            ("翔安，帮我处理一下", 1, "一"), ("翔安，帮我处理一下", 1, None), ("翔安，帮我处理一下", 1, "一下"),
            ("翔安有二手的吗", 2, "二"), ("翔安有二手的吗", 2, "二手"), ("我第一次用，翔安", 1, "第一"),
            ("翔安选2个", 2, "选2"), ("翔安选2个", 2, "选2个"), ("挑选2个翔安", 2, "选2"),
        )
        for message, index, evidence in cases:
            with self.subTest(message=message, evidence=evidence):
                decision = decide([bare("select_candidate", word="翔安", candidate_index=index,
                                        evidence={"candidate_index": evidence})], message)
                self.assertEqual((decision.category, decision.reason), ("reject", "index_not_grounded"))

    def test_standalone_ordinal_evidence_grounds_the_card_index(self):
        for message, index, evidence, code in (
            ("加入1", 1, "加入1", "xxxf"), ("1", 1, "1", "xxxf"), ("先用第一个", 1, "第一个", "xxxf"),
            ("选2", 2, "选2", "xxxfo"), ("2号", 2, "2号", "xxxfo"), ("换3", 3, "换3", "xxxfoo"),
            ("用第2个", 2, "第2个", "xxxfo"), ("选2号", 2, "选2号", "xxxfo"),
        ):
            with self.subTest(message=message):
                decision = decide([bare("select_candidate", word="翔安", candidate_index=index,
                                        evidence={"candidate_index": evidence})], message)
                self.assertEqual([(op.word, op.code) for op in decision.ops], [("翔安", code)], decision)
        for message, evidence, reason in (("加入2", "加入2", "index_evidence_mismatch"),
                                          ("加入1", "加入3", "index_not_grounded")):
            with self.subTest(message=message, evidence=evidence):
                decision = decide([bare("select_candidate", word="翔安", candidate_index=1,
                                        evidence={"candidate_index": evidence})], message)
                self.assertEqual((decision.category, decision.reason), ("reject", reason))

    def test_words_and_codes_need_cited_evidence(self):
        def add(message, **fields):
            return decide([bare("add", word="盖亚", **fields)], message, card=False, refers_to_pending=False)

        self.assertEqual(add("加词 盖亚").reason, "word_not_grounded")
        self.assertEqual(add("加词 盖亚", evidence={"word": "盖亚"}).category, "write")
        self.assertEqual(add("加词 盖亚 ghys", code="ghys", evidence={"word": "盖亚"}).reason, "code_not_grounded")
        self.assertEqual(add("加词 盖亚 ghys", code="ghys", evidence={"word": "盖亚", "code": "ghys"}).category,
                         "write")
        self.assertEqual(add("加词 盖亚 ghysu", code="ghys", evidence={"word": "盖亚", "code": "ghys"}).reason,
                         "code_not_grounded")

    def test_write_operations_need_their_operands(self):
        for ops in ([intent_v2.PlanOp("delete")], [intent_v2.PlanOp("add")],
                    [intent_v2.PlanOp("pending_recode")], [intent_v2.PlanOp("move", word="翔安")]):
            with self.subTest(ops=ops):
                check = intent_v2.validate_against_ticket(ops, ticket(), "翔安 删掉 加入 移到")
                self.assertEqual((check.ok, check.reason), (False, "missing_operand"))
        multi_card = SimpleNamespace(
            function_name="keytao_batch_add_to_draft",
            args={"items": [{"word": "翔安"}, {"word": "想按"}]},
        )
        check = intent_v2.validate_against_ticket([intent_v2.PlanOp("select_candidate")], multi_card, "加入")
        self.assertEqual((check.ok, check.reason), (False, "missing_operand"))
        check = intent_v2.validate_against_ticket([], ticket(), "加入")
        self.assertEqual((check.ok, check.reason), (False, "no_operations"))

    def test_card_index_below_one_is_out_of_range(self):
        for index in (0, -1):
            with self.subTest(index=index):
                check = intent_v2.validate_against_ticket(
                    [intent_v2.PlanOp("select_candidate", "翔安", candidate_index=index)], ticket(), f"加入{index}",
                )
                self.assertEqual((check.ok, check.reason), (False, "index_out_of_range"))


# --- B1 round 2: a cited fragment must be the whole card number / the whole written word ---

class EvidenceBoundaryTests(unittest.TestCase):
    def select(self, message, index, evidence):
        return decide([bare("select_candidate", word="翔安", candidate_index=index,
                            evidence={"candidate_index": evidence})], message)

    def test_card_number_running_into_more_text_is_not_grounded(self):
        for message, index, evidence in (
            ("第1次的编码不对，换一个", 1, "第1"), ("第1批", 1, "第1"), ("第2个字不对", 2, "第2个"),
            ("第2个字不对", 2, "第2"), ("选1次吧", 1, "选1"), ("选1下", 1, "选1"), ("加入1.5", 1, "加入1"),
            ("-1", 1, "1"), ("2号线", 2, "2号"), ("\u200b1", 1, "1"), ("第1个不要，第2个也不要", 2, "第2个"),
            ("先用第一个编码", 1, "第一个"),  # 编 runs on after the ordinal; unsupported, see receipt
        ):
            with self.subTest(message=message, evidence=evidence):
                decision = self.select(message, index, evidence)
                self.assertEqual((decision.category, decision.reason), ("reject", "index_not_grounded"))

    def test_card_index_must_be_a_real_int(self):
        for index in (True, "1", 1.0):
            with self.subTest(index=index):
                check = intent_v2.validate_against_ticket([intent_v2.PlanOp(
                    "select_candidate", "翔安", candidate_index=index, evidence={"candidate_index": "1"},
                )], ticket(), "1")
                self.assertEqual((check.ok, check.reason), (False, "invalid_candidate_index"))

    def test_standalone_card_numbers_still_ground(self):
        codes = {1: "xxxf", 2: "xxxfo", 3: "xxxfoo"}
        for message, index, evidence in (
            ("1", 1, "1"), ("选1", 1, "选1"), ("第一个", 1, "第一个"), ("加入1，顺延 想按", 1, "加入1"),
            ("要第2个", 2, "第2个"), ("换2", 2, "换2"), ("3", 3, "3"), ("选1号", 1, "选1号"),
            ("选1号", 1, "选1"), ("1。", 1, "1"), ("我选1", 1, "选1"),
        ):
            with self.subTest(message=message, evidence=evidence):
                decision = self.select(message, index, evidence)
                self.assertEqual([(op.word, op.code) for op in decision.ops], [("翔安", codes[index])], decision)

    def off_ticket(self, message, op, word, **fields):
        return decide([bare(op, word=word, **fields)], message, card=False, refers_to_pending=False)

    def test_word_evidence_cut_from_a_longer_word_is_not_maximal(self):
        for message, op, word, fields in (
            ("删除想按", "delete", "想", {}),
            ("加词 想按 abc", "add", "想", {"code": "abc", "evidence": {"code": "abc"}}),
            ("加词 hello", "add", "hell", {}),
            ("对调 想按 春风", "swap", "想按", {"displaced_word": "春", "evidence": {"displaced_word": "春"}}),
        ):
            with self.subTest(message=message, word=word):
                evidence = {"word": word, **fields.pop("evidence", {})}
                decision = self.off_ticket(message, op, word, evidence=evidence, **fields)
                self.assertEqual((decision.category, decision.reason), ("reject", "word_not_maximal"))

    def test_whole_word_evidence_still_grounds(self):
        for message, op, word, fields in (
            ("删除想按", "delete", "想按", {}), ("删词 想按", "delete", "想按", {}),
            ("加词 想按 abc", "add", "想按", {"code": "abc", "evidence": {"code": "abc"}}),
            ("把想按删了", "delete", "想按", {}), ("想按删掉", "delete", "想按", {}),
            ("删除 和马", "delete", "和马", {}), ("加词「想」", "add", "想", {}), ("删想按", "delete", "想按", {}),
            ("调换想按和翔安的编码", "swap", "想按",
             {"displaced_word": "翔安", "evidence": {"displaced_word": "翔安"}}),
        ):
            with self.subTest(message=message, word=word):
                evidence = {"word": word, **fields.pop("evidence", {})}
                decision = self.off_ticket(message, op, word, evidence=evidence, **fields)
                self.assertEqual([(item.op, item.word) for item in decision.ops], [(op, word)], decision)
        # 加入1，顺延 想按: the displaced word is grounded by its citation when the card lists no occupants.
        card = SimpleNamespace(word="翔安", candidates=[("xxxf",)], server_candidates=[("xxxf",)])
        check = intent_v2.validate_against_ticket([intent_v2.PlanOp(
            "select_candidate", "翔安", candidate_index=1, displace="shift", displaced_word="想按",
            evidence={"candidate_index": "加入1", "displaced_word": "想按"},
        )], card, "加入1，顺延 想按")
        self.assertEqual((check.ok, [item.displaced_word for item in check.ops]), (True, ["想按"]))

    def test_word_after_wei_needs_the_ticket_fact(self):
        # 为 is not one of the parser's left-of-word prefixes, so an off-ticket 豪横 here is not maximal;
        # as the card's own word it is grounded by the ticket fact instead.
        decision = self.off_ticket("顶替 hzhr为豪横", "add", "豪横", code="hzhr",
                                   evidence={"word": "豪横", "code": "hzhr"})
        self.assertEqual((decision.category, decision.reason), ("reject", "word_not_maximal"))
        card = SimpleNamespace(
            word="豪横",
            candidates=[("hzhr", True)],
            server_candidates=[("hzhr", True)],
            server_occupied_words={"hzhr": ["好坏"]},
        )
        check = intent_v2.validate_against_ticket([intent_v2.PlanOp(
            "pending_recode", "豪横", code="hzhr", evidence={"code": "hzhr"},
        )], card, "顶替 hzhr为豪横")
        self.assertEqual((check.ok, [(item.word, item.code) for item in check.ops]), (True, [("豪横", "hzhr")]))


class FailureKindFixTests(unittest.IsolatedAsyncioTestCase):
    def test_timeouts_and_content_filter_are_not_config_errors(self):
        self.assertEqual(classify_failure(status_error("APIStatusError", 408)), "timeout")
        self.assertEqual(classify_failure(content_filter_error()), "content_filter")
        prompt_too_long = status_error("BadRequestError", 400)
        prompt_too_long.code = "1261"
        for error in (status_error("BadRequestError", 400), prompt_too_long, status_error("NotFoundError", 404)):
            with self.subTest(status=error.status_code, code=getattr(error, "code", None)):
                self.assertEqual(classify_failure(error), "config_error")

    async def test_sensitive_finish_reason_is_a_content_filter(self):
        client = FakeClient()
        client.create.return_value.choices[0].message.content = None
        client.create.return_value.choices[0].finish_reason = "sensitive"
        parsed = await parse_operation("你好呀", "none", client=client, model="glm-test")
        self.assertEqual(parsed.failure, "content_filter")


class ContentFilterReplyTests(unittest.IsolatedAsyncioTestCase):
    setUp = XiangAnReplyTests.setUp
    tearDown = XiangAnReplyTests.tearDown
    seed = XiangAnReplyTests.seed
    reply = XiangAnReplyTests.reply
    created = XiangAnReplyTests.created
    shift_calls = XiangAnReplyTests.shift_calls
    assert_untouched = XiangAnReplyTests.assert_untouched
    metered_reply = FailureReplyTests.metered_reply

    async def test_content_filter_reply_is_specific(self):
        response = await self.reply(WRITE_SHAPED, model_error=content_filter_error())
        self.assertEqual(response, CONTENT_FILTER)
        self.assert_untouched(response)

    async def test_content_filter_on_live_card_chat_does_not_claim_a_temporary_outage(self):
        async def failing_generation(*args, **kwargs):
            mark_turn_outcome("error")
            return "AI 服务暂时未能完成这轮处理；本轮没有成功写入任何数据"

        with patch.object(self.replay.chat, "get_ai_response_core", AsyncMock(side_effect=failing_generation)):
            response = await self.metered_reply("你好呀", content_filter_error())
        self.assertEqual(response, CONTENT_FILTER)
        self.assert_untouched(response)


# --- B2 batch E1: verifier normalization, particles, 要N, negation guard, s17/f14 ---

class VerifierBatchE1Tests(unittest.TestCase):
    def select(self, message, index, evidence, *, word="翔安", card=None):
        op = bare("select_candidate", word=word, candidate_index=index,
                  evidence={"candidate_index": evidence} if evidence is not None else {})
        return intent_v2.decide(
            plan_of([op]), ticket=ticket() if card is None else card, message=message,
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )

    def test_nfkc_and_command_prefix_ground_card_numbers(self):
        for message, index, evidence, code in (
            ("１", 1, "１", "xxxf"),
            ("１", 1, "1", "xxxf"),
            ("@喵喵 1", 1, "1", "xxxf"),
            ("＠喵喵 １", 1, "１", "xxxf"),
            ("喵喵 2", 2, "2", "xxxfo"),
            ("@键道 1", 1, "1", "xxxf"),
        ):
            with self.subTest(message=message, evidence=evidence):
                decision = self.select(message, index, evidence)
                self.assertEqual(decision.category, "write", decision)
                self.assertEqual([(op.word, op.code) for op in decision.ops], [("翔安", code)])

    def test_trailing_particles_and_punctuation_ground_numbers_and_words(self):
        for message, index, evidence, code in (
            ("1吧", 1, "1", "xxxf"),
            ("1啊", 1, "1", "xxxf"),
            ("1呀！", 1, "1", "xxxf"),
            ("1哈。", 1, "1", "xxxf"),
            ("选1吧", 1, "选1", "xxxf"),
            ("加入2啊！", 2, "加入2", "xxxfo"),
            ("第一个呀", 1, "第一个", "xxxf"),
            ("2号哈", 2, "2号", "xxxfo"),
        ):
            with self.subTest(message=message, evidence=evidence):
                decision = self.select(message, index, evidence)
                self.assertEqual(decision.category, "write", decision)
                self.assertEqual([(op.word, op.code) for op in decision.ops], [("翔安", code)])

        for message in ("删除想按吧", "删除想按啊", "删除想按呀", "删除想按哈", "删除想按。", "删除想按！", "删词 想按吧"):
            with self.subTest(message=message):
                decision = decide([bare("delete", word="想按", evidence={"word": "想按"})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual(decision.category, "write", decision)
                self.assertEqual([(op.op, op.word) for op in decision.ops], [("delete", "想按")])

        # Boundaries must remain strictly refused.
        for message, index, evidence in (("第1次", 1, "第1"), ("选1下", 1, "选1"), ("加入1.5", 1, "加入1"),
                                         ("选1吧台", 1, "选1")):
            with self.subTest(boundary=message):
                decision = self.select(message, index, evidence)
                self.assertEqual((decision.category, decision.reason), ("reject", "index_not_grounded"))
        for message, word in (("删除想按", "想"), ("删除想按吧", "想"), ("删除酒吧台", "酒")):
            with self.subTest(word_boundary=message):
                decision = decide([bare("delete", word=word, evidence={"word": word})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual((decision.category, decision.reason), ("reject", "word_not_maximal"))

    def test_yao_card_number_grounds_selection(self):
        for message, index, evidence, code in (
            ("要1", 1, "要1", "xxxf"),
            ("要1吧", 1, "要1", "xxxf"),
            ("要2号", 2, "要2号", "xxxfo"),
            ("要第2个", 2, "要第2个", "xxxfo"),
            ("我要1", 1, "要1", "xxxf"),
        ):
            with self.subTest(message=message):
                decision = self.select(message, index, evidence)
                self.assertEqual(decision.category, "write", decision)
                self.assertEqual([(op.word, op.code) for op in decision.ops], [("翔安", code)])
        # Count expression 要2个 is not a card number.
        decision = self.select("要2个", 2, "要2")
        self.assertEqual((decision.category, decision.reason), ("reject", "index_not_grounded"))

    def test_negative_modal_blocks_grounding_and_writes(self):
        for message, evidence in (("别选1", "选1"), ("不要选1", "选1"), ("不要1", "要1"), ("别要1", "要1")):
            with self.subTest(message=message):
                self.assertIsNone(intent_v2._cited_card_number(evidence, message))
                decision = self.select(message, 1, evidence)
                self.assertEqual(decision.category, "reject", decision)
        # Even without an index, negated writes on a ticket or off-ticket must be refused.
        for message, op, card, pending in (
            ("不要选1", bare("select_candidate"), True, True),
            ("别加入", bare("select_candidate"), True, True),
            ("别删除想按", bare("delete", word="想按", evidence={"word": "想按"}), False, False),
        ):
            with self.subTest(negated_write=message):
                decision = decide([op], message, card=card, refers_to_pending=pending)
                self.assertEqual(decision.category, "reject", decision)
        # Positive writes whose literal word itself contains a negative morpheme still pass.
        decision = decide([bare("add", word="不可思议", evidence={"word": "不可思议"})],
                          "加词 不可思议", card=False, refers_to_pending=False)
        self.assertEqual(decision.category, "write", decision)

    def test_s17_single_word_card_fills_word_before_operand_check_and_recommended_fallback(self):
        # s17: word=None, no index/code, displace replace by occupant -> fills word from card & resolves occupant code.
        card = SimpleNamespace(
            word="家人们", candidates=[("jrm", True), ("jrmv", False)],
            server_candidates=[("jrm", True), ("jrmv", False)],
            server_occupied_words={"jrm": ["将人们"]}, recommended_code="jrmv",
        )
        s17_op = bare("select_candidate", word=None, displace="replace", displaced_word="将人们",
                      evidence={"displaced_word": "将人们"})
        decision = intent_v2.decide(
            plan_of([s17_op]), ticket=card, message="加入，顶替 将人们",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual(decision.category, "write", decision)
        self.assertEqual([(op.op, op.word, op.code, op.displaced_word) for op in decision.ops],
                         [("select_candidate", "家人们", "jrm", "将人们")])

        # Bare select_candidate without index/code/displaced takes facts.recommended.
        bare_select = bare("select_candidate", word=None)
        decision = intent_v2.decide(
            plan_of([bare_select]), ticket=card, message="加入",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual(decision.category, "write", decision)
        self.assertEqual([(op.op, op.word, op.code) for op in decision.ops],
                         [("select_candidate", "家人们", "jrmv")])

        # Multi-word card still refuses select_candidate with no operands.
        multi_card = SimpleNamespace(
            function_name="keytao_batch_add_to_draft",
            args={"items": [{"word": "翔安"}, {"word": "想按"}]},
        )
        check = intent_v2.validate_against_ticket([intent_v2.PlanOp("select_candidate")], multi_card, "加入")
        self.assertEqual((check.ok, check.reason), (False, "missing_operand"))

    def test_f14_confirm_on_candidate_card_normalizes_to_recommended_select_candidate(self):
        # f14: confirm without index/code on a candidate card normalizes to select_candidate with recommended code.
        decision = decide([bare("confirm", word=None, submit_after=True)], "加入并提交")
        self.assertEqual(decision.category, "write", decision)
        self.assertEqual([(op.op, op.word, op.code, op.submit_after) for op in decision.ops],
                         [("select_candidate", "翔安", "xxxfoo", True)])

        # On a real PendingToolConfirm ticket, confirm stays confirm.
        from keytao_bot.harness.state import PendingToolConfirm
        confirm_card = PendingToolConfirm(function_name="keytao_delete_phrase", args={"word": "翔安"})
        decision = intent_v2.decide(
            plan_of([bare("confirm", word=None)]), ticket=confirm_card, message="确认",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual(decision.category, "write", decision)
        self.assertEqual([(op.op, op.word, op.code) for op in decision.ops], [("confirm", "翔安", None)])


# --- B2 batch E2: SYSTEM_PROMPT lock, compact PROMPT_ADDENDUM & schema, shadow-off byte parity ---

class PromptAndSchemaBatchE2Tests(unittest.IsolatedAsyncioTestCase):
    def test_system_prompt_sha256_and_addendum_budget(self):
        digest = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        self.assertTrue(digest.startswith("ac5c943e"), digest)
        self.assertLess(len(intent_v2.PROMPT_ADDENDUM), 1000)
        self.assertNotIn("needs_confirmation", intent_v2.PROMPT_ADDENDUM)
        self.assertIn("candidate_index=null", intent_v2.PROMPT_ADDENDUM)
        self.assertIn("Recode", intent_v2.PROMPT_ADDENDUM)

    def test_compact_schema_and_omitted_fields_parsing(self):
        schema = intent_v2.interpretation_schema(OP_ENUM, {"direct", "question", "negated", "reported", "none"})
        self.assertEqual(schema["type"], "object")
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn("needs_confirmation", schema["properties"])
        self.assertIn("speech_act", schema["required"])
        self.assertNotIn("operations", schema["required"])
        op_schema = schema["properties"]["operations"]["items"]
        self.assertEqual(op_schema["required"], ["op"])
        self.assertFalse(op_schema["additionalProperties"])
        ev_schema = op_schema["properties"]["evidence"]
        self.assertNotIn("required", ev_schema)
        self.assertFalse(ev_schema["additionalProperties"])

        # Pure chat/query/help may omit operations cleanly.
        for op_name, act in (("chat", "chat"), ("query", "chat"), ("help", "question")):
            raw = {**raw_operation(op=op_name, frame="none", refers_to_pending=False), "speech_act": act}
            v1, plan, error = intent_v2.split_v2_object(raw)
            self.assertEqual(error, "")
            self.assertEqual((plan.speech_act, plan.operations), (act, ()))
            self.assertEqual(v1, raw_operation(op=op_name, frame="none", refers_to_pending=False))

        # Write or pending-ticket ops omitting operations remain safely unparsed.
        for raw in (
            {**raw_operation(op="add", frame="direct", refers_to_pending=False), "speech_act": "direct_instruction"},
            {**raw_operation(op="select_candidate", frame="direct", refers_to_pending=True),
             "speech_act": "direct_instruction"},
        ):
            _, plan, error = intent_v2.split_v2_object(raw)
            self.assertIsNone(plan)
            self.assertEqual(error, "missing:operations")

        # Sparse operation item and sparse evidence parse cleanly and pass validation.
        sparse_raw = {
            **raw_operation(op="recode", operands=["和马"], codes=["hemsu"], frame="direct"),
            "speech_act": "direct_instruction",
            "operations": [{"op": "recode", "word": "和马", "code": "hemsu",
                            "evidence": {"word": "和马", "code": "hemsu"}}],
        }
        _, plan, error = intent_v2.split_v2_object(sparse_raw)
        self.assertEqual(error, "")
        decision = intent_v2.decide(
            plan, ticket=None, message="调频：和马 hems → hemsu",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual(decision.category, "write", decision)
        self.assertEqual([(op.op, op.word, op.code) for op in decision.ops], [("recode", "和马", "hemsu")])

        # Legacy payloads carrying needs_confirmation still strip it from v1 projection.
        legacy = {**v2_object([SELECT]), "needs_confirmation": True}
        v1, plan, error = intent_v2.split_v2_object(legacy)
        self.assertEqual(error, "")
        self.assertNotIn("needs_confirmation", v1)
        self.assertIsNotNone(plan)

    async def test_shadow_off_request_body_matches_v1_baseline_byte_for_byte(self):
        client = FakeClient(json.dumps(raw_operation()))
        await parse_operation("加词 奈飞 nhfw", "none", client=client, model="glm-test", v2=False)
        actual = client.create.await_args.kwargs
        expected = {
            "model": "glm-test",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "message: 加词 奈飞 nhfw\npending_context: none"},
            ],
            "temperature": 0,
            "max_tokens": 400,
            "response_format": {"type": "json_object"},
            "extra_body": {"thinking": {"type": "disabled"}},
        }
        self.assertEqual(
            json.dumps(actual, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            json.dumps(expected, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        )


# --- B2 batch E review round 1 fixes (4 HIGH blockers + 5 non-blocking items) ---

class ReviewRound1FixTests(unittest.TestCase):
    def select(self, message, index, evidence, *, word="翔安", card=None):
        op = bare("select_candidate", word=word, candidate_index=index,
                  evidence={"candidate_index": evidence} if evidence is not None else {})
        return intent_v2.decide(
            plan_of([op]), ticket=ticket() if card is None else card, message=message,
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )

    def test_blocker1_no_recommended_and_non_candidate_tickets_never_write_none_code(self):
        # 1) Candidate card with empty/None recommended_code must refuse bare select_candidate & confirm.
        for rec in ("", None):
            card = SimpleNamespace(
                word="翔安", candidates=[("xxxf", True), ("xxxfo", True)],
                server_candidates=[("xxxf", True), ("xxxfo", True)],
                server_occupied_words={"xxxf": ["想按"]}, recommended_code=rec,
            )
            for op_name, message in (("select_candidate", "加入"), ("confirm", "加入"), ("confirm", "确认")):
                with self.subTest(rec=rec, op=op_name, message=message):
                    decision = intent_v2.decide(
                        plan_of([bare(op_name)]), ticket=card, message=message,
                        sender_is_owner=True, reply_bound=True, ticket_released=False,
                    )
                    self.assertEqual(decision.category, "reject", decision)
            # Confirm on a candidate card without recommended_code cannot silently pick an uncited candidate.
            with self.subTest(rec=rec, op="confirm_uncited_code"):
                decision = intent_v2.decide(
                    plan_of([bare("confirm", word="翔安", code="xxxf")]), ticket=card, message="加入",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual((decision.category, decision.reason), ("reject", "code_not_grounded"))
        # 2) Non-candidate single-word tickets (PendingToolConfirm / PendingTrustedWordRecord) must refuse bare select.
        for non_cand in (
            SimpleNamespace(function_name="keytao_delete_phrase", args={"word": "翔安"}),
            SimpleNamespace(word="翔安", code="xxxf"),
        ):
            with self.subTest(non_cand=non_cand):
                decision = intent_v2.decide(
                    plan_of([bare("select_candidate")]), ticket=non_cand, message="加入",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual(decision.category, "reject", decision)

    def test_blocker2_other_user_mentions_are_never_stripped_or_grounded(self):
        for message, evidence in (
            ("@别人 1", "1"),
            ("@路人 选1", "选1"),
            ("@不 1", "1"),
            ("＠路人　１", "１"),
            ("@张三 加入1", "加入1"),
        ):
            with self.subTest(message=message):
                self.assertIsNone(intent_v2._cited_card_number(evidence, message))
                decision = self.select(message, 1, evidence)
                self.assertEqual((decision.category, decision.reason), ("reject", "index_not_grounded"))
        # Off-ticket write addressed to someone else is also rejected.
        decision = decide([bare("delete", word="想按", evidence={"word": "想按"})],
                          "@别人 删除想按", card=False, refers_to_pending=False)
        self.assertEqual(decision.category, "reject", decision)

    def test_blocker3_abort_cues_and_quoted_negations_are_refused(self):
        # 1) Bare select/confirm with abort cues.
        for message in ("取消1", "取消加入", "取消", "算了", "「别加入」", "“不要加入”", "「算了」"):
            for op_name in ("select_candidate", "confirm"):
                with self.subTest(message=message, op=op_name):
                    decision = decide([bare(op_name)], message)
                    self.assertEqual(decision.category, "reject", decision)
        # 2) Indexed selections with abort/rejection cues.
        for message, evidence in (
            ("取消选1", "选1"),
            ("算了，选1", "选1"),
            ("加入1吧，但是算了", "加入1"),
            ("选1，算了", "选1"),
            ("甭选1", "选1"),
            ("勿选1", "选1"),
            ("没选1", "选1"),
            ("未选1", "选1"),
            ("跳过第1个", "第1个"),
            ("排除第1个", "第1个"),
            ("放弃第1个", "第1个"),
        ):
            with self.subTest(message=message):
                decision = self.select(message, 1, evidence)
                self.assertEqual(decision.category, "reject", decision)
        # 3) Off-ticket aborted delete and negated delete of single-char word.
        for message, word in (("取消删除想按", "想按"), ("别删除 别", "别"), ("不加词 不", "不")):
            with self.subTest(off_ticket=message):
                op_name = "add" if "加词" in message else "delete"
                decision = decide([bare(op_name, word=word, evidence={"word": word})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual(decision.category, "reject", decision)

    def test_blocker4_displaced_word_always_needs_message_and_evidence_grounding(self):
        card = SimpleNamespace(
            word="家人们", candidates=[("jrm", True), ("jrmv", False)],
            server_candidates=[("jrm", True), ("jrmv", False)],
            server_occupied_words={"jrm": ["将人们"]}, recommended_code="jrmv",
        )
        for evidence in ({}, {"displaced_word": "将人们"}):
            with self.subTest(evidence=evidence):
                op = bare("select_candidate", word=None, displace="replace", displaced_word="将人们", evidence=evidence)
                decision = intent_v2.decide(
                    plan_of([op]), ticket=card, message="加入",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual((decision.category, decision.reason), ("reject", "word_not_grounded"))

    def test_non_blocking_read_only_omitted_operations_and_pending_query(self):
        for op_name, pending, act in (
            ("query", True, "question"),
            ("chat", True, "chat"),
            ("help", True, "question"),
            ("draft_view", False, "direct_instruction"),
            ("operation_recall", False, "direct_instruction"),
            ("clear_history", False, "direct_instruction"),
        ):
            with self.subTest(op=op_name, pending=pending):
                raw = {**raw_operation(op=op_name, frame="none", refers_to_pending=pending), "speech_act": act}
                _, plan, error = intent_v2.split_v2_object(raw)
                self.assertEqual(error, "")
                self.assertIsNotNone(plan)
                decision = intent_v2.decide(
                    plan, ticket=ticket() if pending else None, message="查一下",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual(decision.category, "answer")

    def test_non_blocking_uppercase_code_citation_and_no_superscript_folding(self):
        # Uppercase ASCII code citation in recode must pass.
        op = bare("recode", word="和马", code="hems", evidence={"word": "和马", "code": "HEMS"})
        decision = decide([op], "改 和马 HEMS", card=False, refers_to_pending=False)
        self.assertEqual(decision.category, "write", decision)
        self.assertEqual([(item.op, item.word, item.code) for item in decision.ops], [("recode", "和马", "hems")])

        # Superscripts must NOT fold into card numbers.
        card12 = SimpleNamespace(
            word="翔安",
            candidates=[(f"aa{chr(97 + i)}", False) for i in range(12)],
            server_candidates=[(f"aa{chr(97 + i)}", False) for i in range(12)],
            recommended_code="aaa",
        )
        for message, index, evidence in (("选¹", 1, "选¹"), ("选1²", 12, "选1²")):
            with self.subTest(message=message):
                decision = self.select(message, index, evidence, card=card12)
                self.assertEqual((decision.category, decision.reason), ("reject", "index_not_grounded"))

    def test_non_blocking_single_char_particle_truncation_blocked(self):
        for message, cut in (("删除酒吧", "酒"), ("删除网吧", "网"), ("删除贴吧", "贴")):
            with self.subTest(message=message, cut=cut):
                decision = decide([bare("delete", word=cut, evidence={"word": cut})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual((decision.category, decision.reason), ("reject", "word_not_maximal"))

    def test_non_blocking_protective_clauses_and_single_char_negative_words(self):
        # Single-char dictionary words 不 / 别 with explicit command verbs pass.
        for message, op_name, word in (("加词 不", "add", "不"), ("删除 别", "delete", "别")):
            with self.subTest(message=message):
                decision = decide([bare(op_name, word=word, evidence={"word": word})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual(decision.category, "write", decision)
        # Protective no-shift clause, rejected-alternative clause, and non-action praise pass when grounded.
        for message, index, evidence, code in (
            ("不用顺延，直接选1", 1, "选1", "xxxf"),
            ("选1，不要顺延其他词", 1, "选1", "xxxf"),
            ("不要1，选2", 2, "选2", "xxxfo"),
            ("别选1，选2", 2, "选2", "xxxfo"),
            ("不错，选1", 1, "选1", "xxxf"),
        ):
            with self.subTest(message=message):
                decision = self.select(message, index, evidence)
                self.assertEqual(decision.category, "write", decision)
                self.assertEqual([(item.word, item.code) for item in decision.ops], [("翔安", code)])
        # Protective no-shift clause must STILL reject if the model hallucinates displace="shift".
        bad_shift = bare("select_candidate", word="翔安", candidate_index=1, displace="shift",
                         displaced_word="想按", evidence={"candidate_index": "选1", "displaced_word": "想按"})
        self.assertEqual(decide([bad_shift], "不用顺延想按，直接选1").category, "reject")


class ReviewRound2NegationTighteningTests(unittest.TestCase):
    def select(self, message, index, evidence, card=None):
        op = bare("select_candidate", word="翔安", candidate_index=index, evidence={"candidate_index": evidence})
        return intent_v2.decide(
            plan_of([op]), ticket=ticket() if card is None else card, message=message,
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )

    def test_protective_clause_only_exempts_bounded_no_displace_clause(self):
        # Trailing negation or refusal in the same clause must stay rejected.
        for message, op_name, word in (
            ("不要顺延但别删除想按", "delete", "想按"),
            ("别顺延也不要加词想按", "add", "想按"),
        ):
            with self.subTest(message=message):
                decision = decide([bare(op_name, word=word, evidence={"word": word})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual((decision.category, decision.reason), ("reject", "negated_message"))

        for message in (
            "不用顺延但别加入，选1",
            "不用顺延也不要选1，选1",
            "直接选1，不用顺延但也别加入",
            "选1，不用顺延但不要1",
            "不用顺延跳过第1个，选1",
            "不用顺延禁止选1，选1",
        ):
            with self.subTest(message=message):
                decision = self.select(message, 1, "选1")
                self.assertEqual((decision.category, decision.reason), ("reject", "negated_message"))

        # Bounded protective clauses still pass when the write is explicitly grounded.
        for message in ("不用顺延，直接选1", "选1，不要顺延其他词", "先不用顺延了，选1"):
            with self.subTest(message=message):
                decision = self.select(message, 1, "选1")
                self.assertEqual(decision.category, "write", decision)

    def test_whitespace_and_tabs_are_not_quotes_when_masking_word_spans(self):
        # Unquoted whitespace/tab-delimited negations and aborts must never be masked out.
        for message, op_name, word in (
            ("先 别 删除", "delete", "别"),
            ("先\t别\t删除", "delete", "别"),
            ("先 不要 删除", "delete", "不要"),
            ("先 取消 加入", "add", "取消"),
            ("加词 别，先 别 加", "add", "别"),
            ("加词 别 别 加", "add", "别"),
            ("请 别 删除 别", "delete", "别"),
            ("我 不 想加 不", "add", "不"),
            ("我 取消 删除 取消", "delete", "取消"),
            ("先「别」删除", "delete", "别"),
        ):
            with self.subTest(message=message):
                decision = decide([bare(op_name, word=word, evidence={"word": word})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual((decision.category, decision.reason), ("reject", "negated_message"))

        # Explicit matched quote citation or command-verb argument still grounds literal modal words.
        for message, op_name, word, ev in (
            ("删除「别」", "delete", "别", "「别」"),
            ("把「不」删掉", "delete", "不", "「不」"),
            ("加词 不", "add", "不", "不"),
            ("删除 别", "delete", "别", "别"),
        ):
            with self.subTest(valid=message):
                decision = decide([bare(op_name, word=word, evidence={"word": ev})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual(decision.category, "write", decision)

        # Unmatched quote marks in evidence are not stripped as matched quotes.
        unmatched = decide([bare("delete", word="别", evidence={"word": "「别"})],
                           "删除「别", card=False, refers_to_pending=False)
        self.assertEqual((unmatched.category, unmatched.reason), ("reject", "word_not_grounded"))


class ReviewRound2WriteEligibilityTests(unittest.TestCase):
    def select(self, message, index, evidence, card=None):
        op = bare("select_candidate", word="翔安", candidate_index=index, evidence={"candidate_index": evidence})
        return intent_v2.decide(
            plan_of([op]), ticket=ticket() if card is None else card, message=message,
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )

    def test_bot_self_mention_requires_complete_name_and_explicit_boundary(self):
        # Other users whose handles start with a bot nickname must NOT be stripped or grounded.
        for message, evidence in (
            ("@喵喵1", "1"),
            ("@喵喵的粉丝 选1", "选1"),
            ("＠喵喵的粉丝 选1", "选1"),
            ("@喵喵喵 选1", "选1"),
            ("@键道大师 选1", "选1"),
        ):
            with self.subTest(indexed=message):
                decision = self.select(message, 1, evidence)
                self.assertEqual(decision.category, "reject", decision)

        for message in ("@喵喵的粉丝 加入", "@喵喵喵 加入", "@键道大师 加入"):
            with self.subTest(bare_select=message):
                decision = decide([bare("select_candidate")], message)
                self.assertEqual(decision.category, "reject", decision)

        off_ticket = decide([bare("delete", word="想按", evidence={"word": "想按"})],
                            "@喵喵的粉丝 删除想按", card=False, refers_to_pending=False)
        self.assertEqual((off_ticket.category, off_ticket.reason), ("reject", "other_user_mention"))

        # Complete bot names with explicit boundaries still ground card selections.
        for message, evidence in (
            ("@喵喵 1", "1"),
            ("@键道 1", "1"),
            ("＠喵喵　１", "１"),
            ("@喵喵：选1", "选1"),
            ("@喵喵，选1", "选1"),
            ("喵喵 1", "1"),
        ):
            with self.subTest(valid_self_mention=message):
                decision = self.select(message, 1, evidence)
                self.assertEqual(decision.category, "write", decision)

    def test_non_authorizing_and_snapshot_mismatched_tickets_refuse_confirmation(self):
        from keytao_bot.harness.state import (
            PendingAddWord,
            PendingAdvertisedWordSets,
            PendingToolConfirm,
            PendingTrustedWordRecord,
        )

        # 1) PendingTrustedWordRecord and PendingAdvertisedWordSets carry no write authority.
        trusted = PendingTrustedWordRecord(
            word="翔安", code="xxxf", phrase_type="Phrase", record_digest="d1",
        )
        for op, message in (
            (bare("confirm"), "确认"),
            (bare("confirm", word="翔安"), "加入"),
            (bare("select_candidate"), "加入"),
            (bare("pending_recode", word="翔安", code="xxxfo", evidence={"code": "xxxfo"}), "改 xxxfo"),
        ):
            with self.subTest(trusted_op=op["op"], message=message):
                decision = intent_v2.decide(
                    plan_of([op]), ticket=trusted, message=message,
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual(decision.category, "reject", decision)

        advertised = PendingAdvertisedWordSets(snapshots=[])
        decision = intent_v2.decide(
            plan_of([bare("confirm")]), ticket=advertised, message="确认",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual(decision.category, "reject", decision)

        # 2) Candidate card with mismatched server_candidates refuses confirm and select_candidate.
        mismatched_card = PendingAddWord(
            word="翔安",
            recommended_code="xxxfoo",
            candidates=[("xxxf", True)],
            server_candidates=[("xxxfo", True)],
        )
        for op, message in (
            (bare("confirm"), "确认"),
            (bare("confirm", word="翔安", code="xxxf"), "加入"),
            (bare("confirm", word="翔安", code="xxxf", evidence={"code": "xxxf"}), "xxxf"),
            (bare("select_candidate", word="翔安", candidate_index=1, evidence={"candidate_index": "选1"}), "选1"),
        ):
            with self.subTest(mismatched_op=op["op"], code=op["code"]):
                decision = intent_v2.decide(
                    plan_of([op]), ticket=mismatched_card, message=message,
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual((decision.category, decision.reason), ("reject", "ticket_snapshot_mismatch"))

        # 3) Candidate card with empty candidates or recommended_code outside candidates refuses bare confirm.
        for label, bad_card in (
            ("empty_candidates", PendingAddWord(word="翔安", recommended_code="xxxfoo", candidates=[], server_candidates=[])),
            ("rec_not_in_candidates", PendingAddWord(
                word="翔安", recommended_code="xxxfoo",
                candidates=[("xxxf", True)], server_candidates=[("xxxf", True)],
            )),
        ):
            with self.subTest(card=label):
                decision = intent_v2.decide(
                    plan_of([bare("confirm")]), ticket=bad_card, message="确认",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual(decision.category, "reject", decision)

        # 4) PendingToolConfirm with incomplete server_warning or tampered duplicate snapshot refuses confirm.
        incomplete_warning = PendingToolConfirm(
            function_name="keytao_submit_batch",
            args={"batch_id": "b1", "expected_content_version": 1},
            confirmation_source="server_warning",
        )
        tampered_duplicate = PendingToolConfirm(
            function_name="keytao_create_phrase",
            args={
                "word": "翔安", "code": "xxxf", "type": "Phrase",
                "_pending_submitted_confirmed": True,
                "_pending_display": {
                    "pendingItems": [{"word": "翔安", "code": "xxxf"}],
                    "duplicateArguments": {"word": "其他词", "code": "xxxf", "type": "Phrase"},
                },
            },
            confirmation_source="local_preview",
        )
        for label, bad_confirm in (("incomplete_warning", incomplete_warning), ("tampered_duplicate", tampered_duplicate)):
            with self.subTest(confirm=label):
                decision = intent_v2.decide(
                    plan_of([bare("confirm")]), ticket=bad_confirm, message="确认",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual((decision.category, decision.reason), ("reject", "ticket_snapshot_mismatch"))


class ReleaseBlockerStructuralTests(unittest.TestCase):
    def test_negation_and_abort_precede_word_masking_and_protective_clauses(self):
        # 1) Negated displacement verb must never authorize masking a trailing abort/negation token.
        for message, op_name, word in (
            ("不用顺延 取消", "delete", "取消"),
            ("不用顺延取消", "delete", "取消"),
            ("不用顺延 算了", "delete", "算了"),
            ("不要顺延 放弃", "delete", "放弃"),
            ("不用顺延 别", "delete", "别"),
            ("不要顺延 不要", "add", "不要"),
            ("删除 取消", "delete", "取消"),
        ):
            with self.subTest(single_op=message):
                decision = decide([bare(op_name, word=word, evidence={"word": word})],
                                  message, card=False, refers_to_pending=False)
                self.assertEqual((decision.category, decision.reason), ("reject", "negated_message"))

        # 2) Multi-op live card cannot mask a trailing negation inside a protective clause.
        for message, word in (
            ("不要顺延 别，选1", "别"),
            ("不用顺延 不要，选1", "不要"),
            ("不用顺延 禁止，选1", "禁止"),
            ("不用顺延「别」，选1", "别"),
        ):
            with self.subTest(multi_op=message):
                ev = f"「{word}」" if f"「{word}」" in message else word
                ops = [
                    bare("add", word=word, evidence={"word": ev}),
                    bare("select_candidate", word="翔安", candidate_index=1, evidence={"candidate_index": "选1"}),
                ]
                decision = decide(ops, message)
                self.assertEqual((decision.category, decision.reason), ("reject", "negated_message"))

        # 3) Normal unambiguous words, explicitly quoted abort/negation words, and clean protective clauses pass.
        quoted_abort = decide([bare("delete", word="取消", evidence={"word": "「取消」"})],
                              "删除「取消」", card=False, refers_to_pending=False)
        self.assertEqual(quoted_abort.category, "write", quoted_abort)
        clean_protect = decide(
            [bare("select_candidate", word="翔安", candidate_index=1, evidence={"candidate_index": "选1"})],
            "不用顺延，直接选1",
        )
        self.assertEqual(clean_protect.category, "write", clean_protect)
        # Idempotent normalization keeps spans aligned on repeated bot-address prefixes.
        self.assertEqual(
            intent_v2._normalize_message("喵喵 @喵喵 选1"),
            intent_v2._normalize_message(intent_v2._normalize_message("喵喵 @喵喵 选1")),
        )

    def test_unified_ticket_authority_and_snapshot_gate_for_all_ticket_dependent_writes(self):
        from keytao_bot.harness.state import (
            PendingAddWord,
            PendingToolConfirm,
            PendingTrustedWordRecord,
        )

        # 1) Non-TICKET_OPS writes with refers_to_pending=True cannot borrow facts from non-authorizing or bad cards.
        trusted = PendingTrustedWordRecord(word="翔安", code="xxxf", phrase_type="Phrase", record_digest="d1")
        for op in (bare("delete", word="翔安"), bare("add", word="翔安")):
            with self.subTest(trusted_non_ticket_op=op["op"]):
                decision = intent_v2.decide(
                    plan_of([op], refers_to_pending=True), ticket=trusted, message="删了",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual((decision.category, decision.reason), ("reject", "ticket_not_authorizing"))

        mismatched = PendingAddWord(
            word="翔安", recommended_code="", candidates=[("xxxf", True)], server_candidates=[("xxxfo", True)],
        )
        decision = intent_v2.decide(
            plan_of([bare("delete", word="翔安")], refers_to_pending=True), ticket=mismatched, message="删了",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual((decision.category, decision.reason), ("reject", "ticket_snapshot_mismatch"))

        incomplete_warning = PendingToolConfirm(
            function_name="keytao_submit_batch",
            args={"batch_id": "b1", "expected_content_version": 1},
            confirmation_source="server_warning",
        )
        decision = intent_v2.decide(
            plan_of([bare("draft_submit")], refers_to_pending=True), ticket=incomplete_warning, message="确认",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual((decision.category, decision.reason), ("reject", "ticket_snapshot_mismatch"))

        # 2) Empty-candidate PendingAddWord refuses even code-cited confirm.
        empty_card = PendingAddWord(word="翔安", recommended_code="", candidates=[], server_candidates=[])
        decision = intent_v2.decide(
            plan_of([bare("confirm", word="翔安", code="xxxf", evidence={"code": "xxxf"})], refers_to_pending=True),
            ticket=empty_card, message="xxxf",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual((decision.category, decision.reason), ("reject", "ticket_not_authorizing"))

        # 3) Candidate occupancy mismatch and duplicate candidate codes fail snapshot consistency.
        occ_mismatch = PendingAddWord(
            word="翔安", recommended_code="xxxf",
            candidates=[("xxxf", False)], server_candidates=[("xxxf", True)],
        )
        dup_candidates = PendingAddWord(
            word="翔安", recommended_code="xxxf",
            candidates=[("xxxf", True), ("xxxf", True)], server_candidates=[("xxxf", True), ("xxxf", True)],
        )
        for label, bad_card in (("occupancy_mismatch", occ_mismatch), ("duplicate_candidates", dup_candidates)):
            with self.subTest(card=label):
                decision = intent_v2.decide(
                    plan_of([bare("select_candidate", word="翔安", candidate_index=1, evidence={"candidate_index": "选1"})]),
                    ticket=bad_card, message="选1",
                    sender_is_owner=True, reply_bound=True, ticket_released=False,
                )
                self.assertEqual((decision.category, decision.reason), ("reject", "ticket_snapshot_mismatch"))

        # 4) Self-contained off-ticket write (refers_to_pending=False) still passes even when a non-authorizing
        #    record exists in session state.
        standalone = intent_v2.decide(
            plan_of([bare("delete", word="翔安", evidence={"word": "翔安"})], refers_to_pending=False),
            ticket=trusted, message="删除翔安",
            sender_is_owner=True, reply_bound=True, ticket_released=False,
        )
        self.assertEqual(standalone.category, "write", standalone)
        self.assertEqual([(item.op, item.word) for item in standalone.ops], [("delete", "翔安")])

    def test_masked_clause_spans_keep_raw_and_masked_aligned_for_punctuated_quoted_words(self):
        # Equal-length masking keeps offsets aligned even when a quoted word contains clause punctuation.
        raw = "删除「甲，乙」，不用顺延"
        spans = intent_v2._maskable_word_spans("甲，乙", "「甲，乙」", raw)
        masked = intent_v2._mask_grounded_spans(raw, spans)
        self.assertEqual(len(masked), len(raw))
        clause_spans = intent_v2._clause_spans(masked)
        self.assertEqual([raw[s:e] for s, e in clause_spans], ["删除「甲，乙」", "不用顺延"])
        self.assertEqual([masked[s:e] for s, e in clause_spans], ["删除「   」", "不用顺延"])

        # Legitimate punctuated quoted word followed by a bounded trailing protective clause passes.
        ok = decide(
            [bare("delete", word="甲，乙", evidence={"word": "「甲，乙」"})],
            raw, card=False, refers_to_pending=False,
        )
        self.assertEqual(ok.category, "write", ok)
        self.assertEqual([(item.op, item.word) for item in ok.ops], [("delete", "甲，乙")])

        # Punctuated quoted word followed by a trailing negation or negated protective clause still rejects.
        for bad_msg in ("删除「甲，乙」，别删除", "删除「甲，乙」，不用顺延 别"):
            with self.subTest(message=bad_msg):
                bad = decide(
                    [bare("delete", word="甲，乙", evidence={"word": "「甲，乙」"})],
                    bad_msg, card=False, refers_to_pending=False,
                )
                self.assertEqual((bad.category, bad.reason), ("reject", "negated_message"))
