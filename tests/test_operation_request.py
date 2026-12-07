"""Offline checks for closed-grammar operation projection and its shadow stage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from keytao_bot.harness import authorization_grammar as grammar
from keytao_bot.harness.operation_request import understand_message
from keytao_bot.harness.semantic_parser import _backstop_frame, has_mixed_entry_operations
from keytao_bot.harness.state import PendingAddWord
from keytao_bot.harness.tools import ToolContext, ToolExecutor
from keytao_bot.plugins.chat_routing import _pending_assent_rejection_response


class OperationRequestTests(unittest.TestCase):
    def test_numbered_same_code_replacement_projection_and_scope(self):
        first = "1. 删词“改呀”（ghys）。"
        second = "2. 加词“盖亚”（ghys）。"
        message = "@喵喵\n" + first + "\n" + second
        request = understand_message(message)
        self.assertEqual(
            (request.op, request.operands, request.codes, request.relation),
            ("compound_entry", ("改呀", "盖亚"), ("ghys",), "delete_add"),
        )
        for candidate in (message, first, second, message + "\n3. 删词“其他”。"):
            with self.subTest(candidate=candidate):
                self.assertFalse(grammar.message_authorizes_mutation(candidate))
                self.assertFalse(grammar.looks_like_mutation_grammar_gap(candidate))

    def test_ordered_delete_add_projection_and_binding(self):
        expected = grammar.CompoundEntryCommand(
            source_word="改呀", add_word="盖亚", target_code="", add_code="", delete_source=True,
        )
        for message in (
            "先删词“改呀”，然后加词“盖亚”",
            "首先删除“改呀”，再添加“盖亚”",
            "先删掉改呀，然后加词盖亚",
            "@喵喵 先删词“改呀”，然后加词“盖亚”",
            "喵喵，先删词“改呀”，然后加词“盖亚”",
            "@喵喵，先删词“改呀”，然后加词“盖亚”",
            "喵喵：先删词“改呀”，然后加词“盖亚”",
            "帮我先去掉改呀，随后添加盖亚",
            "请先移除改呀，之后加词盖亚",
            "麻烦先删除词条“改呀”，并且再帮我加词“盖亚”",
            "请删除改呀，并添加盖亚",
            "麻烦删除改呀，接着添加盖亚",
            "帮我删除改呀，顺便添加盖亚",
            "先删除改呀，然后再加词盖亚",
            "先删除改呀，然后帮我加词盖亚",
            "删词“改呀”，加词“盖亚”",
            '先删词"改呀"，然后加词"盖亚"',
        ):
            with self.subTest(message=message):
                self.assertEqual(grammar.parse_compound_entry_command(message), expected)
                request = understand_message(message, SimpleNamespace(word="盖亚"))
                self.assertEqual((request.op, request.operands, request.codes),
                                 ("compound_entry", ("改呀", "盖亚"), ()))
                self.assertFalse(request.refers_to_pending)
        message = "先删词“改呀”，然后加词“盖亚”"
        self.assertEqual(grammar._mutation_authorization_view(message),
                         "先删词“改呀”；然后加词“盖亚”")
        self.assertTrue(grammar.message_authorizes_mutation("@喵喵，" + message))
        context = ToolContext(
            current_message=message, trusted_codes_by_word={"改呀": frozenset({"ghys"}), "盖亚": frozenset({"ghys"})},
            trusted_phrase_types_by_key={("改呀", "ghys"): frozenset({"Phrase"})},
        )
        self.assertIsNone(ToolExecutor._validate_current_message_binding(
            "keytao_batch_add_to_draft",
            {"items": [
                {"action": "Delete", "word": "改呀", "code": "ghys", "type": "Phrase"},
                {"action": "Create", "word": "盖亚", "code": "ghys", "type": "Phrase"},
            ]},
            context,
        ))
        move = understand_message("先把奈飞调到 nhfw，再添加奶飞 nhf")
        self.assertEqual((move.op, move.operands, move.codes, move.relation),
                         ("compound_entry", ("奈飞", "奶飞"), ("nhfw", "nhf"), "move_add"))

    def test_ordered_delete_add_rejects_unsafe_frames(self):
        direct = "删词“改呀”，然后加词“盖亚”"
        for message in (
            *(prefix + direct for prefix in ("先不", "先不要", "先别", "不要", "别", "暂不",
                                              "先暂不", "先缓", "先暂停", "先取消", "能不能", "要不要")),
            "先" + direct + "吗", "先" + direct + "行不行",
            "他说“" + direct + "”", "有人发了“" + direct + "”",
            "“" + direct + "”", "先删词改呀，然后先暂停加词盖亚",
            "先缓，删词改呀，然后加词盖亚",
            "先暂停。删词改呀，然后加词盖亚",
            "先删词改呀吗，然后加词盖亚",
            "「把奈飞调到 nhfw，再添加奶飞 nhf」",
        ):
            with self.subTest(message=message):
                self.assertIsNone(grammar.parse_compound_entry_command(message))
                self.assertFalse(grammar.message_authorizes_mutation(message))
                self.assertFalse(grammar.looks_like_mutation_grammar_gap(message))

    def test_legacy_pending_rejection_distinguishes_quoted_operands(self):
        pending = PendingAddWord("盖亚", "ghyso", [("ghyso", False)])
        for message in ("先删词“改呀”，然后加词“盖亚”", "删词“改呀”", "加词“改呀”", "加词“盖亚”"):
            with self.subTest(message=message):
                self.assertIsNone(_pending_assent_rejection_response(pending, message))
        for message in ("他说“加入”", "有人发了“加词 盖亚”", "“加入”"):
            with self.subTest(message=message):
                self.assertIn("引用或转述", _pending_assent_rejection_response(pending, message))

    def test_negative_bare_add_cannot_authorize_partial_delete(self):
        executor = ToolExecutor(lambda _name: None, frozenset())
        arguments = {"items": [
            {"action": "Delete", "word": "改呀", "code": "ghys", "type": "Phrase"},
        ]}
        for message in (
            "先删词“改呀”，然后别加“盖亚”",
            "先删词“改呀”，先不加“盖亚”",
            "删词“改呀”，不要加“盖亚”",
            "删词“改呀”，不加盖亚",
        ):
            with self.subTest(message=message):
                context = ToolContext(
                    current_message=message,
                    trusted_codes_by_word={"改呀": frozenset({"ghys"})},
                    trusted_phrase_types_by_key={("改呀", "ghys"): frozenset({"Phrase"})},
                )
                self.assertIn("盖亚", grammar._mutation_authorization_view(message))
                self.assertTrue(has_mixed_entry_operations(message))
                self.assertEqual(_backstop_frame(message, "delete"), "negated")
                self.assertFalse(grammar.message_authorizes_mutation(message))
                self.assertTrue(executor._validate_policy("keytao_batch_add_to_draft", arguments, context)["policyBlocked"])

    def test_bare_add_exclusion_keeps_positive_add_authority(self):
        self.assertTrue(grammar.message_authorizes_mutation("把 显眼包 加入草稿，别加 绝绝子"))
        self.assertFalse(grammar.message_authorizes_mutation("别加“盖亚”"))
        self.assertEqual(_backstop_frame("别加“盖亚”", "add"), "negated")
        move = "先把改呀调到 ghysv，然后别加“盖亚”"
        self.assertTrue(has_mixed_entry_operations(move))
        self.assertFalse(grammar.message_authorizes_mutation(move))
        self.assertEqual(_backstop_frame(move, "move"), "negated")

    def test_delayed_question_and_quoted_compound_cannot_authorize_or_bridge(self):
        for message in (
            "先删词“改呀”，然后暂停一下加词“盖亚”",
            "先删词“改呀”，然后先暂停一下加“盖亚”",
            "先删词“改呀”，然后缓一缓再加“盖亚”",
            "先删词“改呀”，然后等一下再加“盖亚”",
            "先删词“改呀”，然后稍后再加“盖亚”",
            *(f"先删词“改呀”，{delay}再加词“盖亚”" for delay in ("等会", "等会儿", "待会", "待会儿")),
            "能不能帮我先删词“改呀”，然后加“盖亚”？",
            "“先把“奈飞”调到 nhfw，再添加“奶飞” nhf”",
            "“先删词“改呀”，然后加词“盖亚”” 哈哈",
            "小王说“先删词“改呀”，然后加词“盖亚””",
            '"先删词"改呀"，然后加词"盖亚""',
        ):
            with self.subTest(message=message):
                self.assertIsNone(grammar.parse_compound_entry_command(message))
                self.assertEqual(
                    (grammar.message_authorizes_mutation(message), grammar.looks_like_mutation_grammar_gap(message)),
                    (False, False),
                )
                self.assertIn(_backstop_frame(message, "delete"), {"negated", "question", "reported"})

    def test_supported_operation_mappings(self):
        cases = (
            ("调换 午时 和 务实", "swap", ("午时", "务实"), ()),
            ("删词 五百万 wbw", "delete", ("五百万",), ("wbw",)),
            ("删除 这厮 fesk；添加 这厮 fesko", "recode", ("这厮",), ("fesk", "fesko")),
            ("把 嘢 排到 咽 前面", "reorder", ("嘢", "咽"), ()),
            ("把 奈飞 调到 nhfw", "move", ("奈飞",), ("nhfw",)),
            ("添加 加亮 jslxa", "add", ("加亮",), ("jslxa",)),
            ("添加 加亮 JSLXA", "add", ("加亮",), ("jslxa",)),
            ("查看草稿", "draft_view", (), ()),
            ("提交草稿", "draft_submit", (), ()),
            ("撤回上次提交", "draft_recall", (), ()),
            ("清空草稿", "draft_clear", (), ()),
        )
        for message, op, operands, codes in cases:
            with self.subTest(message=message):
                request = understand_message(message)
                self.assertEqual(request.op, op)
                self.assertEqual(request.operands, operands)
                self.assertEqual(request.codes, codes)
                self.assertEqual(request.frame, "direct")
                self.assertTrue(request.source.startswith("fast_path:"))

    def test_incident_swap_and_non_direct_frames(self):
        request = understand_message("调整调换 午时 和 务实 词条")
        self.assertEqual((request.op, request.operands), ("swap", ("午时", "务实")))
        for message in (
            "午时和务实能调换吗？",
            "不要调换午时和务实",
            "他说调换午时和务实",
        ):
            with self.subTest(message=message):
                request = understand_message(message)
                self.assertEqual((request.op, request.frame, request.source),
                                 ("none", "unknown", "none"))

    def test_complete_write_wins_over_pending_selection(self):
        pending = SimpleNamespace(word="加亮")
        request = understand_message("加亮 jslxa，加入草稿并提交。", pending)
        self.assertEqual((request.op, request.operands, request.codes),
                         ("add", ("加亮",), ("jslxa",)))
        self.assertTrue(request.submit_after)
        self.assertIsNot(request.refers_to_pending, True)
        for message, op in (
            ("调整调换 午时 和 务实 词条", "swap"),
            ("删词 五百万 wbw", "delete"),
            ("删除 这厮 fesk；添加 这厮 fesko", "recode"),
            ("把 奈飞 调到 nhfw", "move"),
        ):
            with self.subTest(message=message):
                request = understand_message(message, pending)
                self.assertEqual(request.op, op)
                self.assertFalse(request.refers_to_pending)

    def test_pending_controls_require_pending_state(self):
        pending = SimpleNamespace(word="奈飞")
        for message, op, submit_after in (
            ("3", "select_candidate", False),
            ("加入并提交", "confirm", True),
            ("取消", "cancel", False),
        ):
            with self.subTest(message=message):
                self.assertEqual(understand_message(message).op, "none")
                request = understand_message(message, pending)
                self.assertEqual(request.op, op)
                self.assertTrue(request.refers_to_pending)
                self.assertEqual(request.submit_after, submit_after)
        for message, codes in (
            ("奈飞 1", ()),
            ("奈飞 nhfw", ("nhfw",)),
        ):
            with self.subTest(message=message):
                request = understand_message(message, pending)
                self.assertEqual(request.op, "select_candidate")
                self.assertEqual(request.operands, ("奈飞",))
                self.assertEqual(request.codes, codes)
                self.assertTrue(request.refers_to_pending)

    def test_single_word_tool_ticket_supplies_omitted_operand(self):
        from keytao_bot.harness.state import PendingToolConfirm

        pending = PendingToolConfirm(
            "keytao_create_phrase", {"word": "奈飞", "code": "nhfw"},
        )
        for message, op in (("3", "select_candidate"), ("加入", "confirm"), ("取消", "cancel")):
            with self.subTest(message=message):
                request = understand_message(message, pending)
                self.assertEqual((request.op, request.operands), (op, ("奈飞",)))
                self.assertTrue(request.refers_to_pending)

    def test_missing_operand_parsers_remain_unmapped(self):
        for message in (
            "把这些编码里的粘替换成黏：nm abcd",
            "草稿只保留大盘鸡，其他删除",
        ):
            with self.subTest(message=message):
                self.assertEqual(understand_message(message).op, "none")


class OperationRequestShadowStageTests(unittest.IsolatedAsyncioTestCase):
    async def test_stage_is_non_terminal_and_survives_parser_failure(self):
        # Import after unittest discovery: this harness replaces runtime modules.
        from tests import test_state_machine as harness

        chat = harness.openai_chat_module
        ctx = chat.TurnContext(
            bot=None,
            event=None,
            platform="qq",
            user_id="operation-request-owner",
            normalized_message_text="调整调换 午时 和 务实 词条",
            response="existing response",
        )
        with patch.object(chat.logger, "info") as info:
            self.assertFalse(await chat._stage_understand_operation(ctx))
        self.assertEqual(ctx.operation_request.op, "swap")
        self.assertEqual(ctx.response, "existing response")
        info.assert_called_once()
        self.assertIn("[operation_request]", info.call_args.args[0])

        with (
            patch("keytao_bot.harness.operation_request.understand_message",
                  side_effect=RuntimeError("parser failure")),
            patch.object(chat.logger, "warning") as warning,
        ):
            self.assertFalse(await chat._stage_understand_operation(ctx))
        self.assertIsNone(ctx.operation_request)
        self.assertEqual(ctx.response, "existing response")
        warning.assert_called_once()

        pending = SimpleNamespace(word="奈飞")
        ctx.current_pending_record = SimpleNamespace(state=pending)
        with (
            patch("keytao_bot.harness.operation_request.understand_message",
                  return_value=understand_message("3", pending)) as understand,
            patch.object(chat.logger, "info"),
        ):
            self.assertFalse(await chat._stage_understand_operation(ctx))
        understand.assert_called_once_with(ctx.normalized_message_text, pending)
        stage_index = chat.STAGES.index(chat._stage_resolve_current_pending_scope)
        self.assertIs(chat.STAGES[stage_index + 1], chat._stage_understand_operation)


if __name__ == "__main__":
    unittest.main()
