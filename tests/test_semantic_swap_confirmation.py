"""Offline model-swap checks through the real planner and confirmation store."""

import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_state_machine as harness
from tests.test_semantic_parser import FakeClient, raw_operation
from keytao_bot.harness.conversation import ConversationAddress
from keytao_bot.harness.state import MemoryConversationStateStore, PendingToolConfirm


class SemanticSwapConfirmationTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_swap_only_previews_and_seals_an_author_owned_plan(self):
        chat = harness.openai_chat_module
        commands = harness.chat_commands_module
        tools = harness._draft_tools
        author = ConversationAddress.group("qq", "semantic-swap-group", "swap-author")
        other = ConversationAddress.group("qq", "semantic-swap-group", "other-user")

        code_exchange = "帮我把午时跟务实的码对调"
        possessive_code_exchange = "把午时的编码和务实的编码互换"
        quoted_code_exchange = "互换 “党风廉政建设” 和 “淡了” 的编码"
        same_code_order_exchange = "调换「午时」和「务实」的顺序"
        annotated_same_code_exchange = "调换「午时 wj」和「务实 wj」的顺序"
        order_exchange = "喵喵 调换 “党风廉政建设” 和 “淡了” 的顺序"
        plain_order_exchange = "调换 党风廉政建设 和 淡了"
        annotated_order_exchange = "调换「党风廉政建设 dfle」和「淡了 dflea」的顺序"
        order_pair = ("党风廉政建设", "淡了")
        order_codes = ("dfle", "dflea")
        cases = (
            (code_exchange, "swap", ("午时", "务实"), ("wj", "wj")),
            (code_exchange, "swap", ("午时", "务实"), ("wj", "wja")),
            (possessive_code_exchange, "swap", ("午时", "务实"), ("wj", "wja")),
            (same_code_order_exchange, "swap", ("午时", "务实"), ("wj", "wj")),
            (annotated_same_code_exchange, "reorder", ("午时", "务实"), ("wj", "wj")),
            (quoted_code_exchange, "swap", order_pair, order_codes),
            (order_exchange, "swap", order_pair, order_codes),
            (order_exchange, "reorder", order_pair, order_codes),
            (plain_order_exchange, "reorder", order_pair, order_codes),
            (annotated_order_exchange, "reorder", order_pair, order_codes),
        )
        for message, model_op, pair, current_codes in cases:
            with self.subTest(message=message, model_op=model_op, current_codes=current_codes):
                store = MemoryConversationStateStore()
                weights = (100, 100) if message == same_code_order_exchange else (100, 101)
                rows = [
                    {"word": word, "code": code, "type": "Phrase", "weight": weight}
                    for word, code, weight in zip(pair, current_codes, weights)
                ]
                if current_codes == ("wj", "wj"):
                    rows.append({"word": "我家", "code": "wj", "type": "Phrase", "weight": 102})
                candidate_chains = {
                    "午时": ["wj", "wja"], "务实": ["wj", "wja"],
                    "党风廉政建设": ["dfle", "dflei", "dfleiu"],
                    "淡了": ["dfle", "dflea", "dfleaa"],
                }
                snapshot = {"success": True, "batchId": "", "contentVersion": 0, "items": []}
                write = AsyncMock(side_effect=AssertionError("swap wrote before author confirmation"))
                preview = AsyncMock(return_value={
                    "success": False, "requiresConfirmation": True,
                    "warningDigest": "d" * 64, "warnings": [],
                })
                shift_calls = []

                async def words(requested):
                    return {"success": True, "results": [
                        {"word": word, "phrases": [row for row in rows if row["word"] == word]}
                        for word in requested
                    ]}

                async def codes(requested):
                    return {"success": True, "results": [
                        {"code": code, "phrases": [row for row in rows if row["code"] == code]}
                        for code in requested
                    ]}

                async def strict(*args, **kwargs):
                    if kwargs.get("confirmed"):
                        return await write(*args, **kwargs)
                    return await preview(*args, **kwargs)

                async def call(name, args, platform, user_id, **kwargs):
                    self.assertEqual((platform, user_id), ("qq", author.actor_id))
                    if name == "keytao_lookup_by_words_batch":
                        result = await words(args["words"])
                    elif name == "keytao_lookup_by_code":
                        result = {"success": True, "phrases": [
                            row for row in rows if row["code"] == args["code"]
                        ]}
                    elif name == "keytao_list_draft_items":
                        result = snapshot
                    elif name == "keytao_shift_phrase_code":
                        shift_calls.append(dict(args))
                        result = await tools.keytao_shift_phrase_code(platform, user_id, **args)
                    else:
                        raise AssertionError(f"unexpected tool: {name}")
                    return json.dumps(result, ensure_ascii=False)

                ctx = chat.TurnContext(
                    bot=None, event=None, platform="qq", user_id=author.actor_id,
                    normalized_message_text=message,
                    conv_key=author, space_key=author.space_key, owner_label="Author",
                )
                client = FakeClient(json.dumps(raw_operation(
                    op=model_op, operands=list(pair), codes=[],
                )))
                with (
                    patch.dict(os.environ, {
                        "KEYTAO_SEMANTIC_ROUTE_OPS": "swap,reorder,direct_exec",
                        "KEYTAO_SEMANTIC_SHADOW": "0",
                    }),
                    patch.object(chat, "AsyncOpenAI", return_value=client),
                    patch.object(chat, "conversation_state_store", store),
                    patch.object(chat, "remember_conversation"),
                    patch.object(chat, "_finish_ai_chat_response", new_callable=AsyncMock),
                    patch.object(commands, "call_tool_function", side_effect=call) as dispatch,
                    patch.object(tools, "_lookup_words_raw", side_effect=words),
                    patch.object(tools, "_lookup_codes_raw", side_effect=codes),
                    patch.object(tools, "keytao_list_draft_items", AsyncMock(return_value=snapshot)),
                    patch.object(tools, "_fetch_encode_candidates", AsyncMock(
                        side_effect=lambda word, *_: {"success": True, "candidateCodes": candidate_chains[word]},
                    )),
                    patch.object(tools, "_validate_ranked_explicit_destination", AsyncMock(return_value={
                        "success": True, "pinyin": "dang feng lian zheng jian she", "manualReason": "形码 a 未能核验",
                    })) as explicit_destination,
                    patch.object(tools, "_keytao_strict_batch_add_to_draft", side_effect=strict),
                ):
                    self.assertTrue(await chat._stage_understand_operation(ctx))
                    client.create.assert_awaited_once()
                    self.assertEqual(len(shift_calls), 1)
                    self.assertNotIn("confirmed_plan_digest", shift_calls[0])
                    self.assertNotIn("confirmed", shift_calls[0])
                    preview.assert_awaited_once()
                    write.assert_not_awaited()

                    record = store.get_record(author)
                    self.assertIsNotNone(record, ctx.response)
                    self.assertEqual(record.owner_key, author)
                    self.assertEqual(record.owner_label, "Author")
                    self.assertIsInstance(record.state, PendingToolConfirm)
                    self.assertEqual(record.state.function_name, "keytao_shift_phrase_code")
                    self.assertEqual(record.state.confirmation_source, "server_warning")
                    self.assertTrue(commands.server_warning_ticket_is_complete(record.state))
                    self.assertEqual(len(record.state.args["confirmed_plan_digest"]), 64)
                    self.assertIn("确认", ctx.response)
                    for word in pair:
                        self.assertIn(word, ctx.response)
                    rewrites_codes = message in {order_exchange, plain_order_exchange, annotated_order_exchange}
                    if rewrites_codes:
                        plan = record.state.args["_pending_display"]["shiftPlan"]
                        self.assertEqual(
                            [(entry["word"], entry["code"], entry["weight"]) for entry in plan["proposedState"]],
                            [("淡了", "dfle", 101), ("党风廉政建设", "dflei", 100)],
                        )
                        self.assertIn("淡了 > 党风廉政建设", ctx.response)
                        explicit_destination.assert_not_awaited()
                    elif message == quoted_code_exchange:
                        self.assertEqual(shift_calls[0]["expected_codes"], ["dflea", "dfle"])
                        explicit_destination.assert_awaited_once_with("党风廉政建设", "Phrase", "dflea")
                    elif message == possessive_code_exchange:
                        self.assertEqual(shift_calls[0]["expected_codes"], ["wja", "wj"])
                    elif message == same_code_order_exchange:
                        plan = record.state.args["_pending_display"]["shiftPlan"]
                        self.assertEqual(
                            [(entry["word"], entry["code"], entry["weight"]) for entry in plan["proposedState"]],
                            [("午时", "wj", 100), ("务实", "wj", 101), ("我家", "wj", 102)],
                        )
                    elif current_codes == ("wj", "wj"):
                        plan = record.state.args["_pending_display"]["shiftPlan"]
                        self.assertEqual(
                            [(entry["word"], entry["code"], entry["weight"]) for entry in plan["proposedState"]],
                            [("务实", "wj", 100), ("午时", "wj", 101), ("我家", "wj", 102)],
                        )

                    dispatch_count = dispatch.await_count
                    self.assertIsNone(store.get_record(other))
                    self.assertIsNone(await commands.handle_pending_message_core(
                        "确认", "qq", other.actor_id, other,
                        space_key=other.space_key, allow_intent_model=False,
                    ))
                    self.assertIsNone(await commands.handle_pending_message_core(
                        "今天天气不错", "qq", author.actor_id, author,
                        space_key=author.space_key, allow_intent_model=False,
                    ))
                    self.assertEqual(dispatch.await_count, dispatch_count)
                    self.assertIs(store.get_record(author), record)
                    write.assert_not_awaited()

                    confirmed, response = await commands._resolve_pending_ticket_control(
                        record, "确认", commands.MessageCommandIntent(), "qq", author.actor_id,
                    )
                    self.assertEqual(confirmed.intent, "pending_confirm")
                    self.assertIsNone(response)
                    unrelated, _ = await commands._resolve_pending_ticket_control(
                        record, "今天天气不错",
                        commands.MessageCommandIntent(intent="pending_confirm", confidence=1.0),
                        "qq", author.actor_id,
                    )
                    self.assertNotEqual(unrelated.intent, "pending_confirm")
                    write.assert_not_awaited()
                    if rewrites_codes:
                        candidate_chains["党风廉政建设"] = ["dfle", "dfleiu"]
                        stale = await commands.handle_pending_message_core(
                            "确认", "qq", author.actor_id, author,
                            history=[{"role": "assistant", "content": ctx.response}],
                            space_key=author.space_key, allow_intent_model=False,
                        )
                        self.assertIn("旧确认已失效", stale)
                        write.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
