"""Offline model-first query, conversation and pending-ticket isolation checks."""

import asyncio
import copy
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from tests import test_state_machine as harness
from tests.test_semantic_parser import FakeClient, raw_operation

from keytao_bot.harness.conversation import ConversationAddress
from keytao_bot.harness.state import (
    DraftOperationCoordinator,
    MemoryConversationStateStore,
    PendingAddWord,
    PendingToolConfirm,
)
from keytao_bot.harness.semantic_parser import SemanticParse


class SemanticQueryRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.chat = harness.openai_chat_module
        self.commands = harness.chat_commands_module
        self.store = MemoryConversationStateStore()
        self.memory = harness.ChatMemoryContext(
            platform="qq", user_id="semantic-query-owner", space_type="group",
            space_id="semantic-query-group", speaker_name="Offline owner",
        )
        self.author = self.memory.conversation_address
        self.other = ConversationAddress.group("qq", "semantic-query-group", "other-user")
        self.client = FakeClient()
        self.finish = AsyncMock()
        self.real_finish = self.chat._finish_ai_chat_response
        self.real_main = self.chat.get_ai_response_core
        self.main = AsyncMock(return_value="这是离线解释。")
        self.remember = MagicMock()
        self.tool = AsyncMock(side_effect=self.lookup)
        self.entries = {"济济": "jjes", "积极": "jjuu", "午时": "wj"}
        self.pending_items = []
        self.candidate_codes = {"云翻": "yjfj", "发薪": "fsxb", "发薪日": "fxr", "济济": "jjes"}
        self.history = []
        self.patches = (
            patch.dict(os.environ, {
                "KEYTAO_SEMANTIC_ROUTE_OPS": "query,chat,help",
                "KEYTAO_SEMANTIC_SHADOW": "0",
                "KEYTAO_AI_PRIMARY_ROUTING": "0",
            }),
            patch.object(self.chat, "AsyncOpenAI", return_value=self.client),
            patch.object(self.chat, "WORD_QUERY_INTENT_MODEL", "offline-model"),
            patch.object(self.chat, "conversation_state_store", self.store),
            patch.object(self.chat, "draft_operation_coordinator", DraftOperationCoordinator()),
            patch.object(self.chat, "call_tool_function", self.tool),
            patch.object(self.chat, "get_ai_response_core", self.main),
            patch.object(self.chat, "build_reply_context", AsyncMock(return_value="Offline quote context")),
            patch.object(self.chat, "get_history", side_effect=lambda *args: self.history),
            patch.object(self.chat, "remember_conversation", self.remember),
            patch.object(self.chat, "schedule_memory_compaction"),
            patch.object(self.chat, "_finish_ai_chat_response", self.finish),
            patch.object(self.chat.logger, "info"),
            patch.object(self.chat.logger, "warning"),
            patch.object(self.commands.user_resolver, "resolve_actor_binding", AsyncMock(return_value=True)),
        )
        for context in self.patches:
            context.start()
            self.addCleanup(context.stop)
        self.turn_token = self.chat._current_conversational_turn.set(None)
        self.addCleanup(self.chat._current_conversational_turn.reset, self.turn_token)

    async def asyncTearDown(self):
        tasks = tuple(self.chat._semantic_shadow_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.chat._semantic_shadow_tasks.clear()

    async def lookup(self, name, args, platform, user_id, **kwargs):
        self.assertEqual((platform, user_id), ("qq", self.author.actor_id))
        if name == "keytao_encode":
            return json.dumps({"success": False, "word": args["word"]})
        if name == "keytao_lookup_by_words_batch":
            return json.dumps({"success": True, "results": [
                {"success": True, "word": word, "phrases": [
                    {"word": word, "code": self.entries[word], "type": "Phrase"},
                ] if word in self.entries else []}
                for word in args["words"]
            ]}, ensure_ascii=False)
        if name == "keytao_pending_items_by_words":
            self.assertEqual(set(args), {"words"})
            return json.dumps({
                "success": True, "complete": True,
                "items": [row for row in self.pending_items if row["word"] in args["words"]],
            }, ensure_ascii=False)
        if name == "keytao_prepare_reviewed_add":
            self.assertEqual(set(args), {"word"})
            word = args["word"]
            code = self.candidate_codes[word]
            return json.dumps({
                "success": True, "word": word, "type": "Phrase",
                "recommendedCode": code, "needsManualReview": False,
                "preSubmitAudit": {
                    "success": True, "verdict": "pass", "autoApprove": True,
                    "summary": "Offline reviewed fixture", "issues": [],
                },
                "pronunciations": [{
                    "pinyin": "offline reading", "recommendedCode": code,
                    "sources": [{"source": "offline"}],
                    "candidateStatuses": [
                        {"code": value, "occupied": False, "label": "空位", "words": []}
                        for value in (code, code + "a")
                    ],
                }],
            }, ensure_ascii=False)
        self.assertEqual(name, "keytao_lookup_by_word", "Unexpected offline tool")
        self.assertEqual(set(args), {"word"})
        word = args["word"]
        code = self.entries.get(word)
        return json.dumps({
            "success": True,
            "phrases": [{"word": word, "code": code, "type": "Phrase"}] if code else [],
        }, ensure_ascii=False)

    def context(self, message):
        return self.chat.TurnContext(
            bot=None, event=None, platform="qq", user_id=self.author.actor_id,
            message_text=message, normalized_message_text=message,
            conv_key=self.author, space_key=self.author.space_key,
            memory_context=self.memory, owner_label="Offline owner",
            command_intent_for=AsyncMock(return_value=self.chat.MessageCommandIntent()),
        )

    def set_model(self, op="query", operands=("济济",), **changes):
        self.client.create.side_effect = None
        raw = raw_operation(op=op, operands=list(operands), codes=[], frame="none", **changes)
        self.client.create.return_value.choices[0].message.content = json.dumps(raw, ensure_ascii=False)
        return raw

    def ticket(self, owner, word="午时", code="wj"):
        pending = PendingAddWord(
            word, code, [(code, False), (code + "a", False)],
            server_candidates=[(code, False), (code + "a", False)],
        )
        self.assertTrue(self.store.set(owner, pending, space_key=owner.space_key, owner_label="Offline owner"))
        record = self.store.get_record(owner)
        prompt = self.chat._render_live_single_candidate_record(record)
        self.assertTrue(self.store.bind_origin_prompt_digest(owner, self.chat._prompt_capability_digest(prompt)))
        self.history = [{"role": "assistant", "content": prompt}]
        return record, copy.deepcopy(record), prompt

    def assert_preserved(self, owner, record, original):
        self.assertIs(self.store.get_record(owner), record)
        self.assertEqual(record, original)

    def assert_main(self, message, *lookup_fragments):
        self.main.assert_awaited_once()
        call = self.main.await_args
        self.assertEqual(call.args[0], message)
        context = call.args[4] if len(call.args) > 4 else call.kwargs["reply_context"]
        for fragment in lookup_fragments:
            self.assertIn(fragment, context)
        self.assertTrue(call.kwargs["released_pending_turn"])
        self.assertTrue(call.kwargs["preserve_pending"])
        self.assertTrue(call.kwargs["conversation_only"])

    async def assert_finished(self, ctx):
        self.assertTrue(await self.chat._stage_understand_operation_early(ctx))
        self.finish.assert_awaited_once()
        self.assertEqual(self.finish.await_args.args[4], ctx.response)
        self.remember.assert_called_once_with(self.author, self.memory, ctx.normalized_message_text, ctx.response)

    async def test_quoted_other_owner_meaning_query_looks_up_only_operand_and_calls_main(self):
        record, original, prompt = self.ticket(self.other)
        ctx = self.context("济济啥意思")
        ctx.reply_reference = harness.ReplyReferenceInfo(
            is_reply=True, is_to_bot=True, mentioned_user_ids=(self.other.actor_id,), text=prompt,
        )
        self.set_model()
        await self.assert_finished(ctx)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "济济"}, "qq", self.author.actor_id)
        self.assert_main("济济啥意思", "济济", "jjes")
        self.assertIsNone(self.store.get_record(self.author))
        self.assert_preserved(self.other, record, original)

    async def test_code_question_uses_operand_lookup_and_passes_codes_to_main(self):
        ctx = self.context("积极怎么打")
        self.main.return_value = "积极的编码是 jjuu。"
        self.set_model(operands=("积极",))
        await self.assert_finished(ctx)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "积极"}, "qq", self.author.actor_id)
        self.assert_main("积极怎么打", "积极", "jjuu")
        self.assertIn("jjuu", ctx.response)
        self.assertIsNone(self.store.get_record(self.author))

    async def test_explicit_and_semantic_character_lookup_return_verified_code(self):
        record, original, _prompt = self.ticket(self.author)
        self.tool.side_effect = [
            json.dumps({
                "success": True, "phrases": [{"word": "辫", "code": "bbau", "type": "Single"}],
            }),
            json.dumps({"success": False}),
        ] * 3
        for message, model_calls in (("查字  辫", 0), ("辫字怎么打", 1), ("能把辫的编码发我吗？", 1)):
            with self.subTest(message=message):
                for mock in (self.client.create, self.tool, self.finish, self.remember, self.main):
                    mock.reset_mock()
                self.set_model(operands=("辫",), query_mode="lookup")
                ctx = self.context(message)
                await self.assert_finished(ctx)
                self.assertEqual(ctx.response, "「辫」已在词库（bbau）。")
                self.assertEqual(
                    [(call.args[0], call.args[1]) for call in self.tool.await_args_list],
                    [("keytao_lookup_by_word", {"word": "辫"}), ("keytao_encode", {"word": "辫"})],
                )
                self.assertEqual(self.client.create.await_count, model_calls)
                self.main.assert_not_awaited()
                self.assert_preserved(self.author, record, original)

    async def test_semantic_lookup_miss_returns_reference_code_without_add_review(self):
        record, original, _prompt = self.ticket(self.author)
        self.candidate_codes["辫"] = "bbau"

        async def lookup_with_encode(name, *args, **kwargs):
            if name == "keytao_encode":
                return json.dumps({"success": True, "candidateCodes": ["bbau"]})
            return await self.lookup(name, *args, **kwargs)

        self.tool.side_effect = lookup_with_encode
        self.set_model(operands=("辫",), query_mode="lookup")
        ctx = self.context("辫字怎么打")
        await self.assert_finished(ctx)
        self.assertIn("「辫」未在词库中找到", ctx.response)
        self.assertIn("bbau", ctx.response)
        self.assertEqual(
            [call.args[0] for call in self.tool.await_args_list],
            ["keytao_lookup_by_word", "keytao_encode"],
        )
        self.main.assert_not_awaited()
        self.assert_preserved(self.author, record, original)

    async def test_filtered_explanation_preserves_verified_lookup(self):
        self.main.return_value = "后续处理未能生成安全回复；本次未执行新的写入。"
        for message, query_mode in (
            ("积极的编码是什么，为什么这么打？", "explain"),
            ("积极怎么打", ""),
        ):
            with self.subTest(query_mode=query_mode):
                for mock in (self.tool, self.finish, self.remember, self.main):
                    mock.reset_mock()
                self.set_model(operands=("积极",), query_mode=query_mode)
                ctx = self.context(message)
                await self.assert_finished(ctx)
                self.assert_main(message, "积极", "jjuu")
                self.assertEqual(ctx.response, "「积极」已在词库（jjuu）。")
                self.assertIsNone(self.store.get_record(self.author))

    async def test_natural_frequency_comparison_reads_local_evidence_before_model(self):
        from keytao_bot.utils.commonness_query import parse_commonness_query

        message = "枉顾 罔顾，哪个用得更多"
        words = ("枉顾", "罔顾")
        counts = {"枉顾": 100, "罔顾": 400}
        self.entries.update({"枉顾": "wpgj", "罔顾": "wpgji"})
        self.set_model(operands=words)
        self.main.return_value = "罔顾比枉顾更常用。"

        def reference(word):
            return {"available": True, "attested": True, "corpusFrequency": counts[word],
                    "dictionaryPresenceCount": 3}

        ctx = self.context(message)
        token = self.chat._current_turn_message.set(message)
        try:
            with patch.object(self.chat.keytao_review, "_query_commonness_reference", side_effect=reference):
                stages = self.chat.STAGES
                start = stages.index(self.chat._stage_handle_discovery_reply) + 1
                for stage in stages[start:]:
                    if await stage(ctx):
                        break
                delivered = self.chat._prepare_user_facing_reply(self.finish.await_args.args[4], self.memory)
                self.assertIn("常用度排序（本地语料与词典）", delivered)
                self.assertIn("1 | 罔顾 | jieba 参考 400", delivered)
                self.assertIn("2 | 枉顾 | jieba 参考 100", delivered)
                self.tool.assert_awaited_once_with("keytao_lookup_by_words_batch", {"words": list(words)},
                                                   "qq", self.author.actor_id)
                self.tool.side_effect = None
                self.tool.return_value = '{"success": false}'
                web_memory = harness.ChatMemoryContext(platform="web-anon", user_id="offline-web")
                web_reply = await self.chat.handle_web_chat_turn(message, web_memory, history=[])
                self.assertEqual(self.chat._prepare_user_facing_reply(web_reply, web_memory), delivered)
        finally:
            self.chat._current_turn_message.reset(token)
        self.main.assert_not_awaited()
        self.client.create.assert_not_awaited()
        self.assertEqual(parse_commonness_query("枉顾和罔顾，哪一个用得多？"), words)
        self.assertIsNone(parse_commonness_query("不要比较枉顾 罔顾，哪个用得更多"))
        self.assertIsNone(parse_commonness_query("枉顾 罔顾 罔然，哪个用得更多"))

    async def test_fully_filtered_frequency_reply_still_delivers_qq_text(self):
        ctx = self.context("枉顾和罔顾的实际用法")
        ctx.response = "罔顾比枉顾更常用。"
        send = AsyncMock(return_value={"message_id": 12345})
        ctx.bot = type("Bot", (), {"send": send})()
        ctx.event = SimpleNamespace(message_id=12344)
        ctx.QQMessageSegment = SimpleNamespace(reply=lambda _: "[reply]", at=lambda _: "[at]")
        self.finish.side_effect = self.real_finish
        self.assertFalse(await self.chat._stage_reject_empty_response(ctx))
        self.assertFalse(await self.chat._stage_enforce_advertised_reply_contract(ctx))
        self.assertTrue(await self.chat._stage_finish_platform_response(ctx))
        self.assertEqual(send.await_args.kwargs["message"],
                         "[reply][at] 这次缺少可核验的词频依据，暂时无法比较。")

    async def test_exact_word_returns_existing_code_without_main_or_ticket(self):
        ctx = self.context("积极")
        self.set_model(operands=("积极",))
        await self.assert_finished(ctx)
        self.assertIn("积极", ctx.response)
        self.assertIn("jjuu", ctx.response)
        self.main.assert_not_awaited()
        self.tool.assert_awaited_once()
        self.assertIsNone(self.store.get_record(self.author))

    async def test_mixed_script_query_returns_an_exact_dictionary_entry(self):
        word = "T恤"
        self.tool.side_effect = None
        for rows, expected in (
            ([{"word": word, "code": "txlv", "type": "English"}], "「T恤」已在词库（txlv）。"),
            ([], "「T恤」未在词库中找到。"),
        ):
            with self.subTest(rows=rows):
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.tool.return_value = json.dumps({"success": True, "phrases": rows})
                ctx = self.context(word)
                self.set_model(operands=(word,))
                await self.assert_finished(ctx)
                self.tool.assert_awaited_once_with(
                    "keytao_lookup_by_word", {"word": word}, "qq", self.author.actor_id,
                )
                self.assertEqual(ctx.response, expected)
        self.main.assert_not_awaited()
        self.assertIsNone(self.store.get_record(self.author))

    async def test_mixed_script_query_keeps_dictionary_facts_with_an_existing_ticket(self):
        record, original, _prompt = self.ticket(self.author)
        self.entries["T恤"] = "txlv"
        ctx = self.context("T恤 云翻")
        self.set_model(operands=("T恤", "云翻"))
        await self.assert_finished(ctx)
        self.assertIn("「T恤」已在词库（txlv）。", ctx.response)
        self.assertIn("云翻", ctx.response)
        self.assert_preserved(self.author, record, original)

    async def test_bare_code_query_returns_exact_code_occupants(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True, "phrases": [
                {"word": "实", "code": "eoo", "type": "CSSSingle", "weight": 10},
                {"word": "事情", "code": "eoo", "type": "CSS", "weight": 100},
            ],
        })
        ctx = self.context("键道 eoo")
        ctx.normalized_message_text = self.chat._strip_command_message_prefixes(ctx.message_text)
        self.set_model(operands=("eoo",))
        await self.assert_finished(ctx)
        self.tool.assert_awaited_once_with("keytao_lookup_by_code", {"code": "eoo"}, "qq", self.author.actor_id)
        self.assertEqual(ctx.response, "编码 eoo 的词条有 实、事情。")
        self.main.assert_not_awaited()
        self.assertIsNone(self.store.get_record(self.author))

    async def test_query_without_eligible_operands_reaches_conversation_fallback(self):
        message = "repository"
        ctx = self.context(message)
        self.set_model(operands=(message,))
        await self.assert_finished(ctx)
        self.tool.assert_not_awaited()
        self.assert_main(message)
        self.assertEqual(ctx.response, "这是离线解释。")

    async def test_single_character_lookup_renders_all_codes_without_main(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True, "word": "浙", "phrases": [
                {"word": "浙", "code": code, "type": "Single"}
                for code in ("fea", "qea", "feaiuu", "fea")
            ],
        }, ensure_ascii=False)
        for message, to_me in (("喵喵 查词 浙", False), ("浙", True)):
            with self.subTest(message=message, to_me=to_me):
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.main.reset_mock()
                self.set_model(operands=("浙",))
                ctx = self.context(message)
                ctx.event = MagicMock(to_me=to_me)
                await self.assert_finished(ctx)
                self.assertEqual(ctx.response, "「浙」已在词库（fea、qea、feaiuu）。")
                self.assertEqual([call.args for call in self.tool.await_args_list], [
                    ("keytao_lookup_by_word", {"word": "浙"}, "qq", self.author.actor_id),
                    ("keytao_encode", {"word": "浙"}, "qq", self.author.actor_id),
                ])
                self.main.assert_not_awaited()
                self.assertIsNone(self.store.get_record(self.author))

    async def test_single_character_query_includes_rule_split_once_and_skips_other_queries(self):
        self.entries.update({"淅": "xkavu", "浙": "fea"})
        self.candidate_codes["淅"] = "xkavu"
        split = {"char": "淅", "pinyin": "xi", "phoneticCode": "xk",
                 "c1": "氵", "c2": "析", "shapeCode": "avuu"}
        encoding = {"success": True, "chars": [split]}

        async def fake_tool(name, args, platform, user_id, **kwargs):
            if name == "keytao_encode":
                if isinstance(encoding, Exception):
                    raise encoding
                payload = copy.deepcopy(encoding)
                for item in payload.get("chars") or []:
                    item["char"] = args["word"]
                return json.dumps(payload, ensure_ascii=False)
            payload = json.loads(await self.lookup(name, args, platform, user_id, **kwargs))
            for row in payload.get("results", [payload]):
                for phrase in row.get("phrases", []):
                    if len(phrase["word"]) == 1:
                        phrase["type"] = "Single"
            if name == "keytao_lookup_by_word" and args["word"] == "淅" and payload["phrases"]:
                payload["phrases"].append({"word": "淅", "code": "xkavuu", "type": "Single"})
            if name == "keytao_prepare_reviewed_add" and len(args["word"]) == 1:
                payload["type"] = "Single"
            return json.dumps(payload, ensure_ascii=False)

        self.tool.side_effect = fake_tool
        for message, word, to_me in (("喵喵查词淅", "淅", False), ("喵喵 查词 浙", "浙", False),
                                     ("@喵喵 淅", "淅", True)):
            with self.subTest(message=message):
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.set_model(operands=(word,))
                ctx = self.context(message)
                ctx.event = MagicMock(to_me=to_me)
                await self.assert_finished(ctx)
                self.assertIn(f"拆分：{word}（xi）　音码 xk　字根 氵｜析　形码 avuu", ctx.response)
                self.assertEqual(ctx.response.count("拆分："), 1)
                self.assertNotIn("• ", ctx.response)
                self.assertEqual([call.args[0] for call in self.tool.await_args_list],
                                 ["keytao_lookup_by_word", "keytao_encode"])
                self.main.assert_not_awaited()

        self.entries.pop("淅")
        self.finish.reset_mock()
        self.remember.reset_mock()
        self.set_model(operands=("淅",))
        ctx = self.context("淅")
        await self.assert_finished(ctx)
        self.assertEqual(ctx.response.count("拆分：淅（xi）　音码 xk　字根 氵｜析　形码 avuu"), 1)
        for preserve_pending in (False, True):
            with self.subTest(candidate_card=True, preserve_pending=preserve_pending):
                self.tool.reset_mock()
                response = await self.commands._prepare_multi_word_query(
                    ("淅",), "qq", self.author.actor_id, self.author, self.author.space_key,
                    "Offline owner", preserve_pending=preserve_pending,
                )
                self.assertIn("xkavu", response)
                self.assertEqual(response.count("拆分：淅（xi）　音码 xk　字根 氵｜析　形码 avuu"), 1)
                self.assertEqual(sum(call.args[0] == "keytao_encode" for call in self.tool.await_args_list), 1)
                self.assertEqual(await self.commands._append_single_char_query_split(
                    response, "淅", "qq", self.author.actor_id,
                ), response)

        self.entries["淅"] = "xkavu"
        for encoding in ({"success": False, "message": "Offline encoder error"},
                         {"success": True},
                         {"success": True, "chars": []},
                         {"success": True, "chars": [{"char": "淅", "pinyin": "xi", "phoneticCode": "xk"}]},
                         RuntimeError("Offline encoder failure")):
            with self.subTest(encoding=encoding):
                response = await self.commands._try_handle_simple_single_word_query(
                    "淅", "qq", self.author.actor_id, query_only=True,
                )
                self.assertEqual(response, "「淅」已在词库（xkavu、xkavuu）。")

        encoding = {"success": True, "chars": [{**split, "pinyin": "xing"}, {**split, "pinyin": "hang"}]}
        response = await self.commands._append_single_char_query_split("Offline lookup", "行", "qq", self.author.actor_id)
        self.assertEqual(response.count("拆分：行（"), 2)

        encoding = {"success": True, "chars": [split]}
        for operands in (("积极",), ("淅", "浙"), ("淅", "云翻"), ("积极", "淅")):
            with self.subTest(operands=operands):
                if operands == ("积极", "淅"):
                    self.entries.pop("淅")
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.set_model(operands=operands)
                ctx = self.context(" ".join(operands))
                await self.assert_finished(ctx)
                self.assertNotIn("拆分：", ctx.response)
                self.assertFalse(any(call.args[0] == "keytao_encode" for call in self.tool.await_args_list))

    async def test_missing_word_reuses_normal_single_word_candidates_and_ticket(self):
        ctx = self.context("云翻")
        self.set_model(operands=("云翻",))
        await self.assert_finished(ctx)
        self.assertIn("云翻", ctx.response)
        self.assertIn("1. yjfj", ctx.response)
        record = self.store.get_record(self.author)
        self.assertIsInstance(record.state, PendingAddWord)
        self.assertEqual(record.state.word, "云翻")
        self.assertEqual(record.owner_key, self.author)
        self.assertTrue(self.chat._advertised_reply_matches_live_record(ctx.response, record))
        self.assertEqual(self.prepared_words(), ["云翻"])
        self.main.assert_not_awaited()
        self.client.create.assert_awaited_once()

    async def test_missing_meaning_keeps_explanation_when_main_echoes_candidates(self):
        self.entries.pop("济济")
        ctx = self.context("济济什么意思")
        self.set_model()
        self.main.return_value = (
            "济济指众多人才聚集。\n「济济」候选编码：\n"
            "1. jjes — 空位（推荐）\n2. jjesa — 空位"
        )
        await self.assert_finished(ctx)
        self.assertIn("济济指众多人才聚集。", ctx.response)
        self.assertEqual(ctx.response.count("1. jjes"), 1)
        self.assertEqual(self.prepared_words(), ["济济"])
        self.assertTrue(self.chat._advertised_reply_matches_live_record(ctx.response, self.store.get_record(self.author)))

    async def test_multiple_missing_meaning_operands_keep_explanation_in_normal_batch_reply(self):
        ctx = self.context("发薪 发薪日什么意思")
        self.set_model(operands=("发薪", "发薪日"))
        await self.assert_finished(ctx)
        self.assertIn("这是离线解释。", ctx.response)
        self.assertEqual(self.prepared_words(), ["发薪", "发薪日"])
        self.assertIsInstance(self.store.get(self.author), PendingToolConfirm)
        self.assertTrue(self.chat._advertised_reply_matches_live_record(ctx.response, self.store.get_record(self.author)))
        self.assert_main(ctx.normalized_message_text, "发薪", "发薪日", "未在词库")

    async def test_present_code_survives_alongside_multiple_missing_candidates(self):
        ctx = self.context("积极 发薪 发薪日")
        self.set_model(operands=("积极", "发薪", "发薪日"))
        await self.assert_finished(ctx)
        self.assertIn("jjuu", ctx.response)
        self.assertEqual(self.prepared_words(), ["发薪", "发薪日"])
        self.assertTrue(self.chat._advertised_reply_matches_live_record(ctx.response, self.store.get_record(self.author)))
        self.main.assert_not_awaited()

    def prepared_words(self):
        return [call.args[1]["word"] for call in self.tool.await_args_list
                if call.args[0] == "keytao_prepare_reviewed_add"]

    async def test_a4_mixed_code_query_reviews_only_han_without_empty_explanation(self):
        self.candidate_codes["大绿"] = "dsllv"
        for existing in (True, False):
            with self.subTest(existing=existing):
                self.store.delete(self.author)
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.main.reset_mock()
                self.main.return_value = "候选编码：dsllva，词库查询完成。"
                if existing:
                    self.entries["大绿"] = "dsllv"
                else:
                    self.entries.pop("大绿", None)
                self.set_model(operands=("ds", "大绿"))
                ctx = self.context("ds大绿")
                await self.assert_finished(ctx)
                self.assertEqual(self.prepared_words(), [] if existing else ["大绿"])
                self.assertIn("大绿", ctx.response)
                self.assertIn("dsllv", ctx.response)
                self.assertNotIn("这条回复没有留下", ctx.response)
                self.assertNotIn("读音服务", ctx.response)
                self.assertNotIn("「ds」", ctx.response)
                self.assertTrue(all(
                    "ds" not in (call.args[1].get("words") or [call.args[1].get("word")])
                    for call in self.tool.await_args_list
                ))

    async def test_b2_bare_lexical_list_precedes_semantic_after_write(self):
        self.candidate_codes.update({"气笑了": "qxl", "看笑了": "kxl"})
        for recent_write in (False, True):
            with self.subTest(recent_write=recent_write):
                self.store.delete(self.author)
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.main.reset_mock()
                self.client.create.reset_mock()
                if recent_write:
                    self.store.set(self.author, PendingToolConfirm(
                        "keytao_submit_batch", {"_recent_own_write": True},
                    ), space_key=self.author.space_key)
                self.set_model("chat", ())
                ctx = self.context("气笑了 看笑了")
                await self.assert_finished(ctx)
                self.client.create.assert_awaited_once()
                self.assertEqual(self.prepared_words(), [])
                if not recent_write:
                    self.assertIsNone(self.store.get_record(self.author))
        self.store.delete(self.author)
        self.tool.reset_mock()
        self.finish.reset_mock()
        self.remember.reset_mock()
        self.client.create.reset_mock()
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}):
            ctx = self.context("气笑了 看笑了")
            await self.assert_finished(ctx)
        self.client.create.assert_not_awaited()
        self.assertEqual(self.prepared_words(), ["气笑了", "看笑了"])
        fallback = self.chat.AgentOrchestrator._finalize_reply(
            "气笑了 看笑了", "请原样重新发送这条指令。", {},
        )
        self.assertIn("还没有确定词条和编码", fallback)
        self.assertNotIn("已绑定写操作", fallback)

    async def test_b3_coordinated_query_preserves_live_ticket_and_looks_up_all_words(self):
        self.candidate_codes.update({"禁塑": "jbsi", "禁塑令": "jsl", "加班": "jsbj", "休息": "xqxy",
                                     "加速度": "jsd", "加速器": "jsq"})
        for message, op, operands, expected_words, live_ticket in (
            ("加禁塑还是禁塑令呢", "chat", (), ("禁塑", "禁塑令"), True),
            ("禁塑和禁塑令", "chat", (), ("禁塑", "禁塑令"), True),
            ("禁塑或禁塑令", "query", ("禁塑", "禁塑令"), ("禁塑", "禁塑令"), True),
            ("比较一下禁塑、禁塑令", "query", ("禁塑", "禁塑令"), ("禁塑", "禁塑令"), True),
            ("加班还是休息", "chat", (), ("加班", "休息"), False),
            ("加速度和加速器", "chat", (), ("加速度", "加速器"), False),
            ("加速度或加速器", "query", ("加速度", "加速器"), ("加速度", "加速器"), False),
        ):
            with self.subTest(message=message, op=op):
                self.store.delete(self.author)
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.main.reset_mock()
                if live_ticket:
                    record, original, _prompt = self.ticket(self.author, "禁塑", "jbsi")
                else:
                    self.history.clear()
                self.set_model(op, operands)
                ctx = self.context(message)
                await self.assert_finished(ctx)
                if op == "chat":
                    self.assertEqual(self.prepared_words(), [])
                    if live_ticket:
                        self.assert_preserved(self.author, record, original)
                    else:
                        self.assertIsNone(self.store.get_record(self.author))
                else:
                    self.assertEqual(self.prepared_words(), list(expected_words))
                    for word in expected_words:
                        self.assertIn(word, ctx.response)
                    self.assertFalse(str(ctx.response).startswith("- "))
                    if live_ticket:
                        self.assert_preserved(self.author, record, original)
                    else:
                        created = self.store.get_record(self.author)
                        self.assertIsNotNone(created)
                        self.assertEqual(created.state.args["_query_words"], list(expected_words))
                    if live_ticket:
                        self.main.assert_not_awaited()
        self.store.delete(self.author)
        self.tool.reset_mock()
        self.finish.reset_mock()
        self.remember.reset_mock()
        record, original, _prompt = self.ticket(self.author, "禁塑", "jbsi")
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": ""}):
            ctx = self.context("加班还是休息")
            await self.assert_finished(ctx)
        self.assertEqual(self.prepared_words(), ["加班", "休息"])
        self.assert_preserved(self.author, record, original)
        self.assertEqual(
            self.chat._chat_routing._coordinated_word_query_words("把禁塑和禁塑令删除"), (),
        )
        self.assertEqual(
            self.chat._chat_routing._coordinated_word_query_words("午时和务实就按这个组合吧"), (),
        )

    async def test_c5_bare_single_word_overrides_chat_text(self):
        self.assertFalse(self.chat._chat_routing._is_chat_word_query_target("不行"))
        self.entries["看不懂"] = "kbdi"
        for reply in (
            "之后想再加词，直接发「加词 + 词语」就行。",
            "暂时没有更多信息。",
        ):
            with self.subTest(op="chat", reply=reply):
                self.store.delete(self.author)
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.main.reset_mock()
                self.main.return_value = reply
                self.set_model("chat", ())
                ctx = self.context("看不懂")
                await self.assert_finished(ctx)
                self.assertEqual(ctx.response, reply)
                self.assertNotIn("kbdi", str(ctx.response))
                self.main.assert_awaited_once()
                self.assertIsNone(self.store.get_record(self.author))
        self.store.delete(self.author)
        self.tool.reset_mock()
        self.finish.reset_mock()
        self.remember.reset_mock()
        self.main.reset_mock()
        self.set_model("other", ())
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": "chat"}):
            ctx = self.context("看不懂")
            stages = self.chat.STAGES
            start = stages.index(self.chat._stage_understand_operation_early)
            for stage in stages[start:]:
                if await stage(ctx):
                    break
        self.assertIn("看不懂", str(ctx.response))
        self.assertIn("kbdi", str(ctx.response))

    async def test_c5_chat_sentence_is_not_recovered_as_a_whole_word_lookup(self):
        # Prod 2026-11-20: 键道根本就不需要那么多的候选 was reviewed as one new word.
        reported_block = "我这个卡住的就是你提交的那个删除"
        self.candidate_codes[reported_block] = "wzgk"
        for message in (
            "根本就不需要那么多的候选", "用小词库还好", "输入法是不是被下架了", "我是不想折腾了", reported_block,
        ):
            with self.subTest(message=message):
                self.finish.reset_mock()
                self.main.reset_mock()
                self.remember.reset_mock()
                self.set_model("chat", ())
                ctx = self.context(message)
                await self.assert_finished(ctx)
                self.assert_main(message)
                self.tool.assert_not_awaited()
        for word in ("绷不住", "懂个锤子", "不好笑", "东一榔头西一棒子", "一不做二不休", "不好意思", "我就是我"):
            with self.subTest(word=word):
                self.assertTrue(self.chat._chat_routing._is_chat_word_query_target(word))

    async def test_c6_explicit_single_and_reading_lookup_resist_semantic_chat(self):
        self.entries["查报"] = "wsbz"
        for message in ("查词 查报", "查询：查报"):
            with self.subTest(message=message):
                self.store.delete(self.author)
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.main.reset_mock()
                record, original, prompt = self.ticket(self.author)
                self.store.bind_origin_prompt_digest(self.author, self.chat._prompt_capability_digest(prompt))
                original = copy.deepcopy(self.store.get_record(self.author))
                self.set_model("chat", ())
                ctx = self.context(message)
                await self.assert_finished(ctx)
                self.assertIn("查报", str(ctx.response))
                self.assertIn("wsbz", str(ctx.response))
                self.assert_preserved(self.author, record, original)
                self.main.assert_not_awaited()

    async def test_c6_explicit_query_list_drops_leading_verb(self):
        self.entries.update({"查报": "wsbz", "茶包": "wsbz"})
        for message in ("查词 查报 茶包", "查询：查报、茶包", "查:查报，茶包"):
            with self.subTest(message=message):
                self.tool.reset_mock()
                self.finish.reset_mock()
                self.remember.reset_mock()
                self.set_model(operands=("查词", "查报", "茶包"))
                ctx = self.context(message)
                await self.assert_finished(ctx)
                self.assertIn("查报 wsbz", ctx.response)
                self.assertIn("茶包 wsbz", ctx.response)
                self.assertEqual(
                    await self.chat._get_simple_word_query_words(message), ("查报", "茶包"),
                )
                self.assertEqual(
                    self.tool.await_args_list[0].args[1], {"words": ["查报", "茶包"]},
                )
                self.assertNotIn("「查词」", ctx.response)

    async def test_repeated_missing_operand_creates_one_single_word_ticket(self):
        ctx = self.context("发薪 发薪")
        self.set_model(operands=("发薪", "发薪"))
        await self.assert_finished(ctx)
        self.assertEqual(self.prepared_words(), ["发薪"])
        self.assertIsInstance(self.store.get(self.author), PendingAddWord)
        self.assertEqual(self.store.get(self.author).word, "发薪")
        self.assertEqual(ctx.response.count("「发薪」未收录："), 1)
        self.assertIn("1. fsxb", ctx.response)
        self.main.assert_not_awaited()

    async def test_two_missing_operands_share_one_normal_batch_ticket(self):
        other_record, original, _prompt = self.ticket(self.other)
        ctx = self.context("发薪 发薪日")
        self.set_model(operands=("发薪", "发薪日"))
        with patch.object(self.store, "set", wraps=self.store.set) as persist:
            await self.assert_finished(ctx)
        self.assertEqual(persist.call_count, 1)
        record = self.store.get_record(self.author)
        self.assertIsInstance(record.state, PendingToolConfirm)
        self.assertEqual(record.state.function_name, "keytao_batch_add_to_draft")
        self.assertEqual(record.owner_key, self.author)
        self.assertEqual(record.state.args["_query_words"], ["发薪", "发薪日"])
        self.assertEqual([scope["word"] for scope in record.state.args["_candidate_scopes"]], ["发薪", "发薪日"])
        self.assertEqual(self.prepared_words(), ["发薪", "发薪日"])
        self.assertEqual(ctx.response.count("1. fsxb"), 1)
        self.assertEqual(ctx.response.count("1. fxr"), 1)
        self.assertNotIn("「发薪 发薪日」", ctx.response)
        self.assertTrue(self.chat._advertised_reply_matches_live_record(ctx.response, record))
        self.assert_preserved(self.other, other_record, original)
        self.main.assert_not_awaited()
        self.client.create.assert_awaited_once()
        execute = AsyncMock(return_value="Offline batch saved")
        stranger = ConversationAddress.group("qq", self.author.space_id, "stranger")
        with patch.object(self.commands, "_execute_confirmed_tool", execute):
            self.assertIsNone(await self.chat.handle_pending_message_core(
                "加入", "qq", stranger.actor_id, stranger,
                history=[], space_key=stranger.space_key, allow_intent_model=False,
            ))
            execute.assert_not_awaited()
            result = await self.chat.handle_pending_message_core(
                "加入", "qq", self.author.actor_id, self.author,
                history=[], space_key=self.author.space_key, allow_intent_model=False,
            )
        self.assertIn("Offline batch saved", result)
        execute.assert_awaited_once()
        self.assertEqual([row["word"] for row in execute.await_args.args[0].args["items"]], ["发薪", "发薪日"])
        self.assertIsNone(self.store.get_record(self.author))

    async def test_qq_batch_card_with_rewritten_reminder_binds_the_sent_message(self):
        self.pending_items = [{
            "source": "others_submitted", "batchId": "offline-other-batch", "batchStatus": "Submitted",
            "batchUrl": "https://keytao.vercel.app/batch/offline-other-batch", "itemStatus": "Pending",
            "word": "发薪", "code": "fsxb", "type": "Phrase", "action": "Create",
        }]
        self.set_model(operands=("发薪", "发薪日"))
        ctx = self.context("发薪 发薪日")
        send = AsyncMock(return_value={"message_id": 12345})
        ctx.bot = SimpleNamespace(send=send)
        self.finish.side_effect = self.real_finish
        with patch.object(self.chat._chat_render, "public_base_for_platform", return_value="https://qq.invalid"):
            await self.assert_finished(ctx)

            delivered = send.await_args.kwargs["message"]
            self.assertIn("https://qq.invalid/batch/offline-other-batch", delivered)
            record = self.store.get_record(self.author)
            self.assertEqual(record.origin_message_ids, ("12345",))
            reply = self.context("加入并提交")
            reply.reply_reference = harness.ReplyReferenceInfo(
                is_reply=True, is_to_bot=True, message_id="12345", text=delivered,
            )
            self.finish.side_effect = None
            pending = AsyncMock(return_value="Offline batch submitted")
            with patch.object(self.chat, "handle_pending_message_core", pending):
                self.assertTrue(await self.chat._try_bound_pending_reply(reply))
            self.assertEqual(pending.await_args.args[:4], ("加入并提交", "qq", self.author.actor_id, self.author))

    async def test_fresh_bare_multi_word_query_replaces_old_preview(self):
        self.candidate_codes.update({"指节": "fkjd", "狼王": "lpwp", "电箱": "dmxx", "荷马": "hems", "茶包": "iabb"})
        self.set_model(operands=("指节", "狼王", "电箱"))
        initial = self.context("指节 狼王 电箱")
        await self.assert_finished(initial)
        self.store.bind_origin_prompt_digest(self.author, self.chat._prompt_capability_digest(initial.response))
        old_record = self.store.get_record(self.author)
        self.history.append({"role": "assistant", "content": initial.response})
        self.finish.reset_mock()
        self.remember.reset_mock()
        self.tool.reset_mock()
        self.client.create.reset_mock()

        fresh = self.context("荷马 茶包")
        self.set_model(operands=("荷马", "茶包"))
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": "query,chat,pending_release,pending_answer"}):
            stages = self.chat.STAGES
            start = stages.index(self.chat._stage_understand_operation_early)
            for stage in stages[start:]:
                if await stage(fresh):
                    break
        response = fresh.response or fresh.scoped_pending_response or ""
        self.assertNotIn("狼王", response)
        self.assertEqual(self.prepared_words(), ["荷马", "茶包"])
        record = self.store.get_record(self.author)
        self.assertIs(record, old_record)
        self.assertEqual(record.state.args["_query_words"], ["指节", "狼王", "电箱"])
        self.client.create.assert_awaited_once()

    async def test_ambiguous_draft_cancel_asks_for_the_operation_before_tools(self):
        ctx = self.context("撤销草稿")
        raw = raw_operation(op="draft_clear", operands=[], codes=[])
        classify = AsyncMock(return_value=SemanticParse.from_raw(raw))
        clear = AsyncMock(return_value=self.chat.DraftActionResult("当前草稿已经是空的。"))
        with (
            patch.dict(os.environ, {"KEYTAO_SEMANTIC_ROUTE_OPS": "draft_clear,draft_recall,direct_exec"}),
            patch("keytao_bot.harness.semantic_parser.parse_operation", classify),
            patch.object(self.commands, "_perform_clear_current_draft", clear),
        ):
            await self.assert_finished(ctx)
        self.assertIn("「撤回提交」", ctx.response)
        self.assertIn("「清空草稿」", ctx.response)
        clear.assert_not_awaited()
        classify.assert_not_awaited()
        self.tool.assert_not_awaited()
        self.assertEqual(self.chat._prepare_user_facing_reply(ctx.response, self.memory), ctx.response)
        self.assertEqual(await self.real_main("撤销草稿", "web-anon", "offline-owner"), ctx.response)
        self.assertIsNone(self.chat._ambiguous_draft_cancel_reply("撤销草稿 https://keytao.vercel.app/batch/offline-batch"))

    async def test_mixed_present_and_missing_operands_keep_code_and_normal_selection(self):
        ctx = self.context("积极 发薪")
        self.set_model(operands=("积极", "发薪"))
        await self.assert_finished(ctx)
        self.assertIn("jjuu", ctx.response)
        self.assertIn("1. fsxb", ctx.response)
        self.assertEqual(self.prepared_words(), ["发薪"])
        record = self.store.get_record(self.author)
        self.assertIsInstance(record.state, PendingToolConfirm)
        self.assertEqual(record.state.args["_query_words"], ["发薪"])
        execute = AsyncMock(return_value="Offline addition")
        with patch.object(self.commands, "_execute_confirmed_tool", execute):
            result = await self.chat.handle_pending_message_core(
                "发薪 添加2", "qq", self.author.actor_id, self.author,
                history=[], space_key=self.author.space_key, allow_intent_model=False,
            )
        self.assertIn("Offline addition", result)
        execute.assert_awaited_once()
        self.assertEqual(execute.await_args.args[0].args["items"][0]["code"], "fsxba")
        self.assertIsNone(self.store.get_record(self.author))
        self.main.assert_not_awaited()

    async def test_missing_meaning_operand_keeps_explanation_and_only_operand_candidates(self):
        self.entries.pop("济济")
        ctx = self.context("济济啥意思")
        self.set_model()
        await self.assert_finished(ctx)
        self.assert_main("济济啥意思", "济济", "未在词库")
        self.assertNotIn("候选编码", self.main.await_args.args[4])
        self.assertIn("这是离线解释。", ctx.response)
        self.assertIn("1. jjes", ctx.response)
        self.assertNotIn("「济济啥意思」", ctx.response)
        self.assertEqual(self.prepared_words(), ["济济"])
        self.assertEqual(self.store.get(self.author).word, "济济")
        self.assertTrue(self.chat._advertised_reply_matches_live_record(ctx.response, self.store.get_record(self.author)))
        self.client.create.assert_awaited_once()

    async def test_missing_operands_keep_existing_draft_reminder(self):
        self.pending_items = [{
            "source": "draft", "word": "发薪日", "code": "fxr", "action": "Create",
            "batchId": "offline-draft", "batchStatus": "Draft",
            "batchUrl": "https://offline.invalid/batch/offline-draft",
        }]
        ctx = self.context("发薪 发薪日")
        self.set_model(operands=("发薪", "发薪日"))
        await self.assert_finished(ctx)
        self.assertIn("当前草稿", ctx.response)
        self.assertIn("发薪日", ctx.response)
        self.assertEqual(self.prepared_words(), ["发薪"])
        self.assertEqual([row["word"] for row in self.store.get(self.author).args["items"]], ["发薪"])

    async def test_single_missing_operand_already_in_draft_creates_no_ticket(self):
        self.pending_items = [{
            "source": "draft", "word": "发薪日", "code": "fxr", "action": "Create",
            "batchId": "offline-draft", "batchStatus": "Draft",
            "batchUrl": "https://offline.invalid/batch/offline-draft",
        }]
        ctx = self.context("发薪日")
        self.set_model(operands=("发薪日",))
        await self.assert_finished(ctx)
        self.assertIn("当前草稿", ctx.response)
        self.assertEqual(self.prepared_words(), [])
        self.assertIsNone(self.store.get_record(self.author))

    async def test_multiword_query_uses_only_each_literal_operand_and_preserves_ticket(self):
        record, original, _prompt = self.ticket(self.author)
        ctx = self.context("济济 积极")
        self.set_model(operands=("济济", "积极"))
        await self.assert_finished(ctx)
        self.assertEqual([call.args[1] for call in self.tool.await_args_list], [{"word": "济济"}, {"word": "积极"}])
        self.assertIn("jjes", ctx.response)
        self.assertIn("jjuu", ctx.response)
        self.main.assert_not_awaited()
        self.assert_preserved(self.author, record, original)

    async def test_chat_with_own_live_ticket_and_release_enabled_calls_only_main(self):
        os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = "chat,pending_release"
        record, original, _prompt = self.ticket(self.author)
        ctx = self.context("哈哈好的")
        self.set_model("chat", ())
        await self.assert_finished(ctx)
        self.assert_main("哈哈好的")
        self.tool.assert_not_awaited()
        self.assert_preserved(self.author, record, original)

    async def test_unresolved_mixed_operations_preserve_pending_without_agent(self):
        os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = "add,delete,chat,pending_release"
        record, original, _prompt = self.ticket(self.author)
        self.set_model("other", ())
        ctx = self.context("删词“改呀”，然后加词“盖亚”，再删除另一个词")
        await self.assert_finished(ctx)
        self.assertIn("包含多个操作，尚未取得完整计划", ctx.response)
        self.main.assert_not_awaited()
        self.tool.assert_not_awaited()
        self.assert_preserved(self.author, record, original)

    async def test_mixed_operation_help_reaches_main_with_live_ticket(self):
        os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = "help,pending_release,pending_answer"
        record, original, _prompt = self.ticket(self.author)
        for message in (
            "删词和加词有什么区别",
            "解释一下删词和加词的区别",
            "删词 和 加词 有什么区别？",
            "把旧词删掉再把新词加入草稿是什么意思？",
        ):
            with self.subTest(message=message):
                self.main.reset_mock()
                self.set_model("help", (), refers_to_pending=False)
                ctx = self.context(message)
                self.assertTrue(await self.chat._stage_understand_operation(ctx))
                self.main.assert_awaited_once()
                self.assertIn("这是离线解释", ctx.response)
                self.assert_preserved(self.author, record, original)

    async def test_mixed_operation_words_can_select_live_candidate(self):
        os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = "pending_release,pending_answer"
        self.ticket(self.author)
        for message in ("改成 wja 加入吧", "改到 wja 加入吧"):
            with self.subTest(message=message):
                self.client.create.return_value.choices[0].message.content = json.dumps(raw_operation(
                    op="select_candidate", operands=["午时"], codes=["wja"],
                    frame="direct", refers_to_pending=True,
                ))
                ctx = self.context(message)
                with patch.object(self.chat, "handle_pending_message_core", AsyncMock(return_value="已加入草稿")) as pending:
                    self.assertTrue(await self.chat._stage_understand_operation(ctx))
                pending.assert_awaited_once()
                self.assertEqual(pending.await_args.args[:4], ("wja", "qq", self.author.actor_id, self.author))
                self.main.assert_not_awaited()

    async def test_spelling_question_reaches_main_with_search_and_preserves_ticket(self):
        record, original, _prompt = self.ticket(self.author)
        ctx = self.context("喵喵 出来 说说 砂糖橘 和 四会市沙糖桔协会 中的  沙糖桔 那个是正字？")
        self.set_model("chat", ())
        await self.assert_finished(ctx)
        self.client.create.assert_not_awaited()
        self.main.assert_awaited_once()
        self.assertFalse(self.main.await_args.kwargs.get("conversation_only"))
        self.assertTrue(self.main.await_args.kwargs["preserve_pending"])
        self.tool.assert_not_awaited()
        self.assert_preserved(self.author, record, original)

    async def test_help_quoting_other_ticket_reaches_main_without_claiming_it(self):
        record, original, prompt = self.ticket(self.other)
        ctx = self.context("应该怎么问你")
        ctx.reply_reference = harness.ReplyReferenceInfo(
            is_reply=True, is_to_bot=True, mentioned_user_ids=(self.other.actor_id,), text=prompt,
        )
        self.set_model("help", ())
        await self.assert_finished(ctx)
        self.assert_main("应该怎么问你")
        self.tool.assert_not_awaited()
        self.assertIsNone(self.store.get_record(self.author))
        self.assert_preserved(self.other, record, original)

    async def test_real_main_core_disables_tools_and_structural_fallback_in_isolated_state(self):
        record, original, _prompt = self.ticket(self.author)
        ctx = self.context("清空草稿")
        self.set_model("help", ())
        seen = []
        forbidden = AsyncMock(side_effect=AssertionError("A semantic conversation must never execute tools"))
        self.tool.side_effect = forbidden.side_effect

        async def isolated_main(orchestrator, *, message, context, **kwargs):
            seen.append(context)
            self.assertEqual(message, "清空草稿")
            self.assertTrue(context.conversation_only)
            self.assertFalse(context.mutations_allowed)
            self.assertIsNot(orchestrator._state_store, self.store)
            self.assertIsNone(orchestrator._state_store.get_record(self.author))
            sandbox = PendingAddWord("云帆", "yjfj", [("yjfj", False)])
            self.assertTrue(orchestrator._state_store.set(self.author, sandbox))
            orchestrator._state_store.delete(self.author)
            self.assert_preserved(self.author, record, original)
            self.assertEqual(self.chat._structural_draft_management_intent(message).intent, "draft_clear")
            self.assertIsNone(await orchestrator._deterministic_fallback_handler(message, context))
            return "请发送完整的词条请求。"

        with (
            patch.object(self.chat, "get_ai_response_core", self.real_main),
            patch.object(self.chat, "OPENAI_API_KEY", "offline-key"),
            patch.object(self.chat.AgentOrchestrator, "run", isolated_main),
            patch.object(self.chat, "handle_pending_message_core", forbidden),
            patch.object(self.chat, "_try_handle_draft_management_command", forbidden),
            patch.object(self.chat, "_try_handle_encoding_rule_question", forbidden),
            patch.object(self.chat.tool_executor, "call", forbidden),
            patch.object(self.chat.tool_executor, "_invoke_effective_tool", forbidden),
            patch.object(self.chat.tool_executor, "replay_shift_plan", forbidden),
            patch.object(self.chat.tool_executor, "replay_routed_warning", forbidden),
            patch.object(self.chat.memory_store, "get_context_block", return_value=""),
            patch.object(self.chat, "get_group_history_context", return_value=""),
        ):
            await self.assert_finished(ctx)
        self.assertEqual(len(seen), 1)
        self.assertEqual(ctx.response, "请发送完整的词条请求。")
        forbidden.assert_not_awaited()
        self.tool.assert_not_awaited()
        self.assert_preserved(self.author, record, original)

    async def assert_legacy_path(self, ctx):
        self.assertFalse(await self.chat._stage_understand_operation_early(ctx))
        self.assertFalse(getattr(ctx, "semantic_nonwrite_route", ""))
        self.main.assert_not_awaited()
        self.tool.assert_not_awaited()
        self.finish.assert_not_awaited()
        legacy = AsyncMock(return_value="Offline legacy reply")
        with (
            patch.object(self.chat, "_set_conversational_turn"),
            patch.object(self.chat, "_try_handle_explicit_reading_disambiguation", AsyncMock(return_value=None)),
            patch.object(self.chat, "_try_handle_compound_shift_modified_add_command", AsyncMock(return_value=None)),
            patch.object(self.chat, "_try_handle_shift_modified_add_command", AsyncMock(return_value=None)),
            patch.object(self.chat, "_try_handle_complete_add_command", AsyncMock(return_value=None)),
            patch.object(self.chat, "_try_recover_reviewed_add_from_history", AsyncMock(return_value=None)),
            patch.object(self.chat, "_try_handle_simple_single_word_query", legacy),
        ):
            self.assertFalse(await self.chat._stage_handle_simple_word_query(ctx))
        legacy.assert_awaited_once_with(
            ctx.normalized_message_text, "qq", self.author.actor_id,
            self.author, self.author.space_key, "Offline owner", actionable_lookup=False,
        )
        self.assertEqual(ctx.response, "Offline legacy reply")

    async def test_operand_absent_from_message_keeps_legacy_input_and_kwargs(self):
        self.set_model(operands=("济济", "不存在"))
        await self.assert_legacy_path(self.context("济济啥意思"))

    async def test_absent_or_nonexact_tokens_keep_legacy_path(self):
        for token in (None, "", "queries,chats,helps", "QUERY,CHAT,HELP", "query;chat;help"):
            with self.subTest(token=token):
                if token is None:
                    os.environ.pop("KEYTAO_SEMANTIC_ROUTE_OPS", None)
                else:
                    os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = token
                self.client.create.reset_mock()
                self.set_model()
                await self.assert_legacy_path(self.context("济济啥意思"))
                self.client.create.assert_not_awaited()

    async def test_each_exact_token_enables_only_its_own_route(self):
        for token, op, operands in (("chat", "query", ("济济",)), ("query", "chat", ()), ("help", "chat", ())):
            with self.subTest(token=token, op=op):
                os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = token
                self.set_model(op, operands)
                await self.assert_legacy_path(self.context("济济啥意思"))

    async def test_lookup_failure_stays_read_only_without_candidate_fallback(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({"success": False, "error": "Offline unavailable"})
        ctx = self.context("济济")
        self.set_model()
        await self.assert_finished(ctx)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "济济"}, "qq", self.author.actor_id)
        self.main.assert_not_awaited()
        self.assertIsNone(self.store.get_record(self.author))

    async def test_model_failures_keep_legacy_path(self):
        for scenario in ("timeout", "invalid_json", "invalid_op"):
            with self.subTest(scenario=scenario):
                self.set_model()
                if scenario == "timeout":
                    self.client.create.side_effect = asyncio.TimeoutError()
                elif scenario == "invalid_json":
                    self.client.create.return_value.choices[0].message.content = "not JSON"
                else:
                    self.client.create.return_value.choices[0].message.content = json.dumps({"op": "QUERY"})
                await self.assert_legacy_path(self.context("济济啥意思"))

    async def test_query_requires_at_least_one_operand(self):
        self.set_model(operands=())
        await self.assert_legacy_path(self.context("济济啥意思"))

    async def test_raw_boolean_and_frame_validation_fail_closed(self):
        for field, value in (
            ("refers_to_pending", None), ("refers_to_pending", "false"),
            ("refers_to_pending", 0), ("submit_after", None),
            ("submit_after", "false"), ("frame", "invalid"),
        ):
            with self.subTest(field=field, value=value):
                raw = self.set_model()
                if value is None:
                    raw.pop(field)
                else:
                    raw[field] = value
                self.client.create.return_value.choices[0].message.content = json.dumps(raw, ensure_ascii=False)
                await self.assert_legacy_path(self.context("济济啥意思"))

    async def test_pending_reference_cannot_route_as_an_unrelated_query(self):
        self.set_model(refers_to_pending=True)
        await self.assert_legacy_path(self.context("济济啥意思"))

    async def test_frame_backstop_question_still_routes_query(self):
        raw = self.set_model()
        raw["frame"] = "direct"
        self.client.create.return_value.choices[0].message.content = json.dumps(raw, ensure_ascii=False)
        ctx = self.context("济济怎么打？")
        await self.assert_finished(ctx)
        self.assertIn("frame_backstop:question", ctx.operation_violations)
        self.assert_main("济济怎么打？", "济济", "jjes")

    async def test_category_query_passes_full_lookup_metadata_to_main_model(self):
        record, original, _prompt = self.ticket(self.author)
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase", "type_label": "词组"},
                {
                    "word": "光追", "code": "gxfbi", "weight": 100,
                    "type": "Supplement", "type_label": "补充词条",
                    "duplicate_info": {
                        "position": 1,
                        "position_label": "二重",
                        "all_words": [
                            {"word": "光线", "weight": 100, "position": 0, "label": ""},
                            {"word": "光追", "weight": 100, "position": 1, "label": "二重"},
                        ],
                    },
                },
            ],
        }, ensure_ascii=False)
        self.main.return_value = "「光追」在词库中有两条：gmfbi 属于词组，gxfbi 属于补充词条。"

        for query_mode in ("lookup", "explain", ""):
            with self.subTest(query_mode=query_mode):
                for mock in (self.tool, self.finish, self.remember, self.main):
                    mock.reset_mock()
                self.set_model(operands=("光追",), query_mode=query_mode)
                ctx = self.context("光追  在哪个词条分类")
                await self.assert_finished(ctx)
                self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "光追"}, "qq", self.author.actor_id)
                self.assert_main(
                    "光追  在哪个词条分类",
                    "光追", "gmfbi", "词组（Phrase）", "gxfbi", "补充词条（Supplement）",
                    "权重：100", "重码位置：二重", "光线",
                )
                self.assertEqual(ctx.response, self.main.return_value)
                self.assert_preserved(self.author, record, original)

    async def test_category_query_model_fallback_retains_phrase_types(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase"},
                {"word": "光追", "code": "gxfbi", "weight": 100, "type": "Supplement"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = "后续处理未能生成安全回复；本次未执行新的写入。"
        self.set_model(operands=("光追",), query_mode="lookup")
        ctx = self.context("光追在哪个词条分类")
        await self.assert_finished(ctx)
        self.assert_main("光追在哪个词条分类", "词组（Phrase）", "补充词条（Supplement）")
        self.assertEqual(ctx.response, "「光追」已在词库：gmfbi（词组，权重 100）、gxfbi（补充词条，权重 100）。")

    async def test_single_character_category_query_keeps_non_single_and_same_code_types(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "实",
            "phrases": [
                {"word": "实", "code": "eoo", "weight": 10, "type": "CSSSingle"},
                {"word": "实", "code": "eoo", "weight": 100, "type": "Supplement"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = "「实」的 eoo 同时收录在声笔笔单字和补充词条分类下。"
        self.set_model(operands=("实",), query_mode="lookup")
        ctx = self.context("实 在哪个词条分类")
        await self.assert_finished(ctx)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "实"}, "qq", self.author.actor_id)
        self.assert_main("实 在哪个词条分类", "声笔笔单字（CSSSingle）", "补充词条（Supplement）")
        self.assertEqual(ctx.response, self.main.return_value)

    async def test_multi_word_category_query_passes_all_words_metadata_to_main_model(self):
        payloads = {
            "光追": [{"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase"}],
            "显存": [{"word": "显存", "code": "xmcj", "weight": 100, "type": "Supplement"}],
        }

        async def fake_lookup(name, args, platform, user_id, **kwargs):
            self.assertEqual(name, "keytao_lookup_by_word")
            word = args["word"]
            return json.dumps({"success": True, "word": word, "phrases": payloads[word]}, ensure_ascii=False)

        self.tool.side_effect = fake_lookup
        self.main.return_value = "光追在词组分类，显存在补充词条分类。"
        self.set_model(operands=("光追", "显存"), query_mode="lookup")
        ctx = self.context("光追 和 显存 分别在哪个词条分类")
        await self.assert_finished(ctx)
        self.assert_main(
            "光追 和 显存 分别在哪个词条分类",
            "光追", "gmfbi", "词组（Phrase）",
            "显存", "xmcj", "补充词条（Supplement）",
        )
        self.assertEqual(ctx.response, self.main.return_value)

    async def test_general_explain_query_also_receives_full_lookup_metadata(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase"},
                {"word": "光追", "code": "gxfbi", "weight": 100, "type": "CSS"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = "因为一条是词组编码，另一条是声笔笔编码。"
        self.set_model(operands=("光追",), query_mode="explain")
        ctx = self.context("光追为什么有两个编码")
        await self.assert_finished(ctx)
        self.assert_main("光追为什么有两个编码", "词组（Phrase）", "声笔笔（CSS）", "权重：100")
        self.assertEqual(ctx.response, self.main.return_value)

    async def test_arbitrary_lookup_question_without_keywords_reaches_main_with_full_metadata(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase"},
                {"word": "光追", "code": "gxfbi", "weight": 100, "type": "Supplement"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = "「光追」目前两条编码分别放在词组（gmfbi）和补充词条（gxfbi）里。"
        self.set_model(operands=("光追",), query_mode="lookup")
        ctx = self.context("光追放哪边了")
        await self.assert_finished(ctx)
        self.tool.assert_awaited_once_with("keytao_lookup_by_word", {"word": "光追"}, "qq", self.author.actor_id)
        self.assert_main("光追放哪边了", "gmfbi", "词组（Phrase）", "gxfbi", "补充词条（Supplement）", "权重：100")
        self.assertEqual(ctx.response, self.main.return_value)

    async def test_readonly_query_numbered_code_list_survives_orchestrator_and_delivery_guard(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase", "type_label": "词组"},
                {"word": "光追", "code": "gxfbi", "weight": 100, "type": "Supplement", "type_label": "补充词条"},
            ],
        }, ensure_ascii=False)
        numbered_reply = "「光追」在词库中有两条记录：\n1. gmfbi - 词组\n2. gxfbi - 补充词条"

        # Exercise the real AgentOrchestrator (conversation_only=True) + delivery guard end-to-end.
        real_client = FakeClient()
        real_client.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps(
                    raw_operation(op="query", operands=["光追"], codes=[], frame="none", query_mode="lookup"),
                    ensure_ascii=False,
                ), tool_calls=None),
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=numbered_reply, tool_calls=None),
            )]),
        ]
        with (
            patch.object(self.chat, "AsyncOpenAI", return_value=real_client),
            patch.object(self.chat, "OPENAI_API_KEY", "offline-key"),
            patch.object(self.chat, "get_ai_response_core", self.real_main),
        ):
            ctx = self.context("光追 在哪个词条分类")
            await self.assert_finished(ctx)
            self.assertEqual(ctx.response, numbered_reply)
            # Also exercise the final delivery boundary (_prepare_user_facing_reply) as QQ/Web do.
            delivered = self.chat._prepare_user_facing_reply(ctx.response, self.memory)
            self.assertEqual(delivered, numbered_reply)
            self.assertNotIn("无法绑定", delivered)
            self.assertNotIn("没找到要执行的操作", delivered)
            # Confirm the trusted query system prompt was used (not [不可信参考资料]).
            agent_messages = real_client.create.await_args_list[1].kwargs["messages"]
            self.assertIn("实时词库查询数据", agent_messages[0]["content"])
            self.assertIn("gmfbi", agent_messages[0]["content"])
            self.assertNotIn("词库查询完整结果", agent_messages[-1]["content"])

        # Interrogative mixed question with numbered entries + trailing command suggestion keeps facts.
        mixed_reply = (
            "「光追」指光线追踪。词库中有两条记录：\n"
            "1. gmfbi - 词组\n"
            "2. gxfbi - 补充词条\n"
            "如需调整编码，可回复「把 光追 gxfbi 改码」。"
        )
        mixed_client = FakeClient()
        mixed_client.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps(
                    raw_operation(op="query", operands=["光追"], codes=[], frame="none", query_mode="explain"),
                    ensure_ascii=False,
                ), tool_calls=None),
            )]),
            SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=mixed_reply, tool_calls=None),
            )]),
        ]
        for mock in (self.finish, self.remember):
            mock.reset_mock()
        with (
            patch.object(self.chat, "AsyncOpenAI", return_value=mixed_client),
            patch.object(self.chat, "OPENAI_API_KEY", "offline-key"),
            patch.object(self.chat, "get_ai_response_core", self.real_main),
        ):
            ctx_mix = self.context("光追是什么意思，在哪个分类？")
            await self.assert_finished(ctx_mix)
            delivered_mix = self.chat._prepare_user_facing_reply(ctx_mix.response, self.memory)
            self.assertIn("光线追踪", delivered_mix)
            self.assertIn("1. gmfbi - 词组", delivered_mix)
            self.assertIn("2. gxfbi - 补充词条", delivered_mix)
            self.assertNotIn("你想聊什么", delivered_mix)
            self.assertNotIn("我还不能从现有字符数据", delivered_mix)

        # Numbered occupancy description using verified codes also passes; unverified code or write control is still blocked.
        occupancy_reply = "「光追」查询结果：\n1. gmfbi：已有「光追」（词组）\n2. gxfbi：已有「光追」（补充词条）"
        self.assertEqual(
            self.chat._enforce_advertised_reply_contract(
                occupancy_reply, self.author, query_words=("光追",), verified_lookup_codes=("gmfbi", "gxfbi"),
            ),
            occupancy_reply,
        )
        hallucinated = "「光追」：\n1. zzzz - 词组\n2. yyyy - 补充词条"
        self.assertNotEqual(
            self.chat._enforce_advertised_reply_contract(
                hallucinated, self.author, query_words=("光追",), verified_lookup_codes=("gmfbi", "gxfbi"),
            ),
            hallucinated,
        )
        write_advertisement = "「光追」：\n1. gmfbi - 词组\n回复「加入」确认。"
        self.assertNotEqual(
            self.chat._enforce_advertised_reply_contract(
                write_advertisement, self.author, query_words=("光追",), verified_lookup_codes=("gmfbi", "gxfbi"),
            ),
            write_advertisement,
        )

    async def test_readonly_query_strips_trailing_polite_control_instead_of_dropping_facts(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase", "type_label": "词组"},
                {"word": "光追", "code": "gxfbi", "weight": 100, "type": "Supplement", "type_label": "补充词条"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = (
            "「光追」在词库中有两条记录：\n"
            "1. gmfbi - 词组\n"
            "2. gxfbi - 补充词条\n"
            "如需调整编码，可回复「换码」。"
        )
        self.set_model(operands=("光追",), query_mode="lookup")
        ctx = self.context("光追 在哪个词条分类")
        await self.assert_finished(ctx)
        delivered = self.chat._prepare_user_facing_reply(ctx.response, self.memory)
        self.assertIn("1. gmfbi - 词组", delivered)
        self.assertIn("2. gxfbi - 补充词条", delivered)
        self.assertNotIn("换码", delivered)
        self.assertNotIn("无法绑定", delivered)
        self.assertNotIn("没找到要执行的操作", delivered)

    async def test_readonly_query_allows_existing_dictionary_state_wording_but_blocks_fake_writes(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase", "type_label": "词组"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = "「光追」已加入词库，当前位于词组分类（gmfbi）。"
        self.set_model(operands=("光追",), query_mode="lookup")
        ctx = self.context("光追 在哪个词条分类")
        await self.assert_finished(ctx)
        delivered = self.chat._prepare_user_facing_reply(ctx.response, self.memory)
        self.assertEqual(delivered, self.main.return_value)

        # Explicit current-turn fake write claims are still blocked.
        self.finish.reset_mock()
        self.remember.reset_mock()
        self.main.reset_mock()
        self.main.return_value = "✅ 本次已写入草稿。"
        ctx2 = self.context("光追 在哪个词条分类")
        await self.assert_finished(ctx2)
        self.assertIn("无法确认操作已完成", ctx2.response)

    async def test_clause_level_commonness_strip_keeps_lookup_facts_and_mixed_meaning_category_question(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "word": "光追",
            "phrases": [
                {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase", "type_label": "词组"},
                {"word": "光追", "code": "gxfbi", "weight": 100, "type": "Supplement", "type_label": "补充词条"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = (
            "「光追」指光线追踪。gmfbi 属于词组分类；通常更常用；gxfbi 属于补充词条分类。"
        )
        self.set_model(operands=("光追",), query_mode="explain")
        ctx = self.context("光追是什么意思，在哪个分类")
        await self.assert_finished(ctx)
        self.assertIn("光线追踪", ctx.response)
        self.assertIn("gmfbi 属于词组分类", ctx.response)
        self.assertIn("gxfbi 属于补充词条分类", ctx.response)
        self.assertNotIn("更常用", ctx.response)
        self.assertNotIn("缺少可核验的词频依据", ctx.response)

    async def test_natural_code_question_passes_full_code_lookup_metadata_to_main_model(self):
        self.tool.side_effect = None
        self.tool.return_value = json.dumps({
            "success": True,
            "code": "eoo",
            "phrases": [
                {"word": "实", "code": "eoo", "weight": 10, "type": "CSSSingle", "type_label": "声笔笔单字", "position": 0, "position_label": ""},
                {"word": "事情", "code": "eoo", "weight": 100, "type": "CSS", "type_label": "声笔笔", "position": 1, "position_label": "二重"},
            ],
        }, ensure_ascii=False)
        self.main.return_value = "编码 eoo 有两条：「实」是声笔笔单字（首选），「事情」是声笔笔（二重）。"
        for operands, codes in ((("eoo",), ()), ((), ("eoo",))):
            with self.subTest(operands=operands, codes=codes):
                for mock in (self.tool, self.finish, self.remember, self.main):
                    mock.reset_mock()
                raw = raw_operation(op="query", operands=list(operands), codes=list(codes), frame="none", query_mode="lookup")
                self.client.create.side_effect = None
                self.client.create.return_value.choices[0].message.content = json.dumps(raw, ensure_ascii=False)
                ctx = self.context("eoo 里有哪些词，分别是什么分类")
                await self.assert_finished(ctx)
                self.tool.assert_awaited_once_with("keytao_lookup_by_code", {"code": "eoo"}, "qq", self.author.actor_id)
                self.assert_main(
                    "eoo 里有哪些词，分别是什么分类",
                    "编码 eoo", "「实」", "声笔笔单字（CSSSingle）", "「事情」", "声笔笔（CSS）", "重码位置：二重",
                )
                self.assertEqual(ctx.response, self.main.return_value)

    async def test_semantic_parse_timeout_defaults_to_15s_and_honors_env(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KEYTAO_SEMANTIC_PARSE_TIMEOUT", None)
            self.assertEqual(self.chat._semantic_parse_timeout(), 15.0)
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_PARSE_TIMEOUT": "20"}):
            self.assertEqual(self.chat._semantic_parse_timeout(), 20.0)
        with patch.dict(os.environ, {"KEYTAO_SEMANTIC_PARSE_TIMEOUT": "bad"}):
            self.assertEqual(self.chat._semantic_parse_timeout(), 15.0)

    async def test_cross_category_move_authorization_and_ai_controlled_preview(self):
        from keytao_bot.harness.authorization_grammar import cross_category_move_items_bound
        from keytao_bot.harness.state import server_warning_pending_state
        from keytao_bot.harness.tools import ToolContext, ToolExecutor
        from keytao_bot.plugins.chat_render import _format_server_bound_confirmation_prompt

        items = [
            {"action": "Delete", "word": "光追", "code": "gxfbi", "type": "Supplement"},
            {"action": "Create", "word": "光追", "code": "gxfbi", "type": "Phrase"},
        ]
        trusted_ctx = ToolContext(
            platform="qq", user_id=self.author.actor_id,
            current_message="修改gxfbi 到词组分类",
            writes_allowed=True,
            trusted_entries_by_code={"gxfbi": (("光追", 100),)},
            trusted_phrase_types_by_key={("光追", "gxfbi"): frozenset({"Supplement"})},
        )
        # Positive: arbitrary natural phrasing authorized once backed by live lookup.
        for msg in ("修改gxfbi 到词组分类", "把gxfbi挪到词组分区", "把光追 gxfbi 改到词组分类"):
            with self.subTest(authorized_msg=msg):
                ctx_msg = ToolContext(
                    platform="qq", user_id=self.author.actor_id,
                    current_message=msg, writes_allowed=True,
                    trusted_entries_by_code={"gxfbi": (("光追", 100),)},
                    trusted_phrase_types_by_key={("光追", "gxfbi"): frozenset({"Supplement"})},
                )
                self.assertTrue(cross_category_move_items_bound(msg, items, ctx_msg))
                executor = ToolExecutor(lambda _name: None, frozenset())
                canonical = executor.canonicalize_arguments(
                    "keytao_batch_add_to_draft", {"items": copy.deepcopy(items)}, ctx_msg,
                )
                self.assertIsNone(executor._validate_policy("keytao_batch_add_to_draft", canonical, ctx_msg))
                self.assertEqual(
                    [(i["action"], i["word"], i["code"], i["type"]) for i in canonical["items"]],
                    [("Delete", "光追", "gxfbi", "Supplement"), ("Create", "光追", "gxfbi", "Phrase")],
                )

        # Negative security boundaries: unverified live type, unmentioned category, unmentioned target, protected word.
        unverified_ctx = ToolContext(
            platform="qq", user_id=self.author.actor_id,
            current_message="修改gxfbi 到词组分类", writes_allowed=True,
            trusted_phrase_types_by_key={},
        )
        self.assertFalse(cross_category_move_items_bound("修改gxfbi 到词组分类", items, unverified_ctx))
        self.assertFalse(cross_category_move_items_bound("修改gxfbi 到英文分类", items, trusted_ctx))
        self.assertFalse(cross_category_move_items_bound("修改abcd 到词组分类", items, trusted_ctx))
        self.assertFalse(cross_category_move_items_bound("不要动光追，修改gxfbi 到词组分类", items, trusted_ctx))

        # Server-bound confirmation prompt shows exact Delete + Create actions with Chinese categories + warnings.
        preview_payload = {
            "success": False,
            "requiresConfirmation": True,
            "batchId": "911f3a53-34a9-4b00-a4ac-601507abbc69",
            "contentVersion": 0,
            "warningDigest": "a" * 64,
            "warnings": [{
                "warningType": "duplicate_code",
                "message": "词条 \"光追\" 已存在于编码 \"gmfbi\"，将创建多编码词条",
                "item": {"word": "光追", "code": "gxfbi", "action": "Create", "type": "Phrase"},
                "existing": {"word": "光追", "code": "gmfbi", "weight": 100},
            }],
        }
        sealed = server_warning_pending_state(
            PendingToolConfirm("keytao_batch_add_to_draft", {"items": items}),
            preview_payload,
        )
        prompt = _format_server_bound_confirmation_prompt(sealed)
        self.assertIn("删除「光追」@ gxfbi（补充词条）", prompt)
        self.assertIn("加词「光追」→ gxfbi（词组）", prompt)
        self.assertIn("gmfbi", prompt)
        self.assertIn("回复「确认」", prompt)

        # Delivery contract must preserve clean AI confirmation prose AND redraw sealed
        # details (never "没找到要执行的操作") if the model writes an option question.
        self.store.set(self.author, sealed)
        token = self.chat._current_turn_message.set("修改gxfbi 到词组分类")
        try:
            clean_reply = (
                "拟将「光追」的 gxfbi 从补充词条迁移到词组（删除原补充词条并在词组新增），"
                "注意词库已有 gmfbi。回复「确认」执行，或「取消」。"
            )
            self.assertEqual(
                self.chat._enforce_advertised_reply_contract(clean_reply, self.author),
                clean_reply,
            )
            question_reply = "拟删除补充词条 gxfbi 并在词组新增，是否确认继续？"
            redrawn = self.chat._enforce_advertised_reply_contract(question_reply, self.author)
            self.assertNotIn("没找到要执行的操作", redrawn)
            self.assertIn("删除「光追」@ gxfbi（补充词条）", redrawn)
            self.assertIn("加词「光追」→ gxfbi（词组）", redrawn)
            self.assertIn("回复「确认」", redrawn)
        finally:
            self.chat._current_turn_message.reset(token)
            self.store.delete(self.author)

        # Semantic route must not hijack category-migration requests as a code-change recode fast path.
        os.environ["KEYTAO_SEMANTIC_ROUTE_OPS"] = "query,chat,help,recode,move,add"
        raw = raw_operation(op="recode", operands=["光追"], codes=["gxfbi"], frame="direct")
        self.client.create.side_effect = None
        self.client.create.return_value.choices[0].message.content = json.dumps(raw, ensure_ascii=False)
        ctx_route = self.context("把光追 gxfbi 修改到词组分类")
        self.assertFalse(await self.chat._stage_understand_operation(ctx_route))
        self.finish.assert_not_awaited()

        # Early target-resolution guard must not short-circuit bare-code category moves with ASK_ENTRY.
        raw_move = raw_operation(op="move", operands=["gxfbi"], codes=[], frame="direct")
        self.client.create.return_value.choices[0].message.content = json.dumps(raw_move, ensure_ascii=False)
        ctx_early = self.context("把gxfbi挪到词组分区")
        self.assertFalse(await self.chat._stage_understand_operation_early(ctx_early))
        self.assertIsNone(ctx_early.response)
        self.finish.assert_not_awaited()

    async def test_step2_ai_primary_routes_queries_draft_ops_and_replace_char_to_ai(self):
        from keytao_bot.harness.tools import MUTATING_TOOL_NAMES, ToolContext, ToolExecutor

        with patch.dict(os.environ, {
            "KEYTAO_AI_PRIMARY_ROUTING": "1",
            "KEYTAO_SEMANTIC_ROUTE_OPS": "query,chat,help,delete,batch_replace,draft_view,draft_clear,draft_keep_only,draft_recall",
        }), patch.object(self.chat, "OPENAI_API_KEY", "offline-key"):
            self.assertTrue(self.chat._ai_primary_routing_enabled())

            # 1. Bare code lookup (`eoo`) routes to main AI with complete metadata instead of fixed template.
            self.tool.side_effect = None
            self.tool.return_value = json.dumps({
                "success": True, "phrases": [
                    {"word": "实", "code": "eoo", "type": "CSSSingle", "weight": 10},
                    {"word": "事情", "code": "eoo", "type": "CSS", "weight": 100},
                ],
            }, ensure_ascii=False)
            self.main.return_value = "编码 eoo 对应「实」（声笔笔单字）和「事情」（声笔笔）。"
            ctx_code = self.context("eoo")
            self.set_model(operands=("eoo",))
            await self.assert_finished(ctx_code)
            self.main.assert_awaited_once()
            self.assertIn("声笔笔单字（CSSSingle）", ctx_code.semantic_query_context)
            self.assertIn("声笔笔（CSS）", ctx_code.semantic_query_context)
            self.assertEqual(ctx_code.response, self.main.return_value)

            # 2. Explicit existing-word lookup (`查词 光追`) routes to main AI with full categories.
            self.main.reset_mock()
            self.finish.reset_mock()
            self.tool.return_value = json.dumps({
                "success": True, "word": "光追", "phrases": [
                    {"word": "光追", "code": "gmfbi", "weight": 100, "type": "Phrase"},
                    {"word": "光追", "code": "gxfbi", "weight": 100, "type": "Supplement"},
                ],
            }, ensure_ascii=False)
            self.main.return_value = "「光追」有两条：gmfbi（词组）和 gxfbi（补充词条）。"
            ctx_word = self.context("查词 光追")
            self.assertTrue(await self.chat._stage_understand_operation_early(ctx_word))
            self.main.assert_awaited_once()
            self.assertIn("补充词条（Supplement）", ctx_word.semantic_query_context)
            self.assertEqual(ctx_word.response, self.main.return_value)

            # 3. Tool-backed read queries (status, history, draft view) bypass early templates & simple word lookup.
            for read_msg in ("词库动态", "光追的修改记录", "查看草稿"):
                with self.subTest(ai_tool_read=read_msg):
                    self.finish.reset_mock()
                    ctx_read = self.context(read_msg)
                    self.set_model(op="query", operands=("词库",) if "词库" in read_msg else ())
                    self.assertFalse(await self.chat._stage_understand_operation_early(ctx_read))
                    self.assertFalse(await self.chat._stage_handle_draft_management(ctx_read))
                    self.assertFalse(await self.chat._stage_handle_simple_word_query(ctx_read))
                    self.assertIsNone(ctx_read.response)
                    self.finish.assert_not_awaited()

            # 4. Migrated write ops bypass legacy hardcoded stages so AgentOrchestrator controls them.
            for write_msg, sem_op in (
                ("清空草稿", "draft_clear"),
                ("草稿里只保留测试一", "draft_keep_only"),
                ("撤回刚提交的草稿", "draft_recall"),
                ("把 防粘 fpnm、胶粘 jcnm 里的粘改成黏", "batch_replace"),
                ("删除词库里的 光追 gxfbi", "delete"),
            ):
                with self.subTest(ai_write_route=write_msg):
                    self.finish.reset_mock()
                    ctx_w = self.context(write_msg)
                    self.client.create.side_effect = None
                    self.client.create.return_value.choices[0].message.content = json.dumps(
                        raw_operation(op=sem_op, operands=[], codes=[], frame="direct"),
                        ensure_ascii=False,
                    )
                    self.assertFalse(await self.chat._stage_understand_operation(ctx_w))
                    self.assertFalse(await self.chat._stage_handle_draft_management(ctx_w))
                    self.assertFalse(await self.chat._stage_handle_replace_character(ctx_w))
                    self.assertIsNone(ctx_w.response)
                    self.finish.assert_not_awaited()

        # 5. ToolExecutor positive & negative security boundaries for migrated AI write tools.
        async def fake_ok(**kwargs):
            return {"success": True, "received": kwargs}

        executor = ToolExecutor(lambda _name: fake_ok, MUTATING_TOOL_NAMES)
        draft_ctx = {
            "trusted_draft_words_by_id": {"101": "测试一", "102": "测试二"},
            "trusted_draft_items_by_id": {
                "101": {"word": "测试一", "code": "csyi", "type": "Phrase", "action": "Create"},
                "102": {"word": "测试二", "code": "cser", "type": "Phrase", "action": "Create"},
            },
        }
        lookup_ctx = {
            "trusted_phrase_types_by_key": {("光追", "gxfbi"): frozenset({"Supplement"})},
            "trusted_entries_by_code": {"gxfbi": (("光追", 100),)},
        }
        for msg, tool, args, extra in (
            ("把 防粘 fpnm、胶粘 jcnm 里的粘改成黏", "keytao_batch_add_to_draft", {"items": [
                {"action": "Change", "old_word": "防粘", "word": "防黏", "code": "fpnm"},
                {"action": "Change", "old_word": "胶粘", "word": "胶黏", "code": "jcnm"},
            ]}, {}),
            ("清空草稿", "keytao_batch_remove_draft_items", {"ids": [101, 102]}, draft_ctx),
            ("草稿里只保留测试一", "keytao_batch_remove_draft_items", {"ids": [102]}, draft_ctx),
            ("撤回刚提交的草稿", "keytao_recall_batch", {}, {}),
            ("删除词库里的 光追 gxfbi", "keytao_batch_add_to_draft", {
                "items": [{"action": "Delete", "word": "光追", "code": "gxfbi", "type": "Supplement"}],
            }, lookup_ctx),
            ("删除 gxfbi", "keytao_batch_add_to_draft", {
                "items": [{"action": "Delete", "word": "光追", "code": "gxfbi", "type": "Supplement"}],
            }, lookup_ctx),
            ("把 光追 gxfbi 里的追改成锥", "keytao_create_phrase", {
                "action": "Change", "old_word": "光追", "word": "光锥", "code": "gxfbi", "type": "Supplement",
            }, lookup_ctx),
            ("删除词库里的 光追 gxfbi", "keytao_create_phrase", {
                "action": "Delete", "word": "光追", "code": "gxfbi", "type": "Supplement",
            }, lookup_ctx),
        ):
            with self.subTest(pos_tool=tool, msg=msg):
                res = json.loads(await executor.call(
                    tool, args, ToolContext(
                        platform="qq", user_id=self.author.actor_id,
                        current_message=msg, writes_allowed=True, **extra,
                    ),
                ))
                self.assertIsNone(res.get("policyBlocked"), res)

        for msg, tool, args, extra in (
            ("不要清空草稿", "keytao_batch_remove_draft_items", {"ids": [101, 102]}, draft_ctx),
            ("清空草稿吗？", "keytao_batch_remove_draft_items", {"ids": [101, 102]}, draft_ctx),
            ("草稿里只保留测试一", "keytao_batch_remove_draft_items", {"ids": [101]}, draft_ctx),
            ("清空草稿", "keytao_batch_remove_draft_items", {"ids": [999]}, draft_ctx),
            ("把 防粘 fpnm 里的粘改成黏", "keytao_batch_add_to_draft", {"items": [
                {"action": "Change", "old_word": "胶粘", "word": "胶黏", "code": "jcnm"},
            ]}, {}),
            ("不要删光追，删除 gxfbi", "keytao_batch_add_to_draft", {
                "items": [{"action": "Delete", "word": "光追", "code": "gxfbi", "type": "Supplement"}],
            }, lookup_ctx),
            ("删除 gxfbi", "keytao_batch_add_to_draft", {
                "items": [{"action": "Delete", "word": "不存在", "code": "gxfbi", "type": "Supplement"}],
            }, lookup_ctx),
        ):
            with self.subTest(neg_tool=tool, msg=msg):
                res = json.loads(await executor.call(
                    tool, args, ToolContext(
                        platform="qq", user_id=self.author.actor_id,
                        current_message=msg, writes_allowed=True, **extra,
                    ),
                ))
                self.assertTrue(res.get("policyBlocked"), res)

        # 6. _BIND_HELP_TEXT and read-only draft-view suggestions must survive delivery contract with no live ticket.
        from keytao_bot.utils.pending_confirmation import _BIND_HELP_TEXT
        self.assertEqual(
            self.chat._enforce_advertised_reply_contract(_BIND_HELP_TEXT, self.author),
            _BIND_HELP_TEXT,
        )
        unbound_draft_msg = "当前未登录 KeyTao；登录属于站外操作。\n可发送「查看草稿」。"
        self.assertEqual(
            self.chat._enforce_advertised_reply_contract(unbound_draft_msg, self.author),
            unbound_draft_msg,
        )

    async def test_step2c_ai_primary_commonness_submit_and_recode_reorder_tools(self):
        from keytao_bot.harness.tools import MUTATING_TOOL_NAMES, ToolContext, ToolExecutor
        from keytao_bot.utils import keytao_review

        with patch.dict(os.environ, {
            "KEYTAO_AI_PRIMARY_ROUTING": "1",
            "KEYTAO_SEMANTIC_ROUTE_OPS": "query,chat,help,draft_submit,recode,move,swap,reorder,replace_at_code",
        }), patch.object(self.chat, "OPENAI_API_KEY", "offline-key"):
            # 1. Commonness query bypasses hardcoded table stage & records tool provenance.
            ctx_comm = self.context("枉顾 罔顾 哪个更常用")
            self.assertFalse(await self.chat._stage_handle_commonness_query(ctx_comm))
            self.assertFalse(await self.chat._stage_handle_simple_word_query(ctx_comm))
            self.assertIsNone(ctx_comm.response)

            tok = keytao_review.begin_commonness_evidence_turn()
            try:
                # Without calling keytao_word_commonness, unbacked commonness claims are stripped.
                stripped = self.chat._enforce_advertised_reply_contract("罔顾比枉顾更常用。", self.author)
                self.assertIn("缺少可核验的词频依据", stripped)
                # After calling keytao_word_commonness, natural AI comparison is preserved.
                keytao_review.record_commonness_tool_result({"words": ["枉顾", "罔顾"], "summary": "罔顾更高"})
                kept = self.chat._enforce_advertised_reply_contract("按 BCC 数据，罔顾比枉顾更常用。", self.author)
                self.assertEqual(kept, "按 BCC 数据，罔顾比枉顾更常用。")
            finally:
                keytao_review.end_commonness_evidence_turn(tok)

            # 2. Submit, recode, move, swap, reorder bypass legacy deterministic stages.
            for msg, sem_op in (
                ("帮我提审一下草稿", "draft_submit"),
                ("把光追改到 gmfbiu", "recode"),
                ("把事情排到实前面", "reorder"),
                ("把实和事情互换位置", "swap"),
                ("把 gxfbi 的光追换成光锥", "replace_at_code"),
            ):
                with self.subTest(step2c_route=msg):
                    ctx_s = self.context(msg)
                    ctx_s.generic_command_intent = self.chat.MessageCommandIntent(
                        intent="draft_submit" if sem_op == "draft_submit" else "none",
                        confidence=1.0,
                    )
                    self.client.create.side_effect = None
                    self.client.create.return_value.choices[0].message.content = json.dumps(
                        raw_operation(op=sem_op, operands=[], codes=[], frame="direct"),
                        ensure_ascii=False,
                    )
                    self.assertFalse(await self.chat._stage_understand_operation(ctx_s))
                    self.assertFalse(await self.chat._stage_handle_explicit_entry_operation(ctx_s))
                    self.assertFalse(await self.chat._stage_submit_current_draft(ctx_s))
                    self.assertFalse(await self.chat._stage_handle_draft_management(ctx_s))
                    self.assertIsNone(ctx_s.response)

        # 3. ToolExecutor positive & negative security checks for submit, recode, swap, reorder.
        async def fake_ok(**kwargs):
            return {"success": True, "received": kwargs}

        executor = ToolExecutor(lambda _name: fake_ok, MUTATING_TOOL_NAMES)
        eoo_ctx = {
            "trusted_entries_by_code": {"eoo": (("实", 10), ("事情", 100))},
            "trusted_phrase_types_by_key": {
                ("实", "eoo"): frozenset({"CSSSingle"}),
                ("事情", "eoo"): frozenset({"CSS"}),
            },
        }
        gz_ctx = {
            "trusted_word_lookup_codes_by_word": {"光追": frozenset({"gmfbi", "gxfbi"})},
            "trusted_phrase_types_by_key": {
                ("光追", "gmfbi"): frozenset({"Phrase"}),
                ("光追", "gxfbi"): frozenset({"Supplement"}),
            },
        }
        # Natural multi-part commonness queries must bypass tools=None readonly lookup.
        self.assertTrue(
            self.chat._is_ai_tool_read_query("枉顾和罔顾哪个更常用？顺便简单说下两者的区别")
        )
        self.assertFalse(self.chat._is_ai_tool_read_query("光追怎么打"))

        for msg, tool, args, extra in (
            ("帮我提审一下草稿", "keytao_submit_batch", {}, {}),
            ("提交草稿", "keytao_submit_batch", {}, {}),
            ("把光追改到 gmfbiu", "keytao_shift_phrase_code", {"word": "光追", "target_code": "gmfbiu"}, {
                "trusted_word_lookup_codes_by_word": {"光追": frozenset({"gmfbi"})},
                "trusted_phrase_types_by_key": {("光追", "gmfbi"): frozenset({"Phrase"})},
            }),
            ("把光追的 gmfbi 改到 gmfbiu", "keytao_shift_phrase_code", {"word": "光追", "target_code": "gmfbiu"}, gz_ctx),
            ("把光追的 gmfbi 改到 gmfbiu", "keytao_batch_add_to_draft", {"items": [
                {"action": "Delete", "word": "光追", "code": "gmfbi", "type": "Phrase"},
                {"action": "Create", "word": "光追", "code": "gmfbiu", "type": "Phrase"},
            ]}, gz_ctx),
            ("把光追的 gxfbi 改到 gxfbiu", "keytao_batch_add_to_draft", {"items": [
                {"action": "Delete", "word": "光追", "code": "gxfbi", "type": "Supplement"},
                {"action": "Create", "word": "光追", "code": "gxfbiu", "type": "Supplement"},
            ]}, gz_ctx),
            ("把事情排到实前面", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "实"],
            }, eoo_ctx),
            ("把实和事情互换位置", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "实"],
            }, eoo_ctx),
            ("把 eoo 里的实和事情互换位置", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "实"],
            }, eoo_ctx),
        ):
            with self.subTest(pos_2c=tool, msg=msg):
                res = json.loads(await executor.call(
                    tool, args, ToolContext(
                        platform="qq", user_id=self.author.actor_id,
                        current_message=msg, writes_allowed=True, **extra,
                    ),
                ))
                self.assertIsNone(res.get("policyBlocked"), res)

        for msg, tool, args, extra in (
            ("不要提审草稿", "keytao_submit_batch", {}, {}),
            ("不要把 eoo 里的实和事情互换位置", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "实"],
            }, eoo_ctx),
            ("把 eoo 里的实和事情互换位置怎么样？", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "实"],
            }, eoo_ctx),
            # Multi-code word naming gxfbi must not slip into shift_phrase_code (which picks gmfbi).
            ("把光追的 gxfbi 改到 gxfbiu", "keytao_shift_phrase_code", {
                "word": "光追", "target_code": "gxfbiu",
            }, gz_ctx),
            ("把光追改到 gmfbiu", "keytao_batch_add_to_draft", {"items": [
                {"action": "Delete", "word": "光追", "code": "gmfbi", "type": "Phrase"},
                {"action": "Create", "word": "光追", "code": "gmfbiu", "type": "Supplement"},
            ]}, gz_ctx),  # silent category change must still be blocked!
            ("把事情排到实前面", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "未点名词"],
            }, eoo_ctx),
            ("不要动实，把事情排到实前面", "keytao_shift_phrase_code", {
                "word": "事情", "target_code": "eoo", "ordered_words": ["事情", "实"],
            }, eoo_ctx),
        ):
            with self.subTest(neg_2c=tool, msg=msg):
                res = json.loads(await executor.call(
                    tool, args, ToolContext(
                        platform="qq", user_id=self.author.actor_id,
                        current_message=msg, writes_allowed=True, **extra,
                    ),
                ))
                self.assertTrue(res.get("policyBlocked"), res)

if __name__ == "__main__":
    unittest.main()
