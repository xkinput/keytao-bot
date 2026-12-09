"""Owner rule: a pure delete that empties a code with longer entries under it must fill the code."""

import unittest
from unittest.mock import AsyncMock, patch

from keytao_bot.utils import keytao_review

HEMS_CODES = ["hems", "hemsu", "hemsuo"]


class DeleteGapFixture(unittest.IsolatedAsyncioTestCase):
    """Real keytao-draft tools over a fake KeyTao server and a fake encyclopedia search."""

    from tests.helpers import (
        B19PartialReplyBindingTests_matcher_send as matcher_send,
        B19PartialReplyBindingTests_matcher_finish as matcher_finish,
        B19PartialReplyBindingTests_turn as turn,
        B24DisplaceTests_tearDown as tearDown,
    )

    def setUp(self):
        from tests.helpers import B24DisplaceTests_setUp, DisplaceHTTP, OfflineResponse, TOOLS, urlsplit
        import copy
        import json

        B24DisplaceTests_setUp(self)
        self.tools = TOOLS

        class GapHTTP(DisplaceHTTP):
            def _response(self, method, url, kwargs):
                path = urlsplit(url).path
                if path == "/api/bot/evidence/fetch":
                    return OfflineResponse({"success": False}, 404)
                if path == "/api/phrases/encode":
                    word = (kwargs.get("params") or {})["word"]
                    self.requests.append((method, path, {"word": word}))
                    return OfflineResponse({
                        "input": word, "type": "二字词", "codes": HEMS_CODES, "altCodes": [],
                        "flyKeyVariants": [], "phrasePinyins": ["he ma"],
                        "pronunciationSource": "zdic-phrase", "standardPronunciationStatus": "found",
                        "chars": [{"char": char, "pinyin": pinyin, "pinyins": [pinyin],
                                   "pronunciationLookupStatus": "found", "phoneticCode": code, "shapeCode": "u"}
                                  for char, pinyin, code in zip(word, ("he", "ma"), ("he", "ms"))],
                    })
                response = super()._response(method, url, kwargs)
                if path.endswith(("/pull-requests/batch", "/pull-requests/batch-draft")):
                    # The server warns on every Create that joins an occupied code.
                    body = json.loads(kwargs["content"]) if kwargs.get("content") is not None else kwargs.get("json") or {}
                    payload = response.json()
                    payload["warnings"] = [
                        {"warningType": "duplicate_code", "item": copy.deepcopy(item),
                         "existing": [entry for entry in self.entries if entry["code"] == item["code"]]}
                        for item in body["items"]
                        if item.get("action") == "Create" and any(entry["code"] == item["code"] for entry in self.entries)
                    ]
                    payload["warnedCount"] = len(payload["warnings"])
                    return OfflineResponse(payload, response.status_code)
                return response

        self.http = GapHTTP()
        self.http.entries = [
            {"word": "和马", "code": "hems", "type": "Phrase", "weight": 100},
            {"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100},
            {"word": "合码", "code": "hemsi", "type": "Phrase", "weight": 100},
        ]
        self.enterContext(patch.object(TOOLS.http_client, "_keytao_client", self.http))
        self.enterContext(patch.object(TOOLS.httpx, "AsyncClient", side_effect=lambda **_kwargs: self.http, create=True))
        self.actor = self.replay.author.actor_id
        self.search = AsyncMock(return_value=keytao_review._LookupResults([]))
        self.enterContext(patch.object(keytao_review, "_search_web", self.search))

    def posted(self, suffix):
        return [body for method, path, body in self.http.requests if method == "POST" and path.endswith(suffix)]

    async def delete(self, word="和马", code="hems", phrase_type="Phrase"):
        return await self.tools.keytao_batch_add_to_draft(
            "qq", self.actor, [{"action": "Delete", "word": word, "code": code, "type": phrase_type}],
        )


class DeleteGapRuleTests(DeleteGapFixture):
    async def test_refuses_delete_that_strands_code_and_lists_capped_candidates(self):
        self.http.entries += [
            {"word": "禾苗", "code": "hemsa", "type": "Phrase", "weight": 100},
            {"word": "荷码", "code": "hemse", "type": "Phrase", "weight": 101},
        ]
        result = await self.delete()
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])
        gap, = result["gapFills"]
        self.assertEqual(gap["code"], "hems")
        self.assertEqual(gap["deleted"], [{"word": "和马", "code": "hems", "type": "Phrase"}])
        self.assertEqual(len(gap["candidates"]), 3)
        self.assertTrue(all(row["code"].startswith("hems") and len(row["code"]) == 5 for row in gap["candidates"]))
        self.assertIn("删除「和马」后 hems 会变成空码", result["message"])
        self.assertIn("本次未删除", result["message"])
        self.assertIn(f"删除 {gap['candidates'][0]['word']} {gap['candidates'][0]['code']}；"
                      f"添加 {gap['candidates'][0]['word']} hems", result["message"])
        self.assertIn("删词 和马 hems", result["message"])

    async def test_allows_delete_when_code_keeps_a_duplicate(self):
        self.http.entries.append({"word": "和吗", "code": "hems", "type": "Phrase", "weight": 101})
        result = await self.delete()
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)
        self.assertEqual(len(self.posted("/pull-requests/batch-draft")), 1)

    async def test_allows_delete_without_longer_entries(self):
        self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
        result = await self.delete()
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)

    async def test_other_dictionary_occupant_keeps_code_filled(self):
        self.http.entries.append({"word": "hems", "code": "hems", "type": "English", "weight": 100})
        result = await self.delete()
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)

    async def test_longer_entry_in_other_dictionary_still_requires_fill(self):
        self.http.entries = [
            {"word": "和马", "code": "hems", "type": "Phrase", "weight": 100},
            {"word": "荷", "code": "hemsv", "type": "CSS", "weight": 100},
        ]
        result = await self.delete()
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual(result["gapFills"][0]["candidates"],
                         [{"word": "荷", "code": "hemsv", "type": "CSS", "weight": 100}])

    async def test_two_letter_deeper_entry_requires_fill(self):
        self.http.entries = [
            {"word": "和马", "code": "hems", "type": "Phrase", "weight": 100},
            {"word": "河马", "code": "hemsuo", "type": "Phrase", "weight": 100},
        ]
        result = await self.delete()
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual([row["code"] for row in result["gapFills"][0]["candidates"]], ["hemsuo"])

    async def test_draft_forward_move_fills_code(self):
        self.http.rows = [
            {"id": 1, "action": "Delete", "word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100},
            {"id": 2, "action": "Create", "word": "河马", "code": "hems", "type": "Phrase", "weight": 100},
        ]
        result = await self.delete()
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)

    async def test_unverifiable_occupancy_refuses_delete(self):
        from tests.helpers import OfflineResponse

        respond = self.http._response

        def failing(method, url, kwargs):
            if url.endswith("/by-code/batch"):
                return OfflineResponse({"success": False, "message": "offline outage"}, 500)
            return respond(method, url, kwargs)

        self.http._response = failing
        result = await self.delete()
        self.assertIs(result.get("success"), False, result)
        self.assertIn("无法核验", result["message"])
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])

    async def test_single_delete_tool_is_gated(self):
        result = await self.tools.keytao_create_phrase("qq", self.actor, "和马", "hems", action="Delete")
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual(self.posted("/pull-requests/batch"), [])

    async def test_submit_refuses_orphan_delete_from_another_client(self):
        audit = {"success": True, "verdict": "manual_review", "autoApprove": False,
                 "summary": "Offline audit", "issues": []}
        self.http.rows = [{"id": 1, "action": "Delete", "word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
        with patch.object(self.tools, "audit_draft_items", AsyncMock(return_value=audit)):
            blocked = await self.tools.keytao_submit_batch("qq", self.actor)
            self.assertIs(blocked.get("gapFillRequired"), True, blocked)
            self.assertTrue(blocked["message"].startswith("删除「和马」后 hems 会变成空码"), blocked["message"])
            self.assertIn("本次未提交", blocked["message"])
            self.assertEqual(self.posted("/submit"), [])
            self.http.rows += [
                {"id": 2, "action": "Delete", "word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100},
                {"id": 3, "action": "Create", "word": "河马", "code": "hems", "type": "Phrase", "weight": 100},
            ]
            self.http.version += 1
            preview = await self.tools.keytao_submit_batch("qq", self.actor)
        self.assertNotIn("gapFillRequired", preview)
        self.assertEqual(len(self.posted("/submit")), 1, preview)

    async def test_chat_delete_explains_and_copied_forward_move_lands_in_one_batch(self):
        from tests.helpers import raw_operation

        await self.bot.deliver(event=None, message="喵喵在。")
        await self.turn("删词 和马", self.bot.last_id, raw=raw_operation(op="delete", operands=["和马"], codes=[]))
        reply = self.replay.last_response
        self.assertEqual(self.http.writes, [], reply)
        self.assertIn("删除「和马」后 hems 会变成空码", reply)
        self.assertIn("本次未删除", reply)
        self.assertIn("删除 河马 hemsu；添加 河马 hems", reply)
        self.assertIn("删词 和马 hems", reply)

        await self.turn("删除 河马 hemsu；添加 河马 hems", self.bot.last_id, raw=raw_operation(
            op="recode", operands=["河马"], codes=["hemsu", "hems"],
        ))
        self.assertIn("重码", self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        self.assertEqual(len(self.http.writes), 1, self.replay.last_response)
        await self.turn("删词 和马 hems", self.bot.last_id, raw=raw_operation(
            op="delete", operands=["和马"], codes=["hems"],
        ))
        self.assertEqual(
            [(row["action"], row["word"], row["code"]) for row in self.http.rows],
            [("Delete", "河马", "hemsu"), ("Create", "河马", "hems"), ("Delete", "和马", "hems")],
            self.replay.last_response,
        )
        self.assertEqual({body["batchId"] for _path, body in self.http.writes}, {self.http.batch_id})


    def prefix_queries(self):
        return [body for method, path, body in self.http.requests if method == "GET" and path == "/api/phrases/by-code"]

    async def test_entry_three_letters_deeper_requires_fill(self):
        self.http.entries = [
            {"word": "呵", "code": "he", "type": "Single", "weight": 100},
            {"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100},
        ]
        result = await self.delete(word="呵", code="he", phrase_type="Single")
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual([row["code"] for row in result["gapFills"][0]["candidates"]], ["hemsu"])
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])

    async def test_long_english_code_requires_fill(self):
        self.http.entries = [
            {"word": "inter", "code": "inter", "type": "English", "weight": 100},
            {"word": "internet", "code": "internet", "type": "English", "weight": 100},
        ]
        result = await self.delete(word="inter", code="inter", phrase_type="English")
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertIn("删除 internet internet；添加 internet inter", result["message"])

    async def assert_fill_goes_to_the_web(self, phrase_type, short, longer):
        self.http.entries = [
            {"word": short, "code": short, "type": phrase_type, "weight": 100},
            {"word": longer, "code": longer, "type": phrase_type, "weight": 100},
        ]
        result = await self.delete(word=short, code=short, phrase_type=phrase_type)
        self.assertIs(result.get("gapFillRequired"), True, result)
        from keytao_bot.plugins.chat_render import _append_batch_url_if_missing

        message = result["message"]
        self.assertIn(f"删除「{short}」后 {short} 会变成空码，而更长编码 {longer} 上还有词条", message)
        self.assertIn(f"请先到网页上给 {short} 安排词条，再删除。", message)
        self.assertTrue(result["batchUrl"].endswith(f"/batch/{self.http.batch_id}"), result)
        self.assertTrue(message.endswith(f"草稿地址：{result['batchUrl']}"), message)
        # The chat reply keeps the sentence whole and the draft link exactly once.
        rendered = _append_batch_url_if_missing(message, result)
        self.assertIn("再删除。", rendered)
        self.assertEqual(rendered.count(result["batchUrl"]), 1, rendered)
        self.assertNotIn("照抄", message)
        self.assertNotIn("；添加", message)
        self.assertNotIn("删词", message)
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])
        self.assertEqual(self.http.writes, [])

    async def test_long_english_code_sends_the_fill_to_the_web(self):
        await self.assert_fill_goes_to_the_web("English", "communication", "communications")

    async def test_semicolon_code_sends_the_fill_to_the_web(self):
        await self.assert_fill_goes_to_the_web("Symbol", ";g", ";gh")

    async def test_stale_prefix_total_below_the_code_itself_refuses_delete(self):
        from tests.helpers import OfflineResponse

        self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
        respond = self.http._response
        # The exact read sees 和马 on hems while a stale prefix read counts nothing under hems.
        self.http._response = lambda method, url, kwargs: (
            OfflineResponse({"phrases": [], "pagination": {"page": 1, "total": 0}})
            if url.split("?")[0].endswith("/api/phrases/by-code") else respond(method, url, kwargs)
        )
        result = await self.delete()
        self.assertIs(result.get("success"), False, result)
        self.assertIn("暂时无法核验", result["message"])
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])

    async def move(self, word, old, new):
        return await self.tools.keytao_batch_add_to_draft("qq", self.actor, [
            {"action": "Delete", "word": word, "code": old, "type": "Phrase"},
            {"action": "Create", "word": word, "code": new, "type": "Phrase"},
        ])

    async def test_move_that_empties_its_old_code_is_refused(self):
        self.http.entries.append({"word": "合马", "code": "hemsuo", "type": "Phrase", "weight": 100})
        self.search.return_value = keytao_review._LookupResults([
            {"title": "河马_百度百科", "url": "https://baike.baidu.com/item/河马", "snippet": "河马是一种动物。"},
        ])
        result = await self.move("河马", "hemsu", "hems")
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])
        self.assertEqual([gap["code"] for gap in result["gapFills"]], ["hemsu"])
        self.assertIn("删除 合马 hemsuo；添加 合马 hemsu", result["message"])
        # Following the refusal repeats the move, not a bare delete that would drop the add.
        self.assertTrue(result["message"].endswith("再照抄：\n删除 河马 hemsu；添加 河马 hems"), result["message"])
        # A moved word is not a delete the user named, so the refusal carries no meaning line.
        self.assertNotIn("释义", result["message"])

    async def test_lengthening_a_words_own_code_needs_the_old_code_filled(self):
        # Owner decision: the recoded word at its new, longer code still leaves the old code to fill.
        self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
        result = await self.move("和马", "hems", "hemsuo")
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual(result["gapFills"][0]["occupiedCodes"], ["hemsuo"])
        self.assertEqual(result["gapFills"][0]["candidates"], [])
        self.assertIn("先给 hems 添加一个词（加到同一份草稿里），\n再照抄：", result["message"])
        self.assertTrue(result["message"].endswith("再照抄：\n删除 和马 hems；添加 和马 hemsuo"), result["message"])
        self.assertNotIn("删除 和马 hemsuo", result["message"])
        self.assertEqual(self.posted("/pull-requests/batch-draft"), [])
        self.assertEqual(self.http.writes, [])

    async def test_lengthening_offers_other_words_but_never_the_recoded_word(self):
        self.http.entries = [
            {"word": "和马", "code": "hems", "type": "Phrase", "weight": 100},
            {"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100},
        ]
        result = await self.move("和马", "hems", "hemsuo")
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual([row["word"] for row in result["gapFills"][0]["candidates"]], ["河马"])
        self.assertIn("删除 河马 hemsu；添加 河马 hems", result["message"])
        self.assertNotIn("删除 和马 hemsuo", result["message"])
        self.assertEqual(self.http.writes, [])

    async def test_lengthening_with_the_old_code_filled_is_allowed(self):
        fill = {"action": "Create", "word": "河马", "code": "hems", "type": "Phrase"}
        for where in ("same batch", "draft"):
            with self.subTest(where):
                self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
                self.http.rows = [{**fill, "id": 1, "weight": 100}] if where == "draft" else []
                result = await self.tools.keytao_batch_add_to_draft("qq", self.actor, [
                    {"action": "Delete", "word": "和马", "code": "hems", "type": "Phrase"},
                    {"action": "Create", "word": "和马", "code": "hemsuo", "type": "Phrase"},
                    *([fill] if where == "same batch" else []),
                ])
                self.assertNotIn("gapFillRequired", result)
                self.assertIs(result.get("requiresConfirmation"), True, result)

    async def test_lengthening_is_allowed_when_the_old_code_keeps_another_word(self):
        self.http.entries = [
            {"word": "和马", "code": "hems", "type": "Phrase", "weight": 100},
            {"word": "和吗", "code": "hems", "type": "Phrase", "weight": 101},
        ]
        result = await self.move("和马", "hems", "hemsuo")
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)

    async def test_move_out_of_a_code_without_longer_entries_is_allowed(self):
        result = await self.move("河马", "hemsu", "hems")
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)

    async def test_only_the_deleted_entry_under_its_prefix_is_allowed(self):
        self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
        result = await self.delete()
        self.assertNotIn("gapFillRequired", result)
        self.assertIs(result.get("requiresConfirmation"), True, result)
        # The prefix total counts hems itself; only the remainder sits on longer codes.
        self.assertEqual(self.prefix_queries(), [{"code": "hems", "page": 1}])

    async def test_failed_prefix_count_refuses_delete(self):
        from tests.helpers import OfflineResponse

        respond = self.http._response
        for name, reply in (
            ("server error", OfflineResponse({"error": "查询失败"}, 500)),
            ("missing total", OfflineResponse({"phrases": [], "pagination": {"page": 1}})),
            ("total below page", OfflineResponse({"phrases": [{"word": "和马", "code": "hems"}],
                                                   "pagination": {"total": 0}})),
        ):
            with self.subTest(name):
                self.http._response = lambda method, url, kwargs, reply=reply: (
                    reply if url.split("?")[0].endswith("/api/phrases/by-code") else respond(method, url, kwargs)
                )
                result = await self.delete()
                self.assertIs(result.get("success"), False, result)
                self.assertIn("暂时无法核验", result["message"])
                self.assertEqual(self.posted("/pull-requests/batch-draft"), [])

    async def test_deleted_word_at_a_longer_code_does_not_hide_a_deeper_entry(self):
        self.http.entries = [
            {"word": "和马", "code": "hems", "type": "Phrase", "weight": 100},
            {"word": "和马", "code": "hemsu", "type": "Phrase", "weight": 100},
            {"word": "河马", "code": "hemsuo", "type": "Phrase", "weight": 100},
        ]
        result = await self.delete()
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual([row["word"] for row in result["gapFills"][0]["candidates"]], ["河马"])

    async def test_draft_only_longer_entry_occupies_but_is_not_offered_to_move(self):
        self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]
        self.http.rows = [{"id": 1, "action": "Create", "word": "禾苗", "code": "hemsa", "type": "Phrase", "weight": 100}]
        result = await self.delete()
        self.assertIs(result.get("gapFillRequired"), True, result)
        self.assertEqual(result["gapFills"][0]["candidates"], [])
        self.assertNotIn("删除 禾苗", result["message"])
        self.assertIn("先给 hems 添加一个词", result["message"])


if __name__ == "__main__":
    unittest.main()
