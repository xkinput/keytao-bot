"""Owner rule: explain what a user-deleted word means and confirm once before deleting it."""

import json
import unittest
from unittest.mock import AsyncMock, patch

from keytao_bot.utils import keytao_review
from tests.test_delete_gap_rule import DeleteGapFixture

MEANING = "和马是日本的姓氏，也指马术运动中的一种和式马具。"
# Captured at load time: an earlier suite can leave this reader patched to return no occupants.
REAL_LOOKUP_CODES = keytao_review.lookup_codes


def hits(word="和马"):
    return keytao_review._LookupResults([
        {"title": f"{word}_百度百科", "url": f"https://baike.baidu.com/item/{word}", "snippet": MEANING},
    ])


class DeleteMeaningConfirmTests(DeleteGapFixture):
    def setUp(self):
        super().setUp()
        self.http.entries = [{"word": "和马", "code": "hems", "type": "Phrase", "weight": 100}]

    async def chat_delete(self):
        from tests.helpers import raw_operation

        await self.bot.deliver(event=None, message="喵喵在。")
        await self.turn("删词 和马", self.bot.last_id, raw=raw_operation(op="delete", operands=["和马"], codes=[]))
        return self.replay.last_response

    def written(self):
        return [(row["action"], row["word"], row["code"]) for row in self.http.rows]

    def queries(self):
        return [call.args[0] for call in self.search.await_args_list]

    async def test_found_meaning_asks_once_and_confirm_writes(self):
        self.search.return_value = hits()
        reply = await self.chat_delete()
        self.assertEqual(self.http.writes, [], reply)
        self.assertIn(f"「和马」释义：{MEANING}", reply)
        self.assertIn("回复「确认」", reply)
        record = self.replay.store.get_record(self.replay.author)
        self.assertTrue(record.origin_prompt_digest)
        self.assertIn(MEANING, json.dumps(record.state.args["_pending_display"], ensure_ascii=False))
        await self.turn("确认", self.bot.last_id)
        self.assertEqual(self.written(), [("Delete", "和马", "hems")], self.replay.last_response)
        self.assertEqual(self.queries(), ['"和马" 百度百科 OR 维基百科'])

    async def test_found_meaning_cancel_writes_nothing(self):
        self.search.return_value = hits()
        await self.chat_delete()
        await self.turn("取消", self.bot.last_id)
        self.assertEqual(self.http.writes, [], self.replay.last_response)
        self.assertIsNone(self.replay.store.get_record(self.replay.author))

    async def test_missing_meaning_writes_without_prompt(self):
        reply = await self.chat_delete()
        self.assertEqual(self.queries(), ['"和马" 百度百科 OR 维基百科'])
        self.assertEqual(self.written(), [("Delete", "和马", "hems")], reply)
        self.assertNotIn("释义", reply)

    async def test_lookup_failure_asks_for_confirmation(self):
        self.search.return_value = keytao_review._LookupResults([], lookup_status="timed_out")
        reply = await self.chat_delete()
        self.assertEqual(self.http.writes, [], reply)
        self.assertIn("「和马」释义查询失败", reply)
        self.assertIn("回复「确认」", reply)

    async def test_partial_engine_failure_without_a_hit_holds_the_delete(self):
        self.search.return_value = keytao_review._LookupResults(
            [{"title": "和马 - 某论坛", "url": "https://bbs.example.com/1", "snippet": "无关内容"}],
            lookup_status="timed_out",
        )
        result = await self.delete()
        self.assertEqual([w["warningType"] for w in result["warnings"]], ["delete_meaning"], result)
        self.assertIn("释义查询失败", result["warnings"][0]["message"])

    async def test_redirect_link_with_encyclopedia_title_counts_as_found(self):
        self.search.return_value = keytao_review._LookupResults([
            {"title": "和马_百度百科", "url": "https://www.bing.com/ck/a?u=a1aHR0cHM", "snippet": MEANING},
        ])
        result = await self.delete()
        self.assertEqual(result["warnings"][0]["message"], f"「和马」释义：{MEANING}", result)

    async def test_lookup_exception_holds_the_delete(self):
        self.search.side_effect = RuntimeError("search breaker open")
        result = await self.delete()
        warning, = result["warnings"]
        self.assertEqual(warning["warningType"], "delete_meaning")
        self.assertIn("释义查询失败", warning["message"])

    async def test_compound_delete_asks_only_about_the_removed_word(self):
        self.search.side_effect = lambda query, max_results=5: (
            hits() if query.startswith('"和马"') else keytao_review._LookupResults([])
        )
        self.http.entries.append({"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100})
        for items in (
            # delete old + add new at the same code
            [{"action": "Delete", "word": "和马", "code": "hems", "type": "Phrase"},
             {"action": "Create", "word": "河码", "code": "hems", "type": "Phrase"}],
            # delete old + move a longer entry forward
            [{"action": "Delete", "word": "和马", "code": "hems", "type": "Phrase"},
             {"action": "Delete", "word": "河马", "code": "hemsu", "type": "Phrase"},
             {"action": "Create", "word": "河马", "code": "hems", "type": "Phrase"}],
        ):
            with self.subTest(items=items):
                self.search.reset_mock()
                result = await self.tools.keytao_batch_add_to_draft("qq", self.actor, items)
                meanings = [w for w in result.get("warnings", []) if w["warningType"] == "delete_meaning"]
                self.assertEqual([w["item"]["word"] for w in meanings], ["和马"], result)
                self.assertEqual(self.queries(), ['"和马" 百度百科 OR 维基百科'])
        self.assertEqual(self.http.writes, [])

    async def test_gap_prompt_explains_and_the_copied_delete_still_asks_once(self):
        from tests.helpers import raw_operation

        self.http.entries.append({"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100})
        self.search.return_value = hits()
        reply = await self.chat_delete()
        self.assertIn("删除「和马」后 hems 会变成空码", reply)
        self.assertIn(f"「和马」释义：{MEANING}", reply)
        self.assertNotIn("回复「确认」", reply)
        self.assertEqual(self.http.writes, [], reply)

        await self.turn("删除 河马 hemsu；添加 河马 hems", self.bot.last_id, raw=raw_operation(
            op="recode", operands=["河马"], codes=["hemsu", "hems"],
        ))
        self.assertNotIn("释义", self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        # The refusal was not the confirmation, so the copied delete gets the one meaning card.
        await self.turn("删词 和马 hems", self.bot.last_id, raw=raw_operation(
            op="delete", operands=["和马"], codes=["hems"],
        ))
        self.assertIn(f"「和马」释义：{MEANING}", self.replay.last_response)
        self.assertEqual(self.written(), [("Delete", "河马", "hemsu"), ("Create", "河马", "hems")],
                         self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        self.assertEqual(
            self.written(),
            [("Delete", "河马", "hemsu"), ("Create", "河马", "hems"), ("Delete", "和马", "hems")],
            self.replay.last_response,
        )

    async def test_filling_the_gap_with_another_word_in_one_batch_still_asks(self):
        from tests.helpers import raw_operation

        self.http.entries.append({"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100})
        self.search.return_value = hits()
        self.assertIn("会变成空码", await self.chat_delete())
        await self.turn("用和吗替换 hems 的和马", self.bot.last_id, raw=raw_operation(
            op="move", operands=["和马", "和吗"], codes=["hems"], relation="replace", refers_to_pending=False,
        ))
        self.assertIn(f"「和马」释义：{MEANING}", self.replay.last_response)
        self.assertNotIn("会变成空码", self.replay.last_response)
        self.assertIn("回复「确认」", self.replay.last_response)
        self.assertEqual(self.http.writes, [], self.replay.last_response)

    async def test_snippet_the_reply_guard_rejects_falls_back_to_a_plain_note(self):
        self.search.return_value = keytao_review._LookupResults([{
            "title": "和马_百度百科", "url": "https://baike.baidu.com/item/和马",
            "snippet": "和马是一种网络安全系统，不符合规则的流量会被拦截。",
        }])
        reply = await self.chat_delete()
        self.assertIn("「和马」在百科中有词条", reply)
        self.assertNotIn("拦截", reply)
        await self.turn("确认", self.bot.last_id)
        self.assertEqual(self.written(), [("Delete", "和马", "hems")], self.replay.last_response)

    async def test_title_match_ignores_case_spacing_and_inner_hyphens(self):
        for word, title in (
            ("e-mail", "e-mail_百度百科"),
            ("New York", "New York_百度百科"),
            ("hello", "Hello - 维基百科，自由的百科全书"),
            ("和马", "和马（日本姓氏）_百度百科"),
        ):
            with self.subTest(word):
                self.search.return_value = keytao_review._LookupResults([
                    {"title": title, "url": "https://example.com/x", "snippet": "一个有意义的词。"},
                ])
                self.assertEqual(await self.tools._lookup_delete_meaning(word), ("found", "一个有意义的词。"))


class BotResolvedDeleteMeaningTests(unittest.IsolatedAsyncioTestCase):
    """Only words the user named are asked about; occupants the bot resolved by code are not."""

    from tests.helpers import (
        B19PartialReplyBindingTests_matcher_send as matcher_send,
        B19PartialReplyBindingTests_matcher_finish as matcher_finish,
        B19PartialReplyBindingTests_turn as turn,
        B19PartialReplyBindingTests_created as created,
        B24DisplaceTests_seed as seed,
        B24DisplaceTests_finish_shift as finish_shift,
        B24DisplaceTests_tearDown as tearDown,
    )

    def setUp(self):
        from tests.helpers import B24DisplaceTests_setUp, TOOLS

        from tests.helpers import OfflineResponse, urlsplit

        keytao_review._clear_review_caches()
        self.enterContext(patch.object(keytao_review, "lookup_codes", REAL_LOOKUP_CODES))
        B24DisplaceTests_setUp(self)
        respond = self.http._response
        self.http._response = lambda method, url, kwargs: (
            OfflineResponse({"success": False}, 404) if urlsplit(url).path == "/api/bot/evidence/fetch"
            else respond(method, url, kwargs)
        )
        # Every deleted word has a meaning, so only the origin rule can skip the confirmation.
        # Word review keeps the shared empty search, so candidate ordering stays as in B24.
        self.enterContext(patch.object(TOOLS, "_lookup_delete_meaning", AsyncMock(
            side_effect=lambda word: ("found", f"{word}是一个词。"),
        ), create=True))

    async def test_code_target_replacement_does_not_ask_about_the_resolved_occupant(self):
        from tests.helpers import b24_displace_CODES, b24_displace_WORD, raw_operation

        await self.seed()
        self.replay.store.delete(self.replay.author)
        await self.turn("顶替 hzhr为豪横", self.original_id, raw=raw_operation(
            op="move", operands=[b24_displace_WORD], codes=[b24_displace_CODES[0]],
            relation="replace", refers_to_pending=False,
        ))
        self.assertEqual(len(self.http.writes), 1, self.replay.last_response)
        self.assertNotIn("释义", self.replay.last_response)

    async def test_named_delete_of_the_same_word_still_asks_first(self):
        from tests.helpers import b24_displace_CODES, b24_displace_OCCUPANT, raw_operation

        await self.seed()
        self.replay.store.delete(self.replay.author)
        await self.turn("删词 毫亨", self.bot.last_id, raw=raw_operation(
            op="delete", operands=[b24_displace_OCCUPANT], codes=[],
        ))
        self.assertEqual(self.http.writes, [], self.replay.last_response)
        self.assertIn("「毫亨」释义：毫亨是一个词。", self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        self.assertEqual(
            [(row["action"], row["word"], row["code"]) for row in self.http.rows],
            [("Delete", b24_displace_OCCUPANT, b24_displace_CODES[0])],
            self.replay.last_response,
        )

    async def test_occupant_the_user_typed_is_still_asked_about(self):
        from tests.helpers import b24_displace_CODES, b24_displace_WORD, raw_operation

        await self.seed()
        self.replay.store.delete(self.replay.author)
        # The parser keeps only the new word, but the user wrote the occupant out.
        await self.turn("用豪横顶替 hzhr 的毫亨", self.original_id, raw=raw_operation(
            op="move", operands=[b24_displace_WORD], codes=[b24_displace_CODES[0]],
            relation="replace", refers_to_pending=False,
        ))
        self.assertEqual(self.http.writes, [], self.replay.last_response)
        self.assertIn("「毫亨」释义：毫亨是一个词。", self.replay.last_response)

    async def test_shift_does_not_ask_about_the_moved_occupant(self):
        await self.seed()
        await self.finish_shift("1 顺延")
        self.assertNotIn("释义", self.replay.last_response)


if __name__ == "__main__":
    unittest.main()
