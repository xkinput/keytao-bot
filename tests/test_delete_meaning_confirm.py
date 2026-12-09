"""Owner rule: explain what a user-deleted word means and confirm once before deleting it."""

import json
import unittest

from keytao_bot.utils import keytao_review
from tests.test_delete_gap_rule import DeleteGapFixture

MEANING = "和马是日本的姓氏，也指马术运动中的一种和式马具。"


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

    async def test_gap_prompt_carries_meaning_and_copied_delete_is_not_asked_again(self):
        from tests.helpers import raw_operation

        self.http.entries.append({"word": "河马", "code": "hemsu", "type": "Phrase", "weight": 100})
        self.search.return_value = hits()
        reply = await self.chat_delete()
        self.assertIn("删除「和马」后 hems 会变成空码", reply)
        self.assertIn(f"「和马」释义：{MEANING}", reply)
        self.assertEqual(self.http.writes, [], reply)

        await self.turn("删除 河马 hemsu；添加 河马 hems", self.bot.last_id, raw=raw_operation(
            op="recode", operands=["河马"], codes=["hemsu", "hems"],
        ))
        self.assertNotIn("释义", self.replay.last_response)
        await self.turn("确认", self.bot.last_id)
        await self.turn("删词 和马 hems", self.bot.last_id, raw=raw_operation(
            op="delete", operands=["和马"], codes=["hems"],
        ))
        self.assertNotIn("释义", self.replay.last_response)
        self.assertEqual(
            self.written(),
            [("Delete", "河马", "hemsu"), ("Create", "河马", "hems"), ("Delete", "和马", "hems")],
            self.replay.last_response,
        )
        self.assertEqual(self.queries(), ['"和马" 百度百科 OR 维基百科'])


if __name__ == "__main__":
    unittest.main()
