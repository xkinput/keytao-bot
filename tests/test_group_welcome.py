"""Unit tests for the group welcome notice plugin."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Bot as QQBot, GroupIncreaseNoticeEvent, Message
from nonebot.adapters.telegram import Bot as TelegramBot
from nonebot.adapters.telegram.event import NewChatMemberEvent

try:
    nonebot.get_driver()
except ValueError:
    nonebot.init()

from keytao_bot.plugins import group_welcome


def _make_qq_join_event(
    *,
    group_id: int = 865189947,
    user_id: int = 123456789,
    self_id: int = 3785773770,
    sub_type: str = "approve",
) -> GroupIncreaseNoticeEvent:
    return GroupIncreaseNoticeEvent(
        time=1735000000,
        self_id=self_id,
        post_type="notice",
        notice_type="group_increase",
        sub_type=sub_type,
        user_id=user_id,
        group_id=group_id,
        operator_id=999999,
    )


def _make_qq_bot(self_id: str = "3785773770") -> SimpleNamespace:
    bot = SimpleNamespace(self_id=self_id, send=AsyncMock())
    return bot


class GroupWelcomeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        group_welcome._recent_welcomes.clear()

    def tearDown(self) -> None:
        group_welcome._recent_welcomes.clear()

    async def test_qq_join_sends_at_mention_and_feature_intro_with_qq_url(self) -> None:
        bot = _make_qq_bot()
        event = _make_qq_join_event(group_id=865189947, user_id=739497722)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KEYTAO_GROUP_WELCOME_ENABLED", None)
            os.environ.pop("KEYTAO_GROUP_WELCOME_GROUP_IDS", None)
            await group_welcome.handle_qq_group_welcome(bot, event)  # type: ignore[arg-type]

        bot.send.assert_awaited_once()
        sent_event, sent_msg = bot.send.await_args.args
        self.assertIs(sent_event, event)
        self.assertIsInstance(sent_msg, Message)
        self.assertEqual(sent_msg[0].type, "at")
        self.assertEqual(str(sent_msg[0].data.get("qq")), "739497722")
        plain = sent_msg.extract_plain_text()
        self.assertIn("欢迎进群", plain)
        self.assertIn("喵喵", plain)
        self.assertIn("查词与编码", plain)
        self.assertIn("加词与调码", plain)
        self.assertIn("规则与动态", plain)
        self.assertIn("/bind", plain)
        self.assertIn("https://keytao.rea.ink/profile", plain)
        self.assertNotIn("keytao.vercel.app", plain)

    async def test_qq_join_ignores_self_and_deduplicates_within_ttl(self) -> None:
        bot = _make_qq_bot(self_id="3785773770")
        self_join = _make_qq_join_event(user_id=3785773770, self_id=3785773770)
        await group_welcome.handle_qq_group_welcome(bot, self_join)  # type: ignore[arg-type]
        bot.send.assert_not_awaited()

        join_event = _make_qq_join_event(user_id=222333444)
        with patch.object(group_welcome.time, "monotonic", side_effect=[100.0, 150.0, 250.0]):
            await group_welcome.handle_qq_group_welcome(bot, join_event)  # type: ignore[arg-type]
            await group_welcome.handle_qq_group_welcome(bot, join_event)  # type: ignore[arg-type]
            self.assertEqual(bot.send.await_count, 1)
            await group_welcome.handle_qq_group_welcome(bot, join_event)  # type: ignore[arg-type]
            self.assertEqual(bot.send.await_count, 2)

    async def test_env_flag_and_group_allowlist(self) -> None:
        bot = _make_qq_bot()
        with patch.dict(os.environ, {"KEYTAO_GROUP_WELCOME_ENABLED": "false"}):
            await group_welcome.handle_qq_group_welcome(bot, _make_qq_join_event())  # type: ignore[arg-type]
        bot.send.assert_not_awaited()

        with patch.dict(
            os.environ,
            {
                "KEYTAO_GROUP_WELCOME_ENABLED": "true",
                "KEYTAO_GROUP_WELCOME_GROUP_IDS": "865189947, 99887766",
            },
        ):
            await group_welcome.handle_qq_group_welcome(
                bot, _make_qq_join_event(group_id=111111, user_id=101),  # type: ignore[arg-type]
            )
            bot.send.assert_not_awaited()
            await group_welcome.handle_qq_group_welcome(
                bot, _make_qq_join_event(group_id=865189947, user_id=101),  # type: ignore[arg-type]
            )
            bot.send.assert_awaited_once()

    async def test_qq_send_error_is_swallowed_and_logged(self) -> None:
        bot = _make_qq_bot()
        bot.send.side_effect = RuntimeError("network hiccup")
        await group_welcome.handle_qq_group_welcome(bot, _make_qq_join_event(user_id=555))  # type: ignore[arg-type]
        bot.send.assert_awaited_once()

    async def test_telegram_join_greets_humans_skips_bots_and_uses_tg_url(self) -> None:
        bot = TelegramBot.__new__(TelegramBot)
        bot.self_id = "9000"
        bot.send = AsyncMock()  # type: ignore[method-assign]

        event = NewChatMemberEvent.model_validate({
            "message_id": 42,
            "date": 1735000000,
            "chat": {"id": -10012345, "type": "supergroup", "title": "KeyTao"},
            "from": {"id": 1001, "is_bot": False, "first_name": "Admin"},
            "new_chat_members": [
                {"id": 9000, "is_bot": True, "first_name": "Miaomiao"},
                {"id": 9001, "is_bot": True, "first_name": "OtherBot"},
                {"id": 2002, "is_bot": False, "first_name": "Alice", "username": "alice_kt"},
                {"id": 2003, "is_bot": False, "first_name": "Bob"},
            ],
        })
        await group_welcome.handle_tg_group_welcome(bot, event)
        bot.send.assert_awaited_once()
        sent_event, sent_text = bot.send.await_args.args
        self.assertIs(sent_event, event)
        self.assertIn("@alice_kt、Bob", sent_text)
        self.assertIn("欢迎进群", sent_text)
        self.assertIn("https://keytao.vercel.app/profile", sent_text)
        self.assertNotIn("keytao.rea.ink", sent_text)

        # Duplicate event within TTL is suppressed.
        await group_welcome.handle_tg_group_welcome(bot, event)
        self.assertEqual(bot.send.await_count, 1)

    def test_rules_match_exact_notice_events_only(self) -> None:
        qq_event = _make_qq_join_event()
        self.assertTrue(group_welcome._is_qq_group_increase(qq_event))
        self.assertFalse(group_welcome._is_tg_new_member(qq_event))

        tg_event = NewChatMemberEvent.model_validate({
            "message_id": 1,
            "date": 1735000000,
            "chat": {"id": -1001, "type": "group"},
            "new_chat_members": [{"id": 2, "is_bot": False, "first_name": "U"}],
        })
        self.assertTrue(group_welcome._is_tg_new_member(tg_event))
        self.assertFalse(group_welcome._is_qq_group_increase(tg_event))
        self.assertIsNotNone(QQBot)


if __name__ == "__main__":
    unittest.main()
