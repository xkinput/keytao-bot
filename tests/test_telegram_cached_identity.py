import os
import types
import unittest
from contextlib import contextmanager
from unittest.mock import AsyncMock, patch

from tests.helpers import harness
from keytao_bot.plugins import account_bind

chat = harness.openai_chat_module
chat_adapters = chat._chat_adapters


class NetworkError(Exception):
    """Stands in for nonebot.adapters.telegram.exception.NetworkError."""


class TelegramBot:
    def __init__(self, self_id="8188806110", username="keytao_bot"):
        self.self_id = self_id
        self.username = username
        self.get_me = AsyncMock(side_effect=NetworkError("HTTP request failed"))


class Segment:
    def __init__(self, type_, text):
        self.type = type_
        self.data = {"text": text}


class TelegramGroupEvent:
    def __init__(self, text, segments=(), reply_from_id=None, tome=False):
        self._text = text
        self._tome = tome
        self.original_message = list(segments) or [Segment("text", text)]
        self.message = self.original_message
        self.reply_to_message = None
        if reply_from_id is not None:
            self.reply_to_message = types.SimpleNamespace(
                from_=types.SimpleNamespace(id=reply_from_id, first_name="bot"),
                original_message=[Segment("text", "earlier reply")],
                message=None,
                text="earlier reply",
                caption=None,
                message_id=1,
            )

    def get_plaintext(self):
        return self._text

    def is_tome(self):
        return self._tome


@contextmanager
def telegram_runtime():
    telegram = types.ModuleType("nonebot.adapters.telegram")
    telegram.Bot = TelegramBot
    telegram_events = types.ModuleType("nonebot.adapters.telegram.event")
    telegram_events.GroupMessageEvent = TelegramGroupEvent
    telegram_events.PrivateMessageEvent = type("TelegramPrivateMessageEvent", (), {})
    qq = types.ModuleType("nonebot.adapters.onebot.v11")
    qq.Bot = type("QQBot", (), {})
    qq_events = types.ModuleType("nonebot.adapters.onebot.v11.event")
    qq_events.GroupMessageEvent = type("QQGroupMessageEvent", (), {})
    qq_events.PrivateMessageEvent = type("QQPrivateMessageEvent", (), {})
    modules = {m.__name__: m for m in (telegram, telegram_events, qq, qq_events)}
    with patch.dict("sys.modules", modules), patch.dict(os.environ, {"KEYTAO_DRAFT_REMINDER": "0"}):
        yield


def addressed_events():
    return {
        "mention": TelegramGroupEvent(
            "@keytao_bot 你好", [Segment("mention", "@keytao_bot"), Segment("text", " 你好")],
        ),
        "reply_to_bot": TelegramGroupEvent("你好", reply_from_id=8188806110),
    }


RULES = {
    "openai_chat.should_handle": chat.should_handle,
    "account_bind.should_handle_bind": account_bind.should_handle_bind,
}


class TelegramRuleCachedIdentityTests(unittest.IsolatedAsyncioTestCase):
    async def test_addressed_group_message_is_handled_when_get_me_fails(self):
        with telegram_runtime():
            for rule_name, rule in RULES.items():
                for kind, event in addressed_events().items():
                    with self.subTest(rule=rule_name, kind=kind):
                        bot = TelegramBot()
                        self.assertTrue(await rule(bot, event))
                        bot.get_me.assert_not_awaited()

    async def test_unaddressed_group_message_is_still_ignored(self):
        events = {
            "plain": TelegramGroupEvent("随便聊聊"),
            "other_mention": TelegramGroupEvent(
                "@other_bot 你好", [Segment("mention", "@other_bot"), Segment("text", " 你好")],
            ),
            "reply_to_human": TelegramGroupEvent("你好", reply_from_id=376956718),
        }
        with telegram_runtime():
            for rule_name, rule in RULES.items():
                for kind, event in events.items():
                    with self.subTest(rule=rule_name, kind=kind):
                        bot = TelegramBot()
                        self.assertFalse(await rule(bot, event))
                        bot.get_me.assert_not_awaited()

    async def test_missing_cached_username_defers_to_adapter_to_me(self):
        with telegram_runtime():
            for rule_name, rule in RULES.items():
                with self.subTest(rule=rule_name):
                    bot = TelegramBot(username=None)
                    self.assertTrue(await rule(bot, TelegramGroupEvent("你好", tome=True)))
                    self.assertFalse(await rule(bot, TelegramGroupEvent("你好", tome=False)))
                    bot.get_me.assert_not_awaited()

    async def test_reply_metadata_marks_reply_to_bot_when_get_me_fails(self):
        with telegram_runtime():
            bot = TelegramBot()
            info = await chat_adapters.extract_reply_reference_info(
                bot, TelegramGroupEvent("你好", reply_from_id=8188806110),
            )
            self.assertTrue(info.is_to_bot)
            info = await chat_adapters.extract_reply_reference_info(
                bot, TelegramGroupEvent("你好", reply_from_id=376956718),
            )
            self.assertFalse(info.is_to_bot)
            bot.get_me.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
