"""
Account binding plugin
Handles /bind command for platform account binding
"""
import re
from typing import Optional

from nonebot import on_command, on_message, get_driver
from nonebot.adapters import Bot, Event
from nonebot.exception import FinishedException
from nonebot.log import logger
from nonebot.rule import Rule

from keytao_bot.utils import http_client
from keytao_bot.utils.http_client import KeytaoApiError
from keytao_bot.utils.pending_confirmation import _BIND_HELP_TEXT, render_remediation_reply

# Configuration is read through the shared HTTP layer at call time, so a value
# changed after startup is picked up and there is no local silent fallback.
driver = get_driver()
config = driver.config

# Debug log
logger.info(f"[account_bind] KEYTAO_API_BASE: {http_client.get_keytao_url()}")
logger.info(f"[account_bind] BOT_API_TOKEN loaded: {bool(http_client.get_bot_token())}")

GROUP_TRIGGER_KEYWORDS = ("键道", "喵喵")

_BIND_COMMAND_RE = re.compile(r"(?<!\S)/?bind(?!\S)", re.IGNORECASE)
_EXPLICIT_SLASH_BIND_RE = re.compile(r"^/bind(?:\s|$)", re.IGNORECASE)
_BIND_KEY_RE = re.compile(r"^[A-Za-z0-9]{6}$")
_LEADING_BIND_PREFIX_RE = re.compile(
    r"^(?:@\S+|键道|喵喵)[\s:：，,]*",
    re.IGNORECASE,
)


def _strip_bind_message_prefixes(message_text: str) -> str:
    text = message_text.strip()
    while text:
        stripped = _LEADING_BIND_PREFIX_RE.sub("", text, count=1).strip()
        if stripped == text:
            break
        text = stripped
    return text


def _extract_bind_key(message_text: str) -> Optional[str]:
    command_text = _strip_bind_message_prefixes(message_text)
    tokens = command_text.split()
    for index, token in enumerate(tokens):
        if not _BIND_COMMAND_RE.fullmatch(token):
            continue
        if index + 1 >= len(tokens):
            return ""
        key = tokens[index + 1]
        if _BIND_KEY_RE.fullmatch(key):
            return key.upper()
        return None
    return None


def _is_bind_command_text(message_text: str) -> bool:
    return _extract_bind_key(message_text) is not None


def _is_explicit_slash_bind(message_text: str) -> bool:
    text = message_text.strip()
    return bool(_EXPLICIT_SLASH_BIND_RE.match(text)) and _is_bind_command_text(text)



# Custom rule for handling /bind only in appropriate contexts
async def should_handle_bind(bot: Bot, event: Event) -> bool:
    """
    Rule to handle /bind command:
    - Private messages: always
    - Group messages: explicit `/bind` works directly without @bot; other forms require mention, reply, or trigger keyword
    """
    try:
        from nonebot.adapters.telegram import Bot as TelegramBot
        from nonebot.adapters.telegram.event import PrivateMessageEvent, GroupMessageEvent
        from nonebot.adapters.onebot.v11 import Bot as QQBot
        from nonebot.adapters.onebot.v11.event import PrivateMessageEvent as QQPrivateMessageEvent, GroupMessageEvent as QQGroupMessageEvent
        
        if isinstance(bot, TelegramBot):
            # Telegram: always in private
            if isinstance(event, PrivateMessageEvent):
                return True
            # Telegram: in group, explicit /bind works without @bot; otherwise check mention/reply/keyword
            elif isinstance(event, GroupMessageEvent):
                message_text = event.get_plaintext().strip()
                if _is_explicit_slash_bind(message_text):
                    logger.info("[account_bind] Telegram group explicit /bind command, will handle without @bot")
                    return True

                # Check if message is a reply to bot
                reply_to_message = getattr(event, 'reply_to_message', None)
                if reply_to_message:
                    bot_info = await bot.get_me()
                    # Check if the replied message is from the bot
                    reply_from = getattr(reply_to_message, 'from_', None)
                    if reply_from and reply_from.id == bot_info.id:
                        logger.info("[account_bind] Message is a reply to bot, will handle")
                        return True
                
                # Check for @mention
                bot_info = await bot.get_me()
                bot_username = bot_info.username
                message_to_check = getattr(event, 'original_message', event.message)
                
                for segment in message_to_check:
                    if segment.type == 'mention':
                        mention_text = segment.data.get('text', '')
                        if mention_text == f"@{bot_username}":
                            logger.info(f"[account_bind] Bot mentioned in group, will handle")
                            return True

                if any(keyword in message_text for keyword in GROUP_TRIGGER_KEYWORDS):
                    logger.info("[account_bind] Group message contains trigger keyword, will handle")
                    return True
                
                logger.debug("[account_bind] Bot not mentioned/replied in group, will not handle")
                return False
            return False
        
        elif isinstance(bot, QQBot):
            if isinstance(event, QQPrivateMessageEvent):
                return True
            if isinstance(event, QQGroupMessageEvent):
                message_text = event.get_plaintext().strip()
                if _is_explicit_slash_bind(message_text):
                    logger.info("[account_bind] QQ group explicit /bind command, will handle without @bot")
                    return True

                from nonebot.rule import to_me

                if await to_me()(bot, event, {}):
                    return True

                if any(keyword in message_text for keyword in GROUP_TRIGGER_KEYWORDS):
                    logger.info("[account_bind] QQ group message contains trigger keyword, will handle")
                    return True

                return False

            # QQ: fallback to default to_me() behavior for other event types
            from nonebot.rule import to_me
            return await to_me()(bot, event, {})
        
        else:
            # Other platforms: use to_me()
            from nonebot.rule import to_me
            return await to_me()(bot, event, {})
            
    except Exception as e:
        logger.error(f"[account_bind] Error in should_handle_bind rule: {e}")
        # Fallback: allow in all cases to avoid breaking the command
        return True


async def should_handle_bind_message(bot: Bot, event: Event) -> bool:
    message_text = event.get_plaintext().strip()
    if not _is_bind_command_text(message_text):
        return False
    return await should_handle_bind(bot, event)


# Bind command with custom rule
bind_cmd = on_command("bind", rule=Rule(should_handle_bind), priority=5, block=True)
bind_message = on_message(rule=Rule(should_handle_bind_message), priority=4, block=True)


@bind_cmd.handle()
async def handle_bind(bot: Bot, event: Event):
    await _handle_bind(bot, event, bind_cmd)


@bind_message.handle()
async def handle_bind_message(bot: Bot, event: Event):
    await _handle_bind(bot, event, bind_message)


async def _handle_bind(bot: Bot, event: Event, matcher):
    """
    Handle bind command
    Usage: /bind AB12CD
    """
    # Log execution info
    logger.info(f"[account_bind] Triggered by bot: {bot.__class__.__name__}, user: {event.get_user_id()}")
    
    # Get platform info
    try:
        from nonebot.adapters.onebot.v11 import Bot as QQBot
        from nonebot.adapters.telegram import Bot as TelegramBot
        
        if isinstance(bot, QQBot):
            platform = "qq"
            platform_id = event.get_user_id()
        elif isinstance(bot, TelegramBot):
            platform = "telegram"
            platform_id = event.get_user_id()
        else:
            await matcher.finish("不支持的平台")
            return
    except Exception as e:
        logger.error(f"Get platform info error: {e}")
        await matcher.finish("获取平台信息失败")
        return

    # Get bind key from message
    message_text = event.get_plaintext().strip()
    key = _extract_bind_key(message_text)
    
    if key is None or not key:
        await matcher.finish(_BIND_HELP_TEXT)
        return

    # Check if the bot token is configured
    if not http_client.get_bot_token():
        logger.error("BOT_API_TOKEN not configured")
        await matcher.finish("❌ 机器人配置错误，请联系管理员")
        return

    # Call verify API
    try:
        response = await http_client.keytao_request(
            "POST",
            "/api/auth/link/verify",
            json_body={
                "key": key,
                "platform": platform,
                "platformId": platform_id
            },
            timeout=10.0,
        )

        if response.status_code == 200:
            data = response.json()
            if data.get("success"):
                user_name = data.get("userName", "")
                nickname = data.get("userNickname") or user_name
                await matcher.finish(
                    f"✅ 绑定成功\n账号：{nickname}"
                )
            else:
                await matcher.finish(
                    f"❌ {data.get('message', '绑定失败')}\n\n{_BIND_HELP_TEXT}"
                )
        else:
            try:
                error_data = response.json()
                message = error_data.get("message", "绑定失败")
            except ValueError:
                message = "绑定失败"
            await matcher.finish(f"❌ {message}\n\n{_BIND_HELP_TEXT}")

    except FinishedException:
        raise  # Let NoneBot handle this, don't catch it
    except KeytaoApiError as error:
        # Redeeming a bind code is a one-shot write, so it is never retried
        # automatically. The request may still have been applied server-side,
        # so tell the user to check rather than to blindly retry with a code
        # that may already be consumed.
        logger.error(f"Bind request failed: {error}")
        await matcher.finish(
            render_remediation_reply(
                "❌ 绑定结果不确定；请在网站核对，必要时重新生成绑定码"
            )
        )
    except Exception as e:
        logger.error(f"Bind error: {e}")
        await matcher.finish(render_remediation_reply(
            "❌ 绑定失败；没有可重试的绑定码"
        ))
