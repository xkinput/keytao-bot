"""
Web API plugin — exposes HTTP endpoints for the Live2D chat frontend and keytao-next.

Routes:
  POST /api/chat          — send a message, get AI reply
  POST /api/keytao/batches/review — run LLM-backed KeyTao batch review
  POST /api/keytao/commonness-order — rank draft editor chains offline
  POST /api/keytao/pronunciation — infer a meaning-backed pronunciation
  POST /api/keytao/releases/notify — broadcast a published KeyTao release to QQ groups
  DELETE /api/chat/history — clear session history

Auth: Bearer token via WEB_API_KEY, plus a signed identity for logged-in users.
"""
import asyncio
import os
from collections import Counter
from typing import Any, Dict, Literal, Optional

from fastapi import Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator
from nonebot import get_driver
from nonebot.log import logger

from . import openai_chat as _openai_chat
from .openai_chat import (
    MAX_HISTORY_MESSAGES,
    _clear_conversation_state,
    conversation_message_locks,
    current_history_generation,
    current_memory_context,
    current_memory_generation,
    draft_actor_message_locks,
    handle_web_chat_turn,
    history_store,
    memory_store,
)
from ..harness.conversation import ConversationAddress
from ..utils import group_notify
from ..utils import keytao_batch_review as batch_review
from ..utils.github_sync_notification import build_manual_release_notification
from ..utils.keytao_batch_review import review_keytao_batch_with_llm
from ..utils.keytao_review import (
    SEMANTIC_PRONUNCIATION_GATE,
    infer_semantic_pronunciation,
    rank_code_chain_by_commonness,
)
from ..utils.memory_store import ChatMemoryContext
from ..utils.observability import (
    begin_turn_metrics,
    emit_turn_metrics,
    end_turn_metrics,
    mark_turn_outcome,
    record_history_messages,
    turn_metrics_emitted,
)
from ..utils.web_identity import (
    WebIdentityConfigError,
    WebIdentityVerificationError,
    verify_web_user_identity,
)
from ..utils.web_request_limits import RequestBodyLimitMiddleware

driver = get_driver()
config = driver.config
WEB_API_KEY: str = getattr(config, "web_api_key", None) or os.getenv("WEB_API_KEY", "")
WEB_IDENTITY_KEY: str = (
    getattr(config, "bot_identity_secret", None)
    or os.getenv("BOT_IDENTITY_SECRET", "")
)
WEB_CORS_ORIGINS: list[str] = (
    getattr(config, "web_cors_origins", None)
    or ["http://localhost:3000", "http://localhost:3001"]
)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8000)
    session_id: str = Field(min_length=1, max_length=128)
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


class HistoryClearRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


class KeyTaoBatchReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch: Dict[str, Any]
    local_review: Optional[Dict[str, Any]] = None
    focus_pr_id: Optional[int] = None
    target_pr_ids: Optional[list[StrictInt]] = None
    deadline_ms: Optional[int] = Field(default=None, strict=True, ge=10_000, le=290_000)


class CommonnessOrderEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    word: str = Field(min_length=1, max_length=30)
    weight: int | None
    source: Literal["current", "draft"]
    prId: int | None = None

    @field_validator("word")
    @classmethod
    def check_word(cls, word: str) -> str:
        if not word.strip() or word.splitlines() != [word]:
            raise ValueError("word must be non-empty and single-line")
        return word

    @field_validator("prId")
    @classmethod
    def check_pr_id(cls, pr_id: int | None) -> int:
        if pr_id is None:
            raise ValueError("prId must be an integer when provided")
        return pr_id


class CommonnessOrderChain(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: str = Field(max_length=16)
    type: str = Field(max_length=16)
    # shortcut: Cap chains at eight entries while pairwise ranking is O(n²).
    entries: list[CommonnessOrderEntry] = Field(min_length=2, max_length=8)


class CommonnessOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    chains: list[CommonnessOrderChain] = Field(min_length=1, max_length=20)


async def _build_commonness_order(raw_body: bytes) -> dict:
    try:
        request = CommonnessOrderRequest.model_validate_json(raw_body)
    except ValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=error.errors(include_url=False, include_context=False, include_input=False),
        ) from error

    distinct_words = dict.fromkeys(entry.word for chain in request.chains for entry in chain.entries)
    if len(distinct_words) > 120:
        raise HTTPException(status_code=400, detail="At most 120 distinct words are allowed")

    words = {}
    failed_words = set()
    for word in distinct_words:
        try:
            lines = batch_review.item_commonness(word)
            if lines:
                words[word] = lines
        except Exception as error:
            failed_words.add(word)
            logger.warning("web_api: commonness line lookup failed ({})", type(error).__name__)

    chains = []
    for index, chain in enumerate(request.chains, 1):
        entries = [
            {**entry.model_dump(exclude_unset=True), "code": chain.code, "type": chain.type}
            for entry in chain.entries
        ]
        current_words = [entry["word"] for entry in sorted(entries, key=lambda entry: (
            entry["weight"] is None, entry["weight"], entry["word"],
        ))]
        status, ordered_words, evidence = "ask", current_words, []
        if failed_words.isdisjoint(current_words):
            try:
                ranking = await rank_code_chain_by_commonness(entries, offline_only=True)
                evidence = ranking.get("evidenceLines", [])
                if ranking["status"] == "already_ordered":
                    status = "keep"
                elif ranking["status"] == "reorder":
                    proposed_words = [entry["word"] for entry in ranking["proposedOrder"]]
                    if Counter(proposed_words) == Counter(current_words):
                        status = "keep" if proposed_words == current_words else "reorder"
                        ordered_words = proposed_words
            except Exception as error:
                evidence = []
                logger.warning("web_api: commonness ranking failed for chain {} ({})",
                               index, type(error).__name__)
        chains.append({
            "code": chain.code, "type": chain.type, "status": status,
            "orderedWords": ordered_words, "evidence": evidence,
        })
    return {"success": True, "chains": chains, "words": words}


class KeyTaoPronunciationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    word: str = Field(
        min_length=1,
        max_length=12,
        pattern=r"^[\u3400-\u9fff]+$",
    )


class KeyTaoReleaseNotifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tagName: str = Field(
        min_length=2,
        max_length=64,
        pattern=r"^v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$",
    )
    previousTag: Optional[str] = Field(default=None, max_length=64)
    releaseUrl: Optional[str] = Field(default=None, max_length=300)
    message: Optional[str] = Field(default=None, max_length=500)
    commits: list[str] = Field(default_factory=list, max_length=30)
    contributors: list[str] = Field(default_factory=list, max_length=50)
    operator: Optional[str] = Field(default=None, max_length=80)
    source: Literal["manual_tag", "auto_sync"] = "manual_tag"

    @field_validator("releaseUrl")
    @classmethod
    def check_release_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not cleaned.startswith("https://github.com/xkinput/KeyTao/releases/"):
            raise ValueError("releaseUrl must point to xkinput/KeyTao GitHub Releases")
        return cleaned


def _notify_group_ids_from_config() -> list[str]:
    raw = (
        getattr(config, "keytao_sync_notify_group_ids", None)
        or getattr(config, "KEYTAO_SYNC_NOTIFY_GROUP_IDS", None)
        or os.getenv("KEYTAO_SYNC_NOTIFY_GROUP_IDS", "")
    )
    return group_notify.parse_group_ids(raw)


def _delivery_claims_var():
    claims_var = getattr(_openai_chat, "current_draft_delivery_claims", None)
    if claims_var is None:
        from .chat_commands import current_draft_delivery_claims as claims_var
    return claims_var


def _check_auth(authorization: Optional[str]) -> None:
    if not WEB_API_KEY:
        raise HTTPException(status_code=503, detail="Web API authentication is not configured")
    if authorization != f"Bearer {WEB_API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _check_web_user_identity(
    user_id: Optional[str],
    *,
    header_user_id: Optional[str],
    timestamp: Optional[str],
    nonce: Optional[str],
    signature: Optional[str],
    method: str,
    path: str,
    raw_body: bytes,
) -> Optional[str]:
    try:
        return verify_web_user_identity(
            WEB_IDENTITY_KEY,
            body_user_id=user_id,
            header_user_id=header_user_id,
            timestamp=timestamp,
            nonce=nonce,
            signature=signature,
            method=method,
            path=path,
            raw_body=raw_body,
        )
    except WebIdentityConfigError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except WebIdentityVerificationError as error:
        raise HTTPException(status_code=401, detail=str(error)) from error


# Middleware and routes must be registered at import time, before the app starts.
try:
    from nonebot import get_app
    _app = get_app()

    _app.add_middleware(
        CORSMiddleware,
        allow_origins=WEB_CORS_ORIGINS,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Web-User-Id",
            "X-Web-User-Ts",
            "X-Web-User-Nonce",
            "X-Web-User-Sig",
        ],
    )
    _app.add_middleware(RequestBodyLimitMiddleware)

    @_app.post("/api/chat")
    async def chat(
        request: ChatRequest,
        http_request: Request,
        authorization: Optional[str] = Header(None),
        x_web_user_id: Optional[str] = Header(None),
        x_web_user_ts: Optional[str] = Header(None),
        x_web_user_nonce: Optional[str] = Header(None),
        x_web_user_sig: Optional[str] = Header(None),
    ) -> dict:
        _check_auth(authorization)
        raw_body = await http_request.body()
        verified_user_id = _check_web_user_identity(
            request.user_id,
            header_user_id=x_web_user_id,
            timestamp=x_web_user_ts,
            nonce=x_web_user_nonce,
            signature=x_web_user_sig,
            method="POST",
            path="/api/chat",
            raw_body=raw_body,
        )

        # Logged-in users identified by keytao user ID; anonymous by session UUID
        if verified_user_id:
            platform = "web"
            user_key = verified_user_id
        else:
            platform = "web-anon"
            user_key = request.session_id

        conv_key = ConversationAddress.private(platform, user_key)
        memory_context = ChatMemoryContext(
            platform=platform,
            user_id=user_key,
            space_type="private",
            space_id=user_key,
            speaker_name=user_key,
        )
        metrics_token = begin_turn_metrics(platform, "private")
        try:
            async with (
                conversation_message_locks.lock(conv_key),
                draft_actor_message_locks.lock(conv_key),
            ):
                history_token = current_history_generation.set(
                    history_store.capture_generation(conv_key)
                )
                memory_token = current_memory_generation.set(
                    memory_store.capture_generation(memory_context)
                )
                delivery_claims_var = _delivery_claims_var()
                delivery_token = delivery_claims_var.set([])
                memory_context_token = current_memory_context.set(memory_context)
                try:
                    history = history_store.get_history(
                        conv_key,
                        limit=MAX_HISTORY_MESSAGES,
                    )
                    record_history_messages(len(history))
                    final_reply = await handle_web_chat_turn(request.message, memory_context, history)
                finally:
                    current_memory_context.reset(memory_context_token)
                    delivery_claims_var.reset(delivery_token)
                    current_history_generation.reset(history_token)
                    current_memory_generation.reset(memory_token)
            emit_turn_metrics(logger)
            return {"reply": final_reply}
        except BaseException:
            if not turn_metrics_emitted():
                mark_turn_outcome("error")
                emit_turn_metrics(logger)
            raise
        finally:
            end_turn_metrics(metrics_token)

    @_app.post("/api/keytao/batches/review")
    async def keytao_batch_review(
        http_request: Request,
        request: KeyTaoBatchReviewRequest,
        authorization: Optional[str] = Header(None),
        review_output: Optional[str] = Header(None, alias="X-KeyTao-Review-Output"),
    ) -> dict:
        _check_auth(authorization)
        if request.target_pr_ids is not None:
            if not request.target_pr_ids:
                raise HTTPException(status_code=422, detail="target_pr_ids 不能为空")
            batch_ids = {item["id"] for item in batch_review._extract_items(request.batch)}
            unknown_ids = sorted(set(request.target_pr_ids) - batch_ids)
            if unknown_ids:
                raise HTTPException(status_code=422, detail=f"target_pr_ids 包含不属于该批次的 ID：{unknown_ids}")
        items_only = review_output == "items"
        result = await review_keytao_batch_with_llm(
            batch=request.batch,
            local_review=request.local_review,
            focus_pr_id=request.focus_pr_id,
            items_only=items_only,
            deadline_ms=request.deadline_ms or (280_000 if items_only else 170_000),
            is_disconnected=http_request.is_disconnected,
            **({"target_pr_ids": request.target_pr_ids} if request.target_pr_ids is not None else {}),
        )
        if not result.get("success"):
            raise HTTPException(status_code=502, detail=result.get("message") or "喵喵复审失败")
        return result

    @_app.post("/api/keytao/commonness-order")
    async def keytao_commonness_order(
        http_request: Request,
        authorization: Optional[str] = Header(None),
    ) -> dict:
        _check_auth(authorization)
        raw_body = await http_request.body()
        return await asyncio.to_thread(lambda: asyncio.run(_build_commonness_order(raw_body)))

    @_app.post("/api/keytao/pronunciation")
    async def keytao_pronunciation(
        request: KeyTaoPronunciationRequest,
        authorization: Optional[str] = Header(None),
        x_keytao_requester: Optional[str] = Header(None),
    ) -> dict:
        _check_auth(authorization)
        requester = (x_keytao_requester or "anonymous").strip()
        if not requester or len(requester) > 128 or not all(
            char.isalnum() or char in "-_.:" for char in requester
        ):
            raise HTTPException(status_code=400, detail="Invalid requester identity")

        decision = SEMANTIC_PRONUNCIATION_GATE.try_acquire(requester)
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail="Semantic pronunciation capacity exceeded",
                headers={"Retry-After": str(decision.retry_after_seconds)},
            )
        try:
            return await infer_semantic_pronunciation(request.word)
        finally:
            SEMANTIC_PRONUNCIATION_GATE.release()

    @_app.post("/api/keytao/releases/notify")
    async def keytao_release_notify(
        request: KeyTaoReleaseNotifyRequest,
        authorization: Optional[str] = Header(None),
    ) -> dict:
        _check_auth(authorization)
        group_ids = _notify_group_ids_from_config()
        if not group_ids:
            logger.warning("[release_notify] KEYTAO_SYNC_NOTIFY_GROUP_IDS is empty, skip group notification")
            return {
                "success": False,
                "skipped": True,
                "reason": "未配置通知群（KEYTAO_SYNC_NOTIFY_GROUP_IDS 为空）",
                "tagName": request.tagName,
                "sent": [],
                "failed": [],
                "chunks": 0,
            }

        text = build_manual_release_notification(request.model_dump(exclude_none=True))
        result = await group_notify.send_group_notification(
            text,
            group_ids,
            log_prefix="[release_notify]",
        )
        sent = result.get("sent", [])
        failed = result.get("failed", [])
        chunks = result.get("chunks", 0)
        if not sent:
            raise HTTPException(
                status_code=503,
                detail="QQ 机器人未连接或群消息发送失败",
            )
        return {
            "success": True,
            "skipped": False,
            "tagName": request.tagName,
            "sent": sent,
            "failed": failed,
            "chunks": chunks,
        }

    @_app.delete("/api/chat/history")
    async def clear_history(
        request: HistoryClearRequest,
        http_request: Request,
        authorization: Optional[str] = Header(None),
        x_web_user_id: Optional[str] = Header(None),
        x_web_user_ts: Optional[str] = Header(None),
        x_web_user_nonce: Optional[str] = Header(None),
        x_web_user_sig: Optional[str] = Header(None),
    ) -> dict:
        _check_auth(authorization)
        raw_body = await http_request.body()
        verified_user_id = _check_web_user_identity(
            request.user_id,
            header_user_id=x_web_user_id,
            timestamp=x_web_user_ts,
            nonce=x_web_user_nonce,
            signature=x_web_user_sig,
            method="DELETE",
            path="/api/chat/history",
            raw_body=raw_body,
        )

        platform = "web" if verified_user_id else "web-anon"
        user_key = verified_user_id if verified_user_id else request.session_id

        conv_key = ConversationAddress.private(platform, user_key)
        memory_context = ChatMemoryContext(
            platform=platform,
            user_id=user_key,
            space_type="private",
            space_id=user_key,
            speaker_name=user_key,
        )
        async with (
            conversation_message_locks.lock(conv_key),
            draft_actor_message_locks.lock(conv_key),
        ):
            deleted = history_store.count_history_rows(conv_key)
            await _clear_conversation_state(conv_key, memory_context)
        logger.info(f"web_api: cleared {deleted} messages for {platform}/{user_key[:8]}…")
        return {"success": True, "deleted": deleted}

    logger.info(
        f"web_api: routes registered  POST /api/chat  POST /api/keytao/batches/review  "
        f"POST /api/keytao/commonness-order  POST /api/keytao/pronunciation  "
        f"POST /api/keytao/releases/notify  DELETE /api/chat/history  "
        f"(auth={'enabled' if WEB_API_KEY else 'disabled'})"
    )

except Exception as e:
    logger.error(f"web_api: failed to register routes: {e}")
