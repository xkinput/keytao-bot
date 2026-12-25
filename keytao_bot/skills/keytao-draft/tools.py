"""
Keytao Create Skill Tools
键道创建词条工具实现
"""
import asyncio
import copy
import difflib
import hashlib
import json
import re
import secrets
import threading
import time
import unicodedata
from urllib.parse import quote, urlparse
import httpx
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
from nonebot.log import logger

from keytao_bot.utils import http_client, keytao_review, review_flags
from keytao_bot.utils.http_client import KeytaoApiError
from keytao_bot.utils.keytao_encoding import (
    build_alternate_pronunciation_codes,
    build_phrase_pronunciation_codes,
    normalize_contextual_phrase_encoding,
)
from keytao_bot.utils.delete_origin import bot_resolved_deletes
from keytao_bot.utils.draft_mutation_store import (
    get_default_draft_mutation_claim_store,
)
from keytao_bot.utils.keytao_review import (
    ReviewHttpConfig,
    audit_draft_items,
    build_review_note,
    can_llm_override_audit_issues,
    fetch_keytao_encode,
    manual_preaudit_issue_for_item,
    prepare_reviewed_word,
    rank_code_chain_by_commonness,
)
from keytao_bot.utils.pending_confirmation import (
    _BIND_HELP_TEXT,
    render_remediation_reply,
    trusted_pending_word_items,
)


ACTION_LABELS = {
    "Create": "新增",
    "Change": "修改",
    "Delete": "删除",
}

TYPE_LABELS = {
    "Single": "单字",
    "Phrase": "词组",
    "Supplement": "补充词条",
    "Symbol": "符号",
    "Link": "链接",
    "CSS": "声笔笔",
    "CSSSingle": "声笔笔单字",
    "English": "英文",
}
VALID_PHRASE_TYPES = frozenset(TYPE_LABELS)
PHRASE_TYPE_BASE_WEIGHTS = {
    "Single": 10,
    "Phrase": 100,
    "Supplement": 100,
    "Symbol": 10,
    "Link": 10000,
    "CSS": 100,
    "CSSSingle": 10,
    "English": 100,
}


def _draft_tool_failure(
    reason: str,
    *,
    command: str = "",
    error: Optional[Exception] = None,
    log_context: str = "draft_tool",
) -> str:
    """Render stable user copy while keeping exception details in logs only."""
    if error is not None:
        logger.error(
            f"[{log_context}] {type(error).__name__}: {error}"
        )
    return render_remediation_reply(reason, command=command)


class _SubmitAuditTicketStore:
    """Bounded single-use audit snapshots for exact submit confirmations."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 7200.0,
        max_entries: int = 4096,
        max_entry_bytes: int = 1024 * 1024,
        max_total_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._max_entries = max(1, int(max_entries))
        self._max_entry_bytes = max(1024, int(max_entry_bytes))
        self._max_total_bytes = max(
            self._max_entry_bytes,
            int(max_total_bytes),
        )
        self._entries: OrderedDict[
            tuple[str, str, str, int, str],
            tuple[float, Dict, int, str, str],
        ] = OrderedDict()
        self._total_bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _key(
        platform: str,
        platform_id: str,
        batch_id: str,
        content_version: int,
        audit_digest: str,
    ) -> tuple[str, str, str, int, str]:
        return (
            str(platform),
            str(platform_id),
            str(batch_id),
            int(content_version),
            str(audit_digest).lower(),
        )

    def _purge_expired(self, now: float) -> None:
        expired_keys = [
            key
            for key, (expires_at, _review, _size_bytes, _state, _generation)
            in self._entries.items()
            if expires_at <= now
        ]
        for key in expired_keys:
            self._pop_key(key)

    def _pop_key(
        self,
        key: tuple[str, str, str, int, str],
    ) -> Optional[tuple[float, Dict, int, str, str]]:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_bytes -= entry[2]
        return entry

    def put(
        self,
        platform: str,
        platform_id: str,
        batch_id: str,
        content_version: int,
        audit_digest: str,
        auto_review: Dict,
    ) -> bool:
        try:
            size_bytes = len(
                json.dumps(
                    auto_review,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
        except (TypeError, ValueError):
            return False
        if size_bytes > self._max_entry_bytes:
            return False
        key = self._key(
            platform,
            platform_id,
            batch_id,
            content_version,
            audit_digest,
        )
        with self._lock:
            now = time.monotonic()
            self._purge_expired(now)
            existing = self._entries.get(key)
            if existing is not None and existing[3] == "active":
                return False
            # A fresh server preview may replace a ready ticket or a request
            # whose result was explicitly marked uncertain. It must never
            # unlock a second confirmation while the first POST is in flight.
            self._pop_key(key)
            self._entries[key] = (
                now + self._ttl_seconds,
                copy.deepcopy(auto_review),
                size_bytes,
                "ready",
                secrets.token_hex(16),
            )
            self._total_bytes += size_bytes
            self._entries.move_to_end(key)
            stored = True
            while (
                len(self._entries) > self._max_entries
                or self._total_bytes > self._max_total_bytes
            ):
                evicted_key = next(
                    (
                        candidate_key
                        for candidate_key, candidate in self._entries.items()
                        if candidate[3] != "active"
                    ),
                    None,
                )
                if evicted_key is None:
                    stored = False
                    break
                self._pop_key(evicted_key)
                if evicted_key == key:
                    stored = False
                    break
        return stored

    def claim(
        self,
        platform: str,
        platform_id: str,
        batch_id: str,
        content_version: int,
        audit_digest: str,
    ) -> tuple[str, Optional[Dict], Optional[str]]:
        key = self._key(
            platform,
            platform_id,
            batch_id,
            content_version,
            audit_digest,
        )
        with self._lock:
            now = time.monotonic()
            self._purge_expired(now)
            entry = self._entries.get(key)
            if entry is None:
                return "missing", None, None
            expires_at, auto_review, size_bytes, state, generation = entry
            if state != "ready":
                return "claimed", None, None
            self._entries[key] = (
                expires_at,
                auto_review,
                size_bytes,
                "active",
                generation,
            )
            return "ok", copy.deepcopy(auto_review), generation

    def mark_uncertain(
        self,
        platform: str,
        platform_id: str,
        batch_id: str,
        content_version: int,
        audit_digest: str,
        generation: str,
    ) -> bool:
        key = self._key(
            platform,
            platform_id,
            batch_id,
            content_version,
            audit_digest,
        )
        with self._lock:
            now = time.monotonic()
            self._purge_expired(now)
            entry = self._entries.get(key)
            if entry is None or entry[3] != "active" or entry[4] != generation:
                return False
            expires_at, auto_review, size_bytes, _state, _generation = entry
            self._entries[key] = (
                expires_at,
                auto_review,
                size_bytes,
                "uncertain",
                generation,
            )
            return True

    def consume(
        self,
        platform: str,
        platform_id: str,
        batch_id: str,
        content_version: int,
        audit_digest: str,
        generation: str,
    ) -> bool:
        key = self._key(
            platform,
            platform_id,
            batch_id,
            content_version,
            audit_digest,
        )
        with self._lock:
            now = time.monotonic()
            self._purge_expired(now)
            entry = self._entries.get(key)
            if entry is None or entry[4] != generation:
                return False
            self._pop_key(key)
            return True


_SUBMIT_AUDIT_TICKETS = _SubmitAuditTicketStore()


def _draft_mutation_claims():
    return get_default_draft_mutation_claim_store()


def compute_draft_summary(items: List[Dict]) -> Dict:
    """Compute added/modified/deleted counts from a list of PR items."""
    added = sum(1 for i in items if i.get("action") == "Create")
    modified = sum(1 for i in items if i.get("action") == "Change")
    deleted = sum(1 for i in items if i.get("action") == "Delete")
    return {"added": added, "modified": modified, "deleted": deleted}


def _clean_code_list(codes: object) -> List[str]:
    if not isinstance(codes, list):
        return []
    result: List[str] = []
    seen = set()
    for code in codes:
        if not isinstance(code, str):
            continue
        normalized = code.strip().lower()
        if normalized and "?" not in normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _contains_cjk_text(word: str) -> bool:
    return bool(re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', word or ""))


def _infer_phrase_type(word: str, code: str, phrase_type: str = "Phrase") -> str:
    """Mirror keytao-next phrase type inference for bot-side guardrails."""
    if phrase_type in VALID_PHRASE_TYPES and phrase_type != "Phrase":
        return phrase_type

    is_symbol_word = bool(word) and all(
        unicodedata.category(c).startswith(('P', 'S')) for c in word if not c.isspace()
    )
    if (code and code.startswith(';')) or is_symbol_word:
        return "Symbol"
    if re.search(r'https?://|www\.', word or "", re.IGNORECASE):
        return "Link"
    if re.search(r'[a-zA-Z]', word or ""):
        return "English"
    if len(word or "") == 1 and _contains_cjk_text(word):
        return "Single"
    return phrase_type or "Phrase"


CSS_CODE_MAX_LENGTH = 8
GENERAL_CODE_MAX_LENGTH = 32
_ALPHA_CODE_RE = re.compile(r"[a-z]+")
_ALNUM_CODE_RE = re.compile(r"[a-z0-9]+")
_SYMBOL_CODE_RE = re.compile(r";?[a-z0-9]+")
CHAIN_VALIDATED_TYPES = frozenset({"Phrase", "Single"})
CODE_WRITING_ACTIONS = frozenset({"Create", "Change"})
_CODE_SHAPE_RULES: Dict[str, Tuple[re.Pattern, int, int, str]] = {
    "Phrase": (_ALPHA_CODE_RE, 1, GENERAL_CODE_MAX_LENGTH, "纯小写字母"),
    "Single": (_ALPHA_CODE_RE, 1, GENERAL_CODE_MAX_LENGTH, "纯小写字母"),
    "CSS": (_ALPHA_CODE_RE, 1, CSS_CODE_MAX_LENGTH, "纯小写字母"),
    "CSSSingle": (_ALPHA_CODE_RE, 1, CSS_CODE_MAX_LENGTH, "纯小写字母"),
    "Supplement": (_ALPHA_CODE_RE, 1, GENERAL_CODE_MAX_LENGTH, "纯小写字母"),
    "English": (_ALNUM_CODE_RE, 1, GENERAL_CODE_MAX_LENGTH, "小写字母或数字"),
    "Link": (_ALNUM_CODE_RE, 1, GENERAL_CODE_MAX_LENGTH, "小写字母或数字"),
    "Symbol": (_SYMBOL_CODE_RE, 1, GENERAL_CODE_MAX_LENGTH, "可选分号前缀加小写字母或数字"),
}
_DEFAULT_CODE_SHAPE_RULE = (
    _SYMBOL_CODE_RE,
    1,
    GENERAL_CODE_MAX_LENGTH,
    "小写字母、数字或分号前缀",
)


def _should_validate_item_code(item: Dict) -> bool:
    action = str(item.get("action") or "Create")
    if action not in CODE_WRITING_ACTIONS:
        return False
    word = str(item.get("word") or "").strip()
    old_word = str(item.get("oldWord") or item.get("old_word") or "").strip()
    # A same-word Change addresses an existing server record at this code and
    # changes only metadata such as weight. The server preview/confirmation
    # contract validates that record identity; re-running pronunciation-based
    # Create validation here would incorrectly reject legacy or custom codes.
    if action == "Change" and old_word and old_word == word:
        return False
    return bool(
        word
        and str(item.get("code") or "").strip()
    )


def _validate_code_shape(phrase_type: str, code: str) -> Optional[str]:
    pattern, min_length, max_length, charset_label = _CODE_SHAPE_RULES.get(
        phrase_type,
        _DEFAULT_CODE_SHAPE_RULE,
    )
    if not pattern.fullmatch(code):
        return f"编码 {code} 不符合 {phrase_type} 类型的字符集要求（应为{charset_label}）"
    if not min_length <= len(code) <= max_length:
        return (
            f"编码 {code} 长度 {len(code)} 超出 {phrase_type} 类型的合理范围"
            f"（{min_length}-{max_length}）"
        )
    return None


def _stamp_item_review_flag(item: Dict, validation: Optional[Dict] = None) -> Dict:
    explicit = review_flags.read_manual_review_flag(item)
    reason = review_flags.manual_review_reason(item)
    needs_manual_review = bool(explicit)
    if review_flags.remark_indicates_manual_review(item.get("remark")):
        needs_manual_review = True
        reason = reason or "加词预审备注已标记为需管理员审核"
    if isinstance(validation, dict) and validation.get("needsManualReview"):
        needs_manual_review = True
        reason = reason or str(validation.get("manualReviewReason") or "")
    if needs_manual_review:
        review_flags.apply_manual_review_flag(item, True, reason)
    elif explicit is False:
        review_flags.apply_manual_review_flag(item, False, reason)
    return item


def _normalize_draft_item_for_request(item: Dict) -> Dict:
    normalized = dict(item)
    word = normalized.get("word")
    code = normalized.get("code")
    if isinstance(word, str):
        normalized["word"] = word.strip()
    if isinstance(code, str):
        normalized["code"] = code.strip().lower()

    if (
        normalized.get("type") not in VALID_PHRASE_TYPES
        and isinstance(normalized.get("word"), str)
        and isinstance(normalized.get("code"), str)
    ):
        normalized["type"] = _infer_phrase_type(
            normalized["word"],
            normalized["code"],
            "Phrase",
        )
    return _stamp_item_review_flag(normalized)


def _build_encode_candidate_result(
    word: str,
    encode_data: Dict,
    infer_data: Optional[Dict] = None,
    requested_code: Optional[str] = None,
) -> Dict:
    infer_data = infer_data or {}
    codes = _clean_code_list(encode_data.get("codes")) or _clean_code_list(infer_data.get("codes"))
    alt_codes = _clean_code_list(encode_data.get("altCodes")) or _clean_code_list(infer_data.get("altCodes"))
    chars = encode_data.get("chars")
    alternate_pronunciation_codes = build_alternate_pronunciation_codes(chars)
    phrase_pronunciation_codes = build_phrase_pronunciation_codes(chars)
    pronunciation_variants = [*alternate_pronunciation_codes, *phrase_pronunciation_codes]
    alternate_codes = _clean_code_list(
        [
            code
            for variant in pronunciation_variants
            for code in variant.get("codes", [])
            if isinstance(variant, dict)
        ]
    )
    requested_prefix = requested_code.strip().lower() if isinstance(requested_code, str) else ""
    requested_variants = [
        variant
        for variant in pronunciation_variants
        if requested_prefix
        and isinstance(variant, dict)
        and variant.get("phoneticCode") == requested_prefix
    ]
    requested_variant_codes = _clean_code_list([
        code
        for variant in requested_variants
        for code in variant.get("codes", [])
        if isinstance(code, str)
    ])
    requested_candidate_codes = _clean_code_list(
        [
            code
            for code in [
                *requested_variant_codes,
                *alternate_codes,
            ]
            if requested_prefix and (code.startswith(requested_prefix) or code in requested_variant_codes)
        ]
    )
    candidate_codes = _clean_code_list([
        *requested_candidate_codes,
        *codes,
        *alt_codes,
        *alternate_codes,
    ])
    requested_analysis = (
        infer_data.get("requestedCodeAnalysis")
        or encode_data.get("requestedCodeAnalysis")
    )

    if not candidate_codes:
        return {"success": False, "message": f"无法计算「{word}」的候选编码"}

    result = {"success": True, "word": word, "candidateCodes": candidate_codes}
    if requested_analysis:
        result["requestedCodeAnalysis"] = requested_analysis
    if alternate_pronunciation_codes:
        result["alternatePronunciationCodes"] = alternate_pronunciation_codes
    if phrase_pronunciation_codes:
        result["alternatePhrasePronunciationCodes"] = phrase_pronunciation_codes
    if requested_candidate_codes:
        result["requestedCandidateCodes"] = requested_candidate_codes
    return result


def _select_current_phrase(word: str, phrases: List[Dict]) -> Optional[Dict]:
    matching = [phrase for phrase in phrases if phrase.get("word") == word and phrase.get("code")]
    if not matching:
        return None
    return sorted(matching, key=lambda item: (len(item.get("code", "")), item.get("code", "")))[0]


def _ordered_code_occupants(phrases: List[Dict], ignored_words: Optional[set[str]] = None) -> List[Dict]:
    ignored_words = ignored_words or set()
    candidates = [
        phrase for phrase in phrases
        if phrase.get("word") and phrase.get("word") not in ignored_words
    ]
    return sorted(candidates, key=lambda item: (item.get("weight", 0), item.get("word", "")))


def _shift_continuations(codes: List[str], current: str, require_prefix: bool) -> List[str]:
    following = codes[codes.index(current) + 1:]
    if require_prefix:
        return [code for code in following if len(code) > len(current) and code.startswith(current)]
    return following


def _build_code_shift_plan(
    word: str,
    target_code: str,
    target_candidate_codes: List[str],
    current_phrase: Optional[Dict],
    code_phrase_map: Dict[str, List[Dict]],
    word_candidate_code_map: Dict[str, List[str]],
    target_type: Optional[str] = None,
    target_remark: str = "",
    target_needs_manual_review: Optional[bool] = None,
    ordered_assignments: Optional[List[Dict]] = None,
    require_longer_continuations: bool = False,
) -> Dict:
    if ordered_assignments is not None:
        assignments = [
            dict(assignment)
            for assignment in ordered_assignments
            if isinstance(assignment, dict)
        ]
        assignment_words = [
            str(assignment.get("word") or "").strip()
            for assignment in assignments
        ]
        if (
            len(assignments) != len(ordered_assignments)
            or len(assignments) < 2
            or any(not value for value in assignment_words)
            or len(set(assignment_words)) != len(assignment_words)
            or assignment_words[0] != word
        ):
            return {"success": False, "message": "常用度重排缺少完整的有序词条集合"}

        desired_words = set(assignment_words)
        raw_target_codes = [
            str(assignment.get("targetCode") or "").strip().lower()
            for assignment in assignments
        ]
        same_code_assignment = len(set(raw_target_codes)) == 1
        desired_codes: set[str] = set()
        current_state: List[Dict] = []
        proposed_state: List[Dict] = []
        deletes: List[Dict] = []
        creates: List[Dict] = []
        changes: List[Dict] = []
        draft_updates: List[Dict] = []
        draft_replacements: List[Dict] = []
        shifted: List[Dict] = []

        for assignment_index, assignment in enumerate(assignments):
            assignment_word = str(assignment.get("word") or "").strip()
            target = str(assignment.get("targetCode") or "").strip().lower()
            phrase_type = str(assignment.get("type") or "").strip()
            current = assignment.get("current")
            base_weight = PHRASE_TYPE_BASE_WEIGHTS.get(phrase_type)
            candidates = word_candidate_code_map.get(assignment_word, [])
            if (
                not re.fullmatch(r"[a-z]{1,12}", target)
                or (target in desired_codes and not same_code_assignment)
                or base_weight is None
                or target not in candidates
                or not isinstance(current, dict)
            ):
                return {
                    "success": False,
                    "message": f"无法为「{assignment_word}」锁定唯一候选编码位置",
                }
            current_code = str(current.get("code") or "").strip().lower()
            current_type = str(current.get("type") or "").strip()
            current_weight = current.get("weight")
            source = str(current.get("source") or "live").strip()
            if (
                current_type != phrase_type
                or not re.fullmatch(r"[a-z]{1,12}", current_code)
                or not isinstance(current_weight, int)
                or isinstance(current_weight, bool)
                or source not in {"live", "draft"}
            ):
                return {
                    "success": False,
                    "message": f"「{assignment_word}」的当前记录不完整",
                }
            desired_codes.add(target)
            exact_target_weight = assignment.get("targetWeight")
            if exact_target_weight is not None and (
                not isinstance(exact_target_weight, int)
                or isinstance(exact_target_weight, bool)
                or exact_target_weight < base_weight
            ):
                return {
                    "success": False,
                    "message": f"「{assignment_word}」的目标权重无效",
                }
            target_weight = (
                exact_target_weight
                if exact_target_weight is not None
                else (
                    base_weight + assignment_index
                    if same_code_assignment
                    else base_weight
                )
            )
            current_state.append({
                "word": assignment_word,
                "code": current_code,
                "type": phrase_type,
                "weight": current_weight,
                "source": source,
            })
            proposed_state.append({
                "word": assignment_word,
                "code": target,
                "type": phrase_type,
                "weight": target_weight,
            })
            if source == "draft":
                draft_id = current.get("draftId")
                if not str(draft_id).isdigit():
                    return {
                        "success": False,
                        "message": f"草稿中的「{assignment_word}」缺少可验证条目 ID",
                    }
                if current_code != target:
                    draft_replacements.append({
                        "id": int(draft_id),
                        "word": assignment_word,
                        "fromCode": current_code,
                        "toCode": target,
                        "type": phrase_type,
                        "weight": target_weight,
                    })
                elif current_weight != target_weight:
                    draft_updates.append({
                        "id": int(draft_id),
                        "word": assignment_word,
                        "code": current_code,
                        "type": phrase_type,
                        "fromWeight": current_weight,
                        "toWeight": target_weight,
                    })
                continue
            if current_code != target:
                deletes.append({
                    "action": "Delete",
                    "word": assignment_word,
                    "code": current_code,
                    "type": phrase_type,
                })
                creates.append({
                    "action": "Create",
                    "word": assignment_word,
                    "code": target,
                    "type": phrase_type,
                    "weight": target_weight,
                })
                shifted.append({
                    "word": assignment_word,
                    "fromCode": current_code,
                    "toCode": target,
                    "candidateCodes": list(candidates),
                })
            elif current_weight != target_weight:
                changes.append({
                    "action": "Change",
                    "old_word": assignment_word,
                    "word": assignment_word,
                    "code": target,
                    "type": phrase_type,
                    "weight": target_weight,
                })

        if same_code_assignment:
            if any(
                str(assignment.get("current", {}).get("code") or "").strip().lower()
                != raw_target_codes[0]
                for assignment in assignments
            ):
                return {
                    "success": False,
                    "message": "同码权重重排中出现了不同编码的当前词条",
                }
            return {
                "success": True,
                "items": changes,
                "shifted": [],
                "draftUpdates": draft_updates,
                "draftReplacements": draft_replacements,
                "currentState": current_state,
                "proposedState": proposed_state,
            }

        occupants_by_code: Dict[str, List[Dict]] = {
            code: _ordered_code_occupants(phrases, desired_words)
            for code, phrases in code_phrase_map.items()
        }
        queue: List[Dict] = []
        for assignment in assignments:
            assigned_code = str(assignment.get("targetCode") or "").strip().lower()
            queue.extend(occupants_by_code.get(assigned_code, []))
            occupants_by_code[assigned_code] = []
        reserved_codes = set(desired_codes)
        displaced_words: set[str] = set()
        while queue:
            occupant = queue.pop(0)
            occupant_word = str(occupant.get("word") or "").strip()
            probe_code = str(occupant.get("code") or "").strip().lower()
            if not occupant_word or occupant_word in displaced_words:
                return {"success": False, "message": "顺延链出现重复或空词条"}
            occupant_codes = word_candidate_code_map.get(occupant_word, [])
            if probe_code not in occupant_codes:
                return {
                    "success": False,
                    "message": f"无法顺延「{occupant_word}」：当前编码 {probe_code} 不在它自己的候选编码中",
                }
            next_code = next(
                (
                    candidate_code
                    for candidate_code in occupant_codes[
                        occupant_codes.index(probe_code) + 1:
                    ]
                    if candidate_code not in reserved_codes
                ),
                None,
            )
            if not next_code:
                if len(probe_code) == 6:
                    continue
                return {
                    "success": False,
                    "message": f"无法顺延「{occupant_word}」：{probe_code} 之后没有可用候选编码",
                }
            displaced_words.add(occupant_word)
            occupant_type = str(occupant.get("type") or "Phrase")
            base_weight = PHRASE_TYPE_BASE_WEIGHTS.get(occupant_type)
            if base_weight is None:
                return {"success": False, "message": f"无法验证「{occupant_word}」的词条类型"}
            deletes.append({
                "action": "Delete", "word": occupant_word,
                "code": probe_code, "type": occupant_type,
            })
            creates.append({
                "action": "Create", "word": occupant_word,
                "code": next_code, "type": occupant_type, "weight": base_weight,
            })
            shifted.append({
                "word": occupant_word,
                "fromCode": probe_code,
                "toCode": next_code,
                "candidateCodes": list(occupant_codes),
            })
            reserved_codes.add(next_code)
            evicted = list(occupants_by_code.get(next_code, []))
            if evicted:
                queue.extend(evicted)
                occupants_by_code[next_code] = []

        return {
            "success": True,
            "items": [*deletes, *changes, *creates],
            "shifted": shifted,
            "draftUpdates": draft_updates,
            "draftReplacements": draft_replacements,
            "currentState": current_state,
            "proposedState": proposed_state,
        }

    if target_code not in target_candidate_codes:
        return {
            "success": False,
            "message": f"{target_code} 不是「{word}」的有效候选编码",
        }

    current_code = current_phrase.get("code") if current_phrase else None
    current_type = current_phrase.get("type", "Phrase") if current_phrase else "Phrase"
    resolved_target_type = _infer_phrase_type(
        word,
        target_code,
        str(target_type or current_type or "Phrase"),
    )
    deletes: List[Dict] = []
    target_create: Dict = {
        "action": "Create",
        "word": word,
        "code": target_code,
        "type": resolved_target_type,
    }
    if target_remark:
        target_create["remark"] = target_remark
    if target_needs_manual_review is not None:
        review_flags.apply_manual_review_flag(
            target_create,
            target_needs_manual_review,
        )
    creates: List[Dict] = [target_create]
    shifted: List[Dict] = []
    ignored_words = {word}
    reserved_codes = {target_code}
    occupants_by_code: Dict[str, List[Dict]] = {
        code: _ordered_code_occupants(phrases, ignored_words)
        for code, phrases in code_phrase_map.items()
    }
    queue: List[Dict] = list(occupants_by_code.get(target_code, []))
    occupants_by_code[target_code] = []

    if current_code and current_code != target_code:
        deletes.append({"action": "Delete", "word": word, "code": current_code, "type": current_type or "Phrase"})

    while queue:
        occupant = queue.pop(0)
        occupant_word = occupant.get("word", "")
        probe_code = occupant.get("code", "")
        occupant_codes = word_candidate_code_map.get(occupant_word, [])
        if probe_code not in occupant_codes:
            return {
                "success": False,
                "message": f"无法顺延「{occupant_word}」：当前编码 {probe_code} 不在它自己的候选编码中",
            }

        next_code: Optional[str] = None
        for candidate_code in _shift_continuations(occupant_codes, probe_code, require_longer_continuations):
            if candidate_code in reserved_codes:
                continue
            next_code = candidate_code
            break
        if not next_code:
            if len(probe_code) == 6 and not require_longer_continuations:
                continue
            return {
                "success": False,
                "message": f"无法顺延「{occupant_word}」：{probe_code} 之后没有可用候选编码",
            }

        occupant_type = occupant.get("type", "Phrase") or "Phrase"
        deletes.append({"action": "Delete", "word": occupant_word, "code": probe_code, "type": occupant_type})
        creates.append({"action": "Create", "word": occupant_word, "code": next_code, "type": occupant_type})
        shifted.append({
            "word": occupant_word,
            "fromCode": probe_code,
            "toCode": next_code,
            "candidateCodes": occupant_codes,
        })
        reserved_codes.add(next_code)
        evicted = list(occupants_by_code.get(next_code, []))
        if evicted:
            queue.extend(evicted)
            occupants_by_code[next_code] = []

    return {
        "success": True,
        "items": deletes + creates,
        "shifted": shifted,
    }


def _build_multi_code_shift_plan(
    *,
    target_items: List[Dict],
    code_phrase_map: Dict[str, List[Dict]],
    word_candidate_code_map: Dict[str, List[str]],
) -> Dict:
    """Build one atomic plan for multiple occupied target-code inserts."""
    targets = [dict(item) for item in target_items if isinstance(item, dict)]
    target_keys = [
        (
            str(item.get("word") or "").strip(),
            str(item.get("code") or "").strip().lower(),
        )
        for item in targets
    ]
    if (
        len(targets) != len(target_items)
        or len(targets) < 2
        or any(
            not word or re.fullmatch(r"[a-z]{1,12}", code) is None
            for word, code in target_keys
        )
        or len(set(target_keys)) != len(target_keys)
        or len({code for _word, code in target_keys}) != len(target_keys)
    ):
        return {"success": False, "message": "多目标顺延计划参数不完整"}

    target_words = {word for word, _code in target_keys}
    reserved_codes = {code for _word, code in target_keys}
    for word, code in target_keys:
        if code not in word_candidate_code_map.get(word, []):
            return {
                "success": False,
                "message": f"{code} 不是「{word}」的有效候选编码",
            }
        if code not in code_phrase_map:
            return {"success": False, "message": f"编码 {code} 的占用快照不完整"}

    occupants_by_code = {
        code: _ordered_code_occupants(phrases, target_words)
        for code, phrases in code_phrase_map.items()
    }
    queue = [
        occupant
        for _word, code in target_keys
        for occupant in occupants_by_code.get(code, [])
    ]
    for _word, code in target_keys:
        occupants_by_code[code] = []

    deletes: List[Dict] = []
    shifted_creates: List[Dict] = []
    shifted: List[Dict] = []
    displaced_records: set[Tuple[str, str]] = set()
    while queue:
        occupant = queue.pop(0)
        occupant_word = str(occupant.get("word") or "").strip()
        probe_code = str(occupant.get("code") or "").strip().lower()
        record_key = (occupant_word, probe_code)
        if (
            not occupant_word
            or not probe_code
            or record_key in displaced_records
        ):
            return {"success": False, "message": "顺延链出现重复或空词条记录"}
        occupant_codes = word_candidate_code_map.get(occupant_word, [])
        if probe_code not in occupant_codes:
            return {
                "success": False,
                "message": (
                    f"无法顺延「{occupant_word}」：当前编码 {probe_code} "
                    "不在它自己的候选编码中"
                ),
            }
        next_code = next(
            (
                candidate_code
                for candidate_code in occupant_codes[
                    occupant_codes.index(probe_code) + 1:
                ]
                if candidate_code not in reserved_codes
            ),
            None,
        )
        if not next_code:
            if len(probe_code) == 6:
                continue
            return {
                "success": False,
                "message": (
                    f"无法顺延「{occupant_word}」：{probe_code} "
                    "之后没有可用候选编码"
                ),
            }
        if next_code not in code_phrase_map:
            return {
                "success": False,
                "message": f"编码 {next_code} 的占用快照不完整",
            }

        occupant_type = str(occupant.get("type") or "Phrase")
        if occupant_type not in PHRASE_TYPE_BASE_WEIGHTS:
            return {
                "success": False,
                "message": f"无法验证「{occupant_word}」的词条类型",
            }
        displaced_records.add(record_key)
        deletes.append({
            "action": "Delete",
            "word": occupant_word,
            "code": probe_code,
            "type": occupant_type,
        })
        shifted_creates.append({
            "action": "Create",
            "word": occupant_word,
            "code": next_code,
            "type": occupant_type,
        })
        shifted.append({
            "word": occupant_word,
            "fromCode": probe_code,
            "toCode": next_code,
            "candidateCodes": list(occupant_codes),
        })
        reserved_codes.add(next_code)
        evicted = list(occupants_by_code.get(next_code, []))
        if evicted:
            queue.extend(evicted)
            occupants_by_code[next_code] = []

    creates: List[Dict] = []
    for target, (word, code) in zip(targets, target_keys):
        phrase_type = str(target.get("type") or "Phrase")
        if phrase_type not in PHRASE_TYPE_BASE_WEIGHTS:
            return {"success": False, "message": f"无法验证「{word}」的词条类型"}
        create = {
            "action": "Create",
            "word": word,
            "code": code,
            "type": phrase_type,
        }
        remark = str(target.get("remark") or "").strip()
        if remark:
            create["remark"] = remark
        needs_manual_review = target.get("needsManualReview")
        if needs_manual_review is not None:
            if not isinstance(needs_manual_review, bool):
                return {"success": False, "message": "人工审核标记必须是布尔值"}
            review_flags.apply_manual_review_flag(create, needs_manual_review)
        creates.append(create)

    return {
        "success": True,
        "items": [*deletes, *creates, *shifted_creates],
        "shifted": shifted,
    }


def _format_preview_text(preview: Dict) -> str:
    """Convert preview API response into a unified-diff text block."""
    changes = preview.get("changes", [])
    if not changes:
        return ""

    def phrase_line(p: Dict) -> str:
        word = p.get("word", "")
        code = p.get("code", "")
        weight = p.get("weight", 0)
        return f"{word:<8} {code:<12} {weight}"

    parts: List[str] = []
    for group in changes:
        phrase_type = group.get("phraseType", "")
        codes = group.get("codes", [])
        before = [phrase_line(p) for p in group.get("before", [])]
        after = [phrase_line(p) for p in group.get("after", [])]

        unified = list(difflib.unified_diff(before, after, n=3, lineterm=""))
        if len(unified) <= 2:
            continue

        parts.append(f"diff {phrase_type}  {', '.join(codes)}")
        parts.extend(unified[2:])  # skip --- / +++ header lines
        parts.append("")

    return "\n".join(parts).strip()


def enrich_pr_item_labels(item: Dict) -> Dict:
    """Add Chinese labels and display_label for action/type fields."""
    enriched_item = dict(item)
    action = enriched_item.get("action")
    phrase_type = enriched_item.get("type")
    word = enriched_item.get("word") or ""
    old_word = enriched_item.get("oldWord")
    code = enriched_item.get("code") or ""
    weight = enriched_item.get("weight")
    conflict_reason = enriched_item.get("conflictReason")

    enriched_item["action_label"] = ACTION_LABELS.get(action, action or "未知")
    enriched_item["type_label"] = TYPE_LABELS.get(phrase_type, phrase_type or "未知")

    weight_str = f"（权重: {weight}）" if weight is not None else ""
    if action == "Change" and old_word:
        display = f"{old_word} → {word} @ {code}{weight_str}"
    elif action == "Delete":
        display = f"{word} @ {code}{weight_str}"
    else:
        display = f"{word} → {code}{weight_str}"
    enriched_item["display_label"] = display

    if conflict_reason:
        enriched_item["warning"] = conflict_reason

    return enriched_item


class UserNotFoundError(Exception):
    pass


def _not_bound_message(platform: str) -> str:
    if platform in ("web", "web-anon"):
        return render_remediation_reply(
            "当前未登录 KeyTao；登录属于站外操作"
        )
    return _BIND_HELP_TEXT


def get_keytao_url() -> str:
    """Return the normalized KeyTao API base URL."""
    return http_client.get_keytao_url()


_UNSAFE_PATH_SEGMENT_RE = re.compile(r"[/?#\\%\s]")
_MAX_PATH_SEGMENT_LENGTH = 128


def _safe_path_segment(value: object) -> Optional[str]:
    """Return ``value`` usable as one URL path segment, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text or len(text) > _MAX_PATH_SEGMENT_LENGTH:
        return None
    if ".." in text or _UNSAFE_PATH_SEGMENT_RE.search(text):
        return None
    return text


def _safe_numeric_id(value: object) -> Optional[int]:
    """Coerce a caller-supplied record id to a positive int, or ``None``."""
    if isinstance(value, bool):
        return None
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def make_batch_url(batch_id: str) -> str:
    """Build a web URL for a draft batch."""
    safe_batch_id = _safe_path_segment(batch_id)
    if not safe_batch_id:
        logger.warning(f"[make_batch_url] refusing unsafe batch id: {batch_id!r}")
        return get_keytao_url()
    return f"{get_keytao_url()}/batch/{safe_batch_id}"


def _batch_url_for_result(data: Dict) -> str:
    """Return a URL only when the result names a materialized batch."""
    if not isinstance(data, dict) or data.get("batchIdProvisional") is True:
        return ""
    batch_id = data.get("batchId")
    return make_batch_url(batch_id) if batch_id else ""


def _inject_batch_url(data: Dict) -> Dict:
    """Inject batchUrl into any response dict that contains a batchId."""
    batch_url = _batch_url_for_result(data)
    if not batch_url:
        data.pop("batchUrl", None)
        if data.get("batchIdProvisional") is True:
            data["batchUrlStatus"] = "待确认后生成"
        return data
    data["batchUrl"] = batch_url
    return data


def _mark_provisional_batch(data: Dict) -> Dict:
    """Mark an absence-CAS preview without publishing its unborn batch URL."""
    data["batchIdProvisional"] = True
    data.pop("batchUrl", None)
    data["batchUrlStatus"] = "待确认后生成"
    return data


def _inject_known_batch_url(data: Dict, batch_id: Optional[str]) -> Dict:
    """Preserve the request-bound batch on every definitive/uncertain result."""
    if batch_id:
        data.setdefault("batchId", batch_id)
    return _inject_batch_url(data)


def get_bot_token() -> Optional[str]:
    """Return the shared bot token."""
    return http_client.get_bot_token()


def _json_request_body(payload: Dict) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def get_user_api_key(platform: str, platform_id: str) -> Optional[str]:
    """Return the API key bound to exactly this platform account."""
    return http_client.get_user_api_key(platform, platform_id)


def get_bot_headers(
    platform: Optional[str] = None,
    platform_id: Optional[str] = None,
    content_type: bool = False,
    method: str = "",
    path: str = "",
    raw_body: bytes = b"",
) -> Dict[str, str]:
    token = get_bot_token()
    headers: Dict[str, str] = {}
    if token:
        headers["X-Bot-Token"] = token
    if content_type:
        headers["Content-Type"] = "application/json"

    if platform and platform_id:
        user_api_key = get_user_api_key(platform, platform_id)
        if user_api_key:
            headers["X-API-Key"] = user_api_key

    headers.update(http_client.get_web_bot_delegation_headers(platform, platform_id, method, path, raw_body))

    return headers


async def get_latest_draft_batch(platform: str, platform_id: str) -> Optional[str]:
    """
    Get or create the latest draft batch for the user
    获取或创建用户的最新草稿批次
    
    Args:
        platform: Platform type ('qq' or 'telegram')
        platform_id: User's platform ID
        
    Returns:
        str: Batch ID if successful, None if failed
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()
    
    if not BOT_API_TOKEN:
        logger.error("[get_latest_draft_batch] Missing BOT_API_TOKEN")
        return None
    
    if platform == "web-anon":
        raise UserNotFoundError()

    url = f"{KEYTAO_API_BASE}/api/bot/batches/latest-draft"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.get(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        method="GET",
                        path="/api/bot/batches/latest-draft",
                    ),
                    params={"platform": platform, "platformId": platform_id},
                ),
                method="GET",
                url="/api/bot/batches/latest-draft",
            )

            if response.status_code == 200:
                data = response.json()
                # The endpoint is a pure read: it answers 200 with batchId=null
                # (exists=false) when the user has no draft yet, instead of
                # creating one.  ``None`` therefore means "no draft", not
                # "failed"; write paths pass it through and let the server
                # create the batch on demand.
                batch_id = data.get("batchId")
                logger.info(
                    "[get_latest_draft_batch] "
                    + (f"Got batch ID: {batch_id}" if batch_id else "No draft batch yet")
                )
                return batch_id
            elif response.status_code == 404:
                raise UserNotFoundError()
            else:
                logger.error(f"[get_latest_draft_batch] API error ({response.status_code}): {response.text}")
                return None
                
    except Exception as e:
        logger.error(f"[get_latest_draft_batch] Error: {e}")
        return None


async def _fetch_draft_snapshot(
    platform: str,
    platform_id: str,
    batch_id: Optional[str] = None,
) -> Optional[Dict]:
    """Fetch current draft items and return as snapshot dict (best-effort, never raises).

    Callers that just wrote to a specific batch pass its id, so the snapshot
    embedded in their result cannot describe a different batch that happens to
    be the newest draft.
    """
    try:
        result = await keytao_list_draft_items(platform, platform_id, batch_id=batch_id)
        if result.get("success"):
            items = result.get("items", [])
            return {
                "count": result.get("count", 0),
                "items": items,
                "summary": compute_draft_summary(items),
            }
    except Exception as e:
        logger.warning(f"[draft_snapshot] Failed to fetch: {e}")
    return None


async def _fetch_encode_candidates(word: str, requested_code: Optional[str] = None) -> Dict:
    keytao_api_base = get_keytao_url()
    encode_url = f"{keytao_api_base}/api/phrases/encode"
    infer_url = f"{keytao_api_base}/api/phrases/infer"
    params = {"word": word}
    if requested_code:
        params["code"] = requested_code

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.get(encode_url, params=params),
                method="GET",
                url="/api/phrases/encode",
            )
            encode_data = normalize_contextual_phrase_encoding(
                word,
                response.json() if response.is_success else {},
            )
            codes = _clean_code_list(encode_data.get("codes"))
            alt_codes = _clean_code_list(encode_data.get("altCodes"))
            if not codes:
                infer_response = await http_client.request_with_retries(
                    lambda: client.get(infer_url, params=params),
                    method="GET",
                    url="/api/phrases/infer",
                )
                infer_data = normalize_contextual_phrase_encoding(
                    word,
                    infer_response.json() if infer_response.is_success else {},
                )
                return _build_encode_candidate_result(
                    word,
                    encode_data,
                    infer_data,
                    requested_code,
                )
            else:
                return _build_encode_candidate_result(
                    word,
                    {**encode_data, "codes": codes, "altCodes": alt_codes},
                    requested_code=requested_code,
                )
    except httpx.TimeoutException:
        return {
            "success": False,
            "message": _draft_tool_failure(
                f"计算「{word}」编码超时",
                command="查看草稿",
            ),
        }
    except Exception as e:
        return {
            "success": False,
            "message": _draft_tool_failure(
                f"无法计算「{word}」的编码",
                error=e,
                log_context="shift_encode",
            ),
        }


async def _validate_draft_item_code(
    item: Dict,
    *,
    reviewed_pinyin: str = "",
    reviewed_candidate_codes: Optional[List[str]] = None,
) -> Dict:
    """Validate every code-writing item; unverifiable types require review."""
    if not _should_validate_item_code(item):
        return {"success": True, "skipped": True}

    word = str(item.get("word") or "").strip()
    code = str(item.get("code") or "").strip().lower()
    phrase_type = _infer_phrase_type(word, code, item.get("type") or "Phrase")
    if phrase_type not in VALID_PHRASE_TYPES:
        return review_flags.apply_review_disposition({
            "success": False,
            "word": word,
            "code": code,
            "reason": f"不支持的词库类型：{phrase_type or '(empty)'}",
        }, "invalid_code")
    shape_error = _validate_code_shape(phrase_type, code)
    if shape_error:
        return review_flags.apply_review_disposition({
            "success": False,
            "word": word,
            "code": code,
            "reason": shape_error,
            "candidateCodes": [],
        }, "invalid_code")
    if phrase_type not in CHAIN_VALIDATED_TYPES or not _contains_cjk_text(word):
        return review_flags.apply_review_disposition({
            "success": True,
            "word": word,
            "code": code,
            "type": phrase_type,
            "needsManualReview": True,
            "manualReviewReason": f"{phrase_type} 类型没有确定性编码校验规则，需管理员人工确认",
        }, "unvalidated_type")
    trusted_reviewed_codes = _clean_code_list(reviewed_candidate_codes)
    reviewed_syllables = [
        value
        for value in re.split(r"\s+", str(reviewed_pinyin or "").strip())
        if value
    ]
    if (
        trusted_reviewed_codes
        and code in trusted_reviewed_codes
        and len(reviewed_syllables) == len(word)
    ):
        return {
            "success": True,
            "word": word,
            "code": code,
            "candidateCodes": trusted_reviewed_codes,
            "reviewedPinyin": " ".join(reviewed_syllables),
            "validationSource": "reviewed-reading",
        }
    encoding = await _fetch_encode_candidates(word, code)
    if not encoding.get("success"):
        return review_flags.apply_review_disposition({
            "success": False,
            "word": word,
            "code": code,
            "reason": encoding.get("message", "编码校验失败"),
            "candidateCodes": encoding.get("candidateCodes", []),
        }, "code_unresolved")

    candidate_codes = encoding.get("candidateCodes", [])
    if code in candidate_codes:
        return {
            "success": True,
            "word": word,
            "code": code,
            "candidateCodes": candidate_codes,
        }

    return review_flags.apply_review_disposition({
        "success": False,
        "word": word,
        "code": code,
        "reason": f"编码 {code} 不是「{word}」的有效候选编码",
        "candidateCodes": candidate_codes,
        "requestedCodeAnalysis": encoding.get("requestedCodeAnalysis"),
    }, "invalid_code")


def _compact_candidate_chain_summary(candidate_codes: List[str]) -> str:
    """Summarize code families without dumping every expansion slot."""
    groups: Dict[str, List[str]] = {}
    for raw_code in candidate_codes:
        code = str(raw_code or "").strip().lower()
        if not code:
            continue
        base = code.rstrip("o") or code
        groups.setdefault(base, []).append(code)
    summaries = []
    for base, codes in list(groups.items())[:4]:
        ordered = sorted(set(codes), key=lambda value: (len(value), value))
        summaries.append(
            ordered[0]
            if len(ordered) == 1
            else f"{ordered[0]}–{ordered[-1]}"
        )
    if not summaries:
        return ""
    suffix = f"（共 {len(groups)} 组）" if len(groups) > len(summaries) else ""
    return "；".join(summaries) + suffix


def _format_code_validation_failure(validation: Dict, index: int = 0) -> Dict:
    candidate_codes = validation.get("candidateCodes") or []
    reason = validation.get("reason", "编码校验失败")
    if candidate_codes:
        compact = _compact_candidate_chain_summary(candidate_codes)
        if compact:
            reason += f"；可选读音链：{compact}"
    failed = {
        "index": index,
        "word": validation.get("word", ""),
        "code": validation.get("code", ""),
        "reason": reason,
        "validationError": True,
    }
    disposition = review_flags.read_review_disposition(validation)
    if disposition is not None:
        failed[review_flags.REVIEW_DISPOSITION_FIELD] = disposition.value
        failed[review_flags.REVIEW_VERDICT_SITE_FIELD] = str(
            validation.get(review_flags.REVIEW_VERDICT_SITE_FIELD) or ""
        )
    if validation.get("requestedCodeAnalysis") is not None:
        failed["requestedCodeAnalysis"] = validation.get("requestedCodeAnalysis")
    return failed


async def _split_items_by_code_validation(items: List[Dict]) -> tuple[List[Dict], List[Dict]]:
    """Return (valid_items, failed_items) after deterministic code validation."""
    if not items:
        return [], []

    semaphore = asyncio.Semaphore(8)
    normalized_items = [_normalize_draft_item_for_request(item) for item in items]

    async def validate(index: int, item: Dict) -> tuple[int, Dict, Dict]:
        async with semaphore:
            return index, item, await _validate_draft_item_code(
                item,
                reviewed_pinyin=str(item.get("_reviewed_pinyin") or ""),
                reviewed_candidate_codes=item.get("_reviewed_candidate_codes"),
            )

    checked = await asyncio.gather(
        *(validate(index, item) for index, item in enumerate(normalized_items))
    )

    valid_items: List[Dict] = []
    failed_items: List[Dict] = []
    for index, item, validation in checked:
        item.pop("_reviewed_pinyin", None)
        item.pop("_reviewed_candidate_codes", None)
        if validation.get("success"):
            valid_items.append(_stamp_item_review_flag(item, validation))
        else:
            failed_items.append(_format_code_validation_failure(validation, index))
    return valid_items, failed_items


async def _lookup_words_raw(words: List[str]) -> Dict:
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()
    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    f"{KEYTAO_API_BASE}/api/bot/phrases/by-word/batch",
                    headers={"X-Bot-Token": BOT_API_TOKEN, "Content-Type": "application/json"},
                    json={"words": words},
                ),
                method="POST",
                url="/api/bot/phrases/by-word/batch",
                idempotent=True,
            )
            data = response.json()
            if not data.get("success"):
                return {"success": False, "message": data.get("message", "按词查询失败")}
            return {"success": True, "results": data.get("results", [])}
    except httpx.TimeoutException:
        return {
            "success": False,
            "message": _draft_tool_failure("按词查询超时", command="查看草稿"),
        }
    except Exception as e:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "按词查询暂时不可用",
                error=e,
                log_context="lookup_words",
            ),
        }


async def _lookup_codes_raw(codes: List[str]) -> Dict:
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()
    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    f"{KEYTAO_API_BASE}/api/bot/phrases/by-code/batch",
                    headers={"X-Bot-Token": BOT_API_TOKEN, "Content-Type": "application/json"},
                    json={"codes": codes},
                ),
                method="POST",
                url="/api/bot/phrases/by-code/batch",
                idempotent=True,
            )
            data = response.json()
            if not data.get("success"):
                return {"success": False, "message": data.get("message", "按编码查询失败")}
            return {"success": True, "results": data.get("results", [])}
    except httpx.TimeoutException:
        return {
            "success": False,
            "message": _draft_tool_failure("按编码查询超时", command="查看草稿"),
        }
    except Exception as e:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "按编码查询暂时不可用",
                error=e,
                log_context="lookup_codes",
            ),
        }


GAP_FILL_CANDIDATE_LIMIT = 3
# Codes the chat command grammar accepts (harness/intent_v2.py _CODE_RE, semantic_parser.py code check).
_CHAT_COMMAND_CODE = re.compile(r"[a-z]{1,12}")


def _gap_item_fields(item: Dict) -> Tuple[str, str, str, str, str]:
    return (
        str(item.get("action") or "Create").strip(),
        str(item.get("word") or "").strip(),
        str(item.get("oldWord") or item.get("old_word") or "").strip(),
        str(item.get("code") or "").strip().lower(),
        str(item.get("type") or "Phrase").strip() or "Phrase",
    )


def _explicit_delete_rows(items: List[Dict]) -> List[Tuple[str, str, str, str, str]]:
    """Deletes whose word the batch does not place again (a move re-creates it)."""
    rows = [_gap_item_fields(item) for item in items if isinstance(item, dict)]
    placed_words = {row[1] for row in rows if row[0] in {"Create", "Change"}}
    return [row for row in rows if row[0] == "Delete" and row[1] and row[1] not in placed_words]


def _pure_delete_gaps(items: List[Dict]) -> Dict[str, List[Dict]]:
    """Codes a batch deletes from without refilling; a word re-created elsewhere still leaves its old code."""
    rows = [_gap_item_fields(item) for item in items if isinstance(item, dict)]
    placed_codes = {row[3] for row in rows if row[0] in {"Create", "Change"}}
    gaps: Dict[str, List[Dict]] = {}
    for action, word, _old_word, code, phrase_type in rows:
        # keytao-next CODE_PATTERN and MAX_CODE_LENGTH_ANY_TYPE: English runs to 20, Symbol/Link start with ;.
        if action == "Delete" and word and code not in placed_codes and len(code) <= 20 \
                and re.fullmatch(r";{1,2}|;?[a-z]+", code):
            row = {"word": word, "code": code, "type": phrase_type}
            # The draft and the request may both carry the same delete.
            if row not in gaps.setdefault(code, []):
                gaps[code].append(row)
    return gaps


DELETE_MEANING_WARNING = "delete_meaning"
_DELETE_MEANING_TIMEOUT_SECONDS = 8.0


async def _lookup_delete_meaning(word: str) -> Tuple[str, str]:
    """("found", sentence), ("missing", "") or ("failed", "") from encyclopedia search hits."""
    try:
        results = await asyncio.wait_for(
            keytao_review._search_web(f'"{word}" 百度百科 OR 维基百科', max_results=5),
            timeout=_DELETE_MEANING_TIMEOUT_SECONDS,
        )
    except Exception:
        return "failed", ""
    for result in results:
        host = urlparse(str(result.get("url") or "")).netloc
        raw_title = str(result.get("title") or "")
        # A bare hyphen belongs to words like e-mail; only a spaced dash separates the site name.
        title = re.split(r"[（(_|｜]|\s[-–—]\s", raw_title, maxsplit=1)[0].strip()
        same_word = re.sub(r"\s+", "", title).casefold() == re.sub(r"\s+", "", word).casefold()
        # Engines may hand back their own redirect link; the title suffix still names the source.
        encyclopedia = any(domain in host for domain in keytao_review.CONTEXT_ENTITY_SOURCE_DOMAINS)
        if same_word and (encyclopedia or re.search(r"百度百科|维基百科", raw_title)):
            snippet = re.sub(r"\s+", " ", str(result.get("snippet") or "")).strip()
            sentence = re.split(r"(?<=[。！？!?；;])", snippet, maxsplit=1)[0]
            return "found", sentence[:80] or title
    # Any engine that failed may have held the entry, so an unseen hit is not "missing".
    if getattr(results, "lookup_status", "completed") != "completed":
        return "failed", ""
    return "missing", ""


async def _delete_meaning_notes(rows: List[Tuple[str, str, str, str, str]]) -> Dict[str, str]:
    """One line per deleted word whose meaning was found or could not be checked."""
    words = list(dict.fromkeys(row[1] for row in rows))
    # ponytail: one search per distinct word, all at once; throttle if big delete batches trip engines.
    looked = await asyncio.gather(*(_lookup_delete_meaning(word) for word in words))
    notes: Dict[str, str] = {}
    for word, (status, sentence) in zip(words, looked):
        if status == "found":
            notes[word] = _plain_meaning_note(f"「{word}」释义：{sentence}") or f"「{word}」在百科中有词条"
        elif status == "failed":
            notes[word] = f"「{word}」释义查询失败，无法确认是否为有意义的词"
    return notes


def _plain_meaning_note(note: str) -> Optional[str]:
    """The card renderer refuses text that reads like internals; never let a snippet break the card."""
    try:
        from keytao_bot.plugins.chat_render import _assert_plain_user_facing_reply

        return _assert_plain_user_facing_reply(note)
    except Exception:
        return None


async def _attach_delete_meaning_warnings(items: List[Dict], data: Dict) -> None:
    """Hold an explicit delete for one confirmation when its word has, or may have, a meaning."""
    if data.get("requiresConfirmation") is not True:
        return
    resolved = bot_resolved_deletes.get()
    rows = [row for row in _explicit_delete_rows(items) if (row[1], row[3]) not in resolved]
    notes = await _delete_meaning_notes(rows) if rows else {}
    warnings = [
        {
            "warningType": DELETE_MEANING_WARNING,
            "item": {"action": "Delete", "word": row[1], "code": row[3], "type": row[4]},
            "message": notes[row[1]],
        }
        for row in rows if row[1] in notes
    ]
    if warnings:
        data["warnings"] = [*(data.get("warnings") or []), *warnings]


async def _lookup_code_rows(codes: List[str]) -> Optional[Dict[str, List[Dict]]]:
    """All-dictionary occupancy for every code, or None when any code is unverifiable."""
    chunks = [codes[index:index + 100] for index in range(0, len(codes), 100)]
    results = await asyncio.gather(*(_lookup_codes_raw(chunk) for chunk in chunks))
    rows: Dict[str, List[Dict]] = {}
    for result in results:
        if result.get("success") is not True or not isinstance(result.get("results"), list):
            return None
        for entry in result["results"]:
            if (not isinstance(entry, dict) or entry.get("success") is False
                    or not isinstance(entry.get("phrases"), list)):
                return None
            code = str(entry.get("code") or "")
            if code not in codes or code in rows or any(
                not isinstance(phrase, dict) or not isinstance(phrase.get("word"), str)
                or not phrase["word"].strip() or phrase.get("code", code) != code
                for phrase in entry["phrases"]
            ):
                return None
            rows[code] = entry["phrases"]
    return rows if all(code in rows for code in codes) else None


def _project_code_occupants(live: Dict[str, List[Dict]], items: List[Dict]) -> Dict[str, Dict[Tuple[str, str], Dict]]:
    projected = {
        code: {
            (str(row.get("type") or "Phrase"), str(row.get("word")).strip()): {
                "word": str(row.get("word")).strip(), "code": code,
                "type": str(row.get("type") or "Phrase"), "weight": row.get("weight"),
            }
            for row in rows
        }
        for code, rows in live.items()
    }
    for action, word, old_word, code, phrase_type in (
        _gap_item_fields(item) for item in items if isinstance(item, dict)
    ):
        occupants = projected.get(code)
        if occupants is None:
            continue
        if action in {"Delete", "Change"}:
            occupants.pop((phrase_type, old_word if action == "Change" else word), None)
        if action in {"Create", "Change"}:
            occupants[(phrase_type, word)] = {
                "word": word, "code": code, "type": phrase_type, "weight": None, "draft": True,
            }
    return projected


def _rank_gap_fill_candidates(rows: List[Dict]) -> List[Dict]:
    """Prefer common words, then shorter codes and lower weights, capped for display."""
    rows = sorted(rows, key=lambda row: (
        len(row["code"]),
        row["weight"] if isinstance(row["weight"], int) else 1 << 30,
        row["code"], row["word"],
    ))
    best: Dict[str, Dict] = {}
    for row in rows:
        best.setdefault(row["word"], row)
    ordered_words = list(best)[:12]
    try:
        from keytao_bot.utils.word_commonness import lookup_word_commonness

        ordered_words = [
            row["word"] for row in lookup_word_commonness(ordered_words)["words"]
        ]
    except Exception as error:
        logger.warning(f"[gap_fill] commonness order unavailable: {type(error).__name__}")
    return [dict(best[word]) for word in ordered_words[:GAP_FILL_CANDIDATE_LIMIT]]


async def _lookup_code_prefix(code: str) -> Optional[Tuple[List[Dict], int]]:
    """First page and total of finished entries in every dictionary whose code starts with code, itself included."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.get(f"{get_keytao_url()}/api/phrases/by-code", params={"code": code, "page": 1}),
                method="GET",
                url="/api/phrases/by-code",
                idempotent=True,
            )
            data = response.json()
    except Exception as error:
        logger.warning(f"[gap_fill] prefix lookup failed: {type(error).__name__}")
        return None
    phrases = data.get("phrases") if isinstance(data, dict) else None
    pagination = data.get("pagination") if isinstance(data, dict) else None
    total = pagination.get("total") if isinstance(pagination, dict) else None
    if (
        response.status_code != 200 or not isinstance(phrases, list)
        or type(total) is not int or total < len(phrases)
        or not all(
            isinstance(row, dict) and str(row.get("code") or "").startswith(code) and str(row.get("word") or "").strip()
            for row in phrases
        )
    ):
        return None
    return [
        {"word": str(row["word"]).strip(), "code": str(row["code"]),
         "type": str(row.get("type") or "Phrase"), "weight": row.get("weight")}
        for row in phrases
    ], total


async def _empty_code_gaps(items: List[Dict], only_codes: Optional[set] = None) -> Dict:
    """Codes a pure delete leaves empty while strictly longer codes under them still hold entries."""
    gaps = {
        code: deleted for code, deleted in _pure_delete_gaps(items).items()
        if only_codes is None or code in only_codes
    }
    if not gaps:
        return {"success": True, "gaps": []}
    fields = [_gap_item_fields(item) for item in items if isinstance(item, dict)]
    # Draft rows under a gap code move entries in or out, so those codes are read exactly as well.
    touched = {row[3] for row in fields for code in gaps if row[3].startswith(code) and len(row[3]) > len(code)}
    live = await _lookup_code_rows(sorted({*gaps, *touched}))
    if live is None:
        return {"success": False, "message": "无法核验删除编码及其后续长码的占用情况"}
    projected = _project_code_occupants(live, items)
    found: List[Dict] = []
    for code, deleted in sorted(gaps.items()):
        if projected[code]:
            continue
        prefix = await _lookup_code_prefix(code)
        if prefix is None:
            return {"success": False, "message": "暂时无法核验删除编码后续长码的占用情况"}
        page, total = prefix
        below = {value for value in touched if value.startswith(code) and len(value) > len(code)}
        page_below = [row for row in page if len(row["code"]) > len(code) and row["code"] not in below]
        # The prefix total also counts the code itself and the codes read exactly above.
        untouched = total - sum(len(live[value]) for value in (code, *below))
        if untouched < len(page_below):
            return {"success": False, "message": "暂时无法核验删除编码后续长码的占用情况"}
        # A live copy of the deleted word at a longer code is not another entry, but the same word
        # recoded there by this draft is: lengthening a code still leaves the old one to fill.
        deleted_words = {row["word"] for row in deleted}
        others = untouched - sum(row["word"] in deleted_words for row in page_below)
        occupants = [
            row for row in [*(row for value in below for row in projected[value].values()), *page_below]
            if row.get("draft") or row["word"] not in deleted_words
        ]
        if others <= 0 and not occupants:
            continue
        # Only live rows the chat grammar can name can be moved by a copied command.
        movable = [row for row in occupants if not row.get("draft") and _CHAT_COMMAND_CODE.fullmatch(row["code"])]
        found.append({
            "code": code, "deleted": deleted,
            "occupiedCodes": list(dict.fromkeys(row["code"] for row in occupants)),
            "candidates": _rank_gap_fill_candidates(movable) if movable else [],
        })
    return {"success": True, "gaps": found}


def _gap_fill_message(
    gaps: List[Dict],
    *,
    link: str,
    submit: bool = False,
    meanings: Optional[Dict[str, str]] = None,
    moves: Optional[Dict[Tuple[str, str], str]] = None,
) -> str:
    lines: List[str] = []
    web_only = False
    for gap in gaps:
        code = gap["code"]
        deleted = "、".join(f"「{row['word']}」" for row in gap["deleted"])
        longer = "、".join(gap["occupiedCodes"])
        lines.append(
            f"删除{deleted}后 {code} 会变成空码，而{f'更长编码 {longer} 上' if longer else f'以 {code} 开头的更长编码上'}还有词条，"
            f"需要同时给 {code} 安排词条；本次{'未提交' if submit else '未删除'}。"
        )
        lines.extend(
            (meanings or {})[row["word"]] for row in gap["deleted"] if row["word"] in (meanings or {})
        )
        if not _CHAT_COMMAND_CODE.fullmatch(code):
            # Chat commands cannot name this code, so a copied line would only fail.
            lines.append(f"{code} 无法用聊天指令补位，请先到网页上给 {code} 安排词条，再{'提交' if submit else '删除'}。")
            web_only = True
            continue
        # Plain lines: fresh closed-grammar commands, not answers to a live ticket.
        if gap["candidates"]:
            lines.append(f"先把一个长码词前移到 {code}（任选一行照抄，出现重码提示时回复确认）：")
            lines.extend(
                f"删除 {row['word']} {row['code']}；添加 {row['word']} {code}"
                for row in gap["candidates"]
            )
        else:
            # Filling the code in the same draft first is what lets the delete or recode through. No
            # placeholder command here: chat treats an unbound suggestion as an unbacked option list.
            lines.append(f"先给 {code} 添加一个词（加到同一份草稿里），")
        if submit:
            lines.append("再提交。")
        else:
            lines.append("再照抄：")
            for row in gap["deleted"]:
                moved_to = (moves or {}).get((row["type"], row["word"]))
                lines.append(
                    f"删除 {row['word']} {code}；添加 {row['word']} {moved_to}" if moved_to
                    else f"删词 {row['word']} {code}"
                )
    if web_only:
        # Its own labelled line, so the chat renderer keeps exactly one copy of the link.
        lines.append(link)
    return "\n".join(lines)


async def _gap_fill_guard(
    platform: str,
    platform_id: str,
    items: List[Dict],
    batch_id: Optional[str],
) -> Optional[Dict]:
    """Refuse a write whose pure delete would leave an empty code with longer entries under it."""
    new_gaps = _pure_delete_gaps(items)
    if not new_gaps:
        return None
    draft_items: List[Dict] = []
    if batch_id:
        draft = await keytao_list_draft_items(platform, platform_id, batch_id=batch_id)
        if draft.get("success") is not True or not isinstance(draft.get("items"), list):
            return _inject_known_batch_url({
                "success": False,
                "message": "无法读取当前草稿，无法核验删除后是否留下空码；本次未写入。",
            }, batch_id)
        draft_items = draft["items"]
    checked = await _empty_code_gaps([*draft_items, *items], only_codes=set(new_gaps))
    if checked.get("success") is not True:
        return _inject_known_batch_url({"success": False, "message": f"{checked['message']}；本次未写入。"}, batch_id)
    if not checked["gaps"]:
        return None
    # A moved word is not a delete the user named, so only named deletes get a meaning line.
    explicit = {(row[1], row[3]) for row in _explicit_delete_rows(items)}
    meanings = await _delete_meaning_notes([
        ("Delete", row["word"], "", row["code"], row["type"])
        for gap in checked["gaps"] for row in gap["deleted"] if (row["word"], row["code"]) in explicit
    ])
    moves = {
        (row[4], row[1]): row[3]
        for row in (_gap_item_fields(item) for item in items if isinstance(item, dict))
        if row[0] in {"Create", "Change"}
    }
    # The refusal explains the meaning but is not the confirmation; the copied delete gets its own card.
    return _inject_known_batch_url({
        "success": False,
        "gapFillRequired": True,
        "gapFills": checked["gaps"],
        "message": _gap_fill_message(
            checked["gaps"],
            link=f"草稿地址：{make_batch_url(batch_id)}" if batch_id else f"网页地址：{get_keytao_url()}",
            meanings=meanings, moves=moves,
        ),
    }, batch_id)


async def keytao_create_phrase(
    platform: str,
    platform_id: str,
    word: str,
    code: str,
    action: str = "Create",
    old_word: Optional[str] = None,
    type: str = "Phrase",
    remark: Optional[str] = None,
    confirmed: bool = False,
    needs_manual_review: Optional[bool] = None,
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    expected_warning_digest: str = "",
    preview_only: bool = False,
    weight: Optional[int] = None,
    _reviewed_pinyin: str = "",
    _reviewed_candidate_codes: Optional[List[str]] = None,
    _pending_submitted_confirmed: bool = False,
    _shown_others_submitted: Optional[List[Dict]] = None,
) -> Dict:
    """Guard Create writes with current actor-bound draft/submitted facts."""
    guard, pending_items = await _pending_create_guard(
        platform,
        platform_id,
        [{"action": action, "word": word, "code": code, "type": type}],
        duplicate_confirmed=_pending_submitted_confirmed is True,
        shown_others_submitted=_shown_others_submitted,
    )
    if guard is not None:
        return guard
    result = await _keytao_create_phrase_after_pending_check(
        platform,
        platform_id,
        word,
        code,
        action=action,
        old_word=old_word,
        type=type,
        remark=remark,
        confirmed=confirmed,
        needs_manual_review=needs_manual_review,
        batch_id=batch_id,
        expected_content_version=expected_content_version,
        expected_warning_digest=expected_warning_digest,
        preview_only=preview_only,
        weight=weight,
        _reviewed_pinyin=_reviewed_pinyin,
        _reviewed_candidate_codes=_reviewed_candidate_codes,
    )
    return await _attach_pending_items(result, pending_items)


async def _keytao_create_phrase_after_pending_check(
    platform: str,
    platform_id: str,
    word: str,
    code: str,
    action: str = "Create",
    old_word: Optional[str] = None,
    type: str = "Phrase",
    remark: Optional[str] = None,
    confirmed: bool = False,
    needs_manual_review: Optional[bool] = None,
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    expected_warning_digest: str = "",
    preview_only: bool = False,
    weight: Optional[int] = None,
    _reviewed_pinyin: str = "",
    _reviewed_candidate_codes: Optional[List[str]] = None,
) -> Dict:
    """
    Create, modify or delete a phrase entry via bot API
    通过 bot API 创建、修改或删除词条
    
    Automatically gets or creates a draft batch for the user.
    自动获取或创建用户的草稿批次。
    
    Args:
        platform: Platform type ('qq' or 'telegram')
        platform_id: User's platform ID
        word: The word/phrase to add/modify/delete
        code: Input method code
        action: Action type ('Create', 'Change', or 'Delete'), default: 'Create'
        old_word: Old word for Change action
        type: Phrase type (default: 'Phrase')
        remark: Optional remark
        confirmed: Whether warnings are confirmed
        
    Returns:
        dict: API response with success status and details
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()
    
    if not BOT_API_TOKEN:
        return {
            "success": False,
            "message": "喵喵配置错误：缺少服务访问凭据"
        }
    
    # Get or create draft batch
    if not batch_id:
        try:
            batch_id = await get_latest_draft_batch(platform, platform_id)
        except UserNotFoundError:
            return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}
    absence_baseline = not batch_id
    # A missing draft batch is no longer an error: the server creates one on
    # demand for the first write.  Only a confirmed ticket must still name the
    # exact batch it was issued against.
    if confirmed and not batch_id:
        return {"success": False, "message": "添加确认缺少目标批次，已停止执行"}
    if confirmed and (
        not isinstance(expected_content_version, int)
        or isinstance(expected_content_version, bool)
        or expected_content_version < 0
        or not re.fullmatch(r"[0-9a-f]{64}", expected_warning_digest)
    ):
        return {"success": False, "message": "添加确认内容不完整"}
    if (
        weight is not None
        and (
            not isinstance(weight, int)
            or isinstance(weight, bool)
            or weight < 0
        )
    ):
        return {"success": False, "message": "词条权重必须是非负整数"}

    # Auto-detect type when not explicitly specified, mirrors detectPhraseType in keytao-next
    type = _infer_phrase_type(word, code, type)
    if type not in VALID_PHRASE_TYPES:
        return {"success": False, "message": f"不支持的词库类型：{type}"}
    item: Dict = {
        "action": action,
        "word": word,
        "oldWord": old_word,
        "code": code,
        "type": type,
        "remark": remark,
    }
    if needs_manual_review is not None:
        review_flags.apply_manual_review_flag(item, bool(needs_manual_review))
    if weight is not None:
        item["weight"] = weight
    validation = await _validate_draft_item_code(
        item,
        reviewed_pinyin=_reviewed_pinyin,
        reviewed_candidate_codes=_reviewed_candidate_codes,
    )
    if not validation.get("success"):
        failed = _format_code_validation_failure(validation)
        result = {
            "success": False,
            "message": failed["reason"],
            "failed": [failed],
            "failedCount": 1,
        }
        if batch_id:
            result["batchId"] = batch_id
            result["batchUrl"] = make_batch_url(batch_id)
        return result
    _stamp_item_review_flag(item, validation)
    gap_block = await _gap_fill_guard(platform, platform_id, [item], batch_id)
    if gap_block is not None:
        return gap_block

    url = f"{KEYTAO_API_BASE}/api/bot/pull-requests/batch"
    
    request_data = {
        "platform": platform,
        "platformId": platform_id,
        "items": [item],
        "confirmed": confirmed,
        "previewOnly": preview_only,
        "batchId": batch_id,
        **(
            {
                "expectedContentVersion": expected_content_version,
                "expectedWarningDigest": expected_warning_digest,
            }
            if confirmed
            else {}
        ),
    }
    
    logger.info(f"[keytao_create_phrase] Sending request: {json.dumps(request_data, ensure_ascii=False)}")
    request_body = _json_request_body(request_data)
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path="/api/bot/pull-requests/batch",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="POST",
                url="/api/bot/pull-requests/batch",
                idempotent=preview_only,
            )
            
            if response.status_code == 200:
                data = response.json()
                data.setdefault("batchId", batch_id)
                if not confirmed:
                    await _attach_delete_meaning_warnings([item], data)
                if preview_only and not data.get("requiresConfirmation"):
                    return _inject_known_batch_url({
                        "success": False,
                        "uncertain": True,
                        "message": "添加确认内容不完整，已停止后续操作",
                        "batchId": batch_id,
                    }, batch_id)
                logger.info(f"[keytao_create_phrase] API response (200): {json.dumps(data, ensure_ascii=False)}")
                snapshot = await _fetch_draft_snapshot(
                    platform, platform_id, str(data.get("batchId") or batch_id or "") or None
                )
                if snapshot is not None:
                    data["draft_snapshot"] = snapshot
                if preview_only and data.get("requiresConfirmation") and absence_baseline:
                    _mark_provisional_batch(data)
                _inject_batch_url(data)
                return data
            elif response.status_code == 404:
                logger.warning(f"[keytao_create_phrase] API response (404): {response.text}")
                return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}
            elif response.status_code == 400:
                # Conflict or warning
                data = response.json()
                data.setdefault("batchId", batch_id)
                if not confirmed:
                    await _attach_delete_meaning_warnings([item], data)
                logger.info(f"[keytao_create_phrase] API response (400): {json.dumps(data, ensure_ascii=False)}")
                # Attach draft snapshot so AI can report current state even when this item has a warning
                if data.get("requiresConfirmation"):
                    snapshot = await _fetch_draft_snapshot(
                        platform, platform_id, str(data.get("batchId") or batch_id or "") or None
                    )
                    if snapshot is not None:
                        data["draft_snapshot"] = snapshot
                    if preview_only and absence_baseline:
                        _mark_provisional_batch(data)
                _inject_known_batch_url(data, batch_id)
                return data
            else:
                logger.error(f"[keytao_create_phrase] API response ({response.status_code}): {response.text}")
                result = {
                    "success": False,
                    "message": f"创建失败: HTTP {response.status_code}"
                }
                if confirmed and response.status_code >= 500:
                    result.update({
                        "uncertain": True,
                        "message": render_remediation_reply(
                            "添加结果无法确认；请求可能已经生效",
                            command="查看草稿",
                        ),
                    })
                return _inject_known_batch_url(result, batch_id)
                
    except httpx.TimeoutException:
        if preview_only:
            return _inject_known_batch_url({
                "success": False,
                "message": _draft_tool_failure(
                    "添加预检超时",
                    command="查看草稿",
                ),
            }, batch_id)
        result = {
            "success": False,
            "uncertain": True,
            "message": render_remediation_reply(
                "添加请求超时，草稿可能已经写入",
                command="查看草稿",
            ),
        }
        return _inject_known_batch_url(result, batch_id)
    except Exception as e:
        result = {
            "success": False,
            "message": (
                render_remediation_reply(
                    "添加结果无法确认",
                    command="查看草稿",
                )
                if confirmed
                else _draft_tool_failure(
                    "添加服务暂时不可用",
                    command="查看草稿",
                    error=e,
                    log_context="create_phrase",
                )
            ),
        }
        if confirmed:
            result["uncertain"] = True
        return _inject_known_batch_url(result, batch_id)


def _review_config() -> ReviewHttpConfig:
    return ReviewHttpConfig(api_base=get_keytao_url(), bot_token=get_bot_token() or "")


def _draft_audit_timeout() -> float:
    try:
        from nonebot import get_driver
        config = get_driver().config
        value = getattr(config, "keytao_background_review_audit_timeout", None)
        if value is None:
            value = getattr(config, "keytao_batch_review_audit_timeout", None)
    except Exception:
        value = None
    try:
        return max(5.0, float(value or 90))
    except (TypeError, ValueError):
        return 90.0


def _bind_approved_item_ids(items: List[Dict], review: Dict) -> List[int]:
    if review.get("success") is not True or review.get("encodeOnly"):
        return []
    proof_ids = {
        item_id for item_id in (review.get("approvedItemIds") or [])
        if type(item_id) is int and item_id > 0
    }
    verified_moves = set(review.get("verifiedMoveItemIds") or [])
    approved = [
        item for item in items
        if isinstance(item, dict) and type(item.get("id")) is int
        and item["id"] in proof_ids
        and (
            not review_flags.item_requires_manual_review(item)
            or (item["id"] in verified_moves and item.get("verifiedMoveReview") is True)
        )
    ]
    create_codes: Dict[Tuple[str, str], set[str]] = {}
    for item in approved:
        if item.get("action") == "Create" and item.get("code"):
            key = (item.get("word"), item.get("type") or "Phrase")
            create_codes.setdefault(key, set()).add(item["code"].strip().lower())
    return sorted({
        item["id"] for item in approved
        if item.get("action") != "Delete" or (
            create_codes.get((item.get("word"), item.get("type") or "Phrase"), set())
            - {str(item.get("code") or "").strip().lower()}
        )
    })


async def _fallback_draft_audit_with_encode(items: List[Dict], reason: str) -> Dict:
    approved_items: List[str] = []
    issues: List[str] = []
    words = list(dict.fromkeys(
        str(item.get("word") or "").strip()
        for item in items
        if isinstance(item, dict)
        and str(item.get("action") or "Create") != "Delete"
        and str(item.get("word") or "").strip()
    ))
    review_results = await asyncio.gather(*(
        prepare_reviewed_word(_review_config(), word)
        for word in words
    ), return_exceptions=True)
    reviewed_words = dict(zip(words, review_results))

    def candidate_codes(review: Dict) -> set[str]:
        result: set[str] = set()
        for pronunciation in review.get("pronunciations", []):
            if not isinstance(pronunciation, dict):
                continue
            result.update(_clean_code_list(pronunciation.get("codes")))
            for status in pronunciation.get("candidateStatuses", []):
                if isinstance(status, dict):
                    result.update(_clean_code_list([status.get("code")]))
        return result

    for item in items:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "Create")
        word = str(item.get("word") or "")
        code = str(item.get("code") or "")
        if action == "Delete":
            issues.append(f"「{word}」是纯删除操作，需要管理员确认")
            continue
        if not word or not code:
            issues.append(f"草稿条目缺少词或编码，需要管理员确认：{item}")
            continue
        preaudit_issue = manual_preaudit_issue_for_item(item)
        if preaudit_issue:
            issues.append(preaudit_issue)
        try:
            review = reviewed_words.get(word)
            if isinstance(review, Exception) or not isinstance(review, dict) or not review.get("success"):
                encoding = await fetch_keytao_encode(_review_config(), word)
                normalized_encoding = _build_encode_candidate_result(word, encoding)
                codes = set(normalized_encoding.get("candidateCodes") or [])
                basis = "keytao_encode 默认候选链"
            else:
                codes = candidate_codes(review)
                corrected = any(
                    isinstance(pronunciation, dict)
                    and isinstance(pronunciation.get("contextPronunciation"), dict)
                    and pronunciation["contextPronunciation"].get("correctedDefault")
                    for pronunciation in review.get("pronunciations", [])
                )
                basis = "读音优先级纠正后的候选链" if corrected else "审词候选链"
            if code in codes:
                approved_items.append(f"{action}：{word}@{code}，编码在{basis}中")
            else:
                available = "、".join(sorted(codes)[:8])
                issues.append(f"「{word}」编码 {code} 不在候选链中；可选：{available or '无'}")
        except Exception as error:
            issues.append(f"「{word}」编码兜底检查失败：{error}")

    if not issues:
        issues.append(f"{reason}；可比较的常用度信号不足，需要本喵继续复审")
    return {
        "success": True,
        "verdict": "needs_admin",
        "autoApprove": False,
        "summary": f"{reason}，已并行按读音优先级重建候选链，需要本喵继续复审",
        "issues": issues,
        "approvedItems": approved_items,
        "timeout": True,
        "encodeOnly": False,
        "contextualPronunciationFallback": True,
        "reviewedWords": {
            word: review
            for word, review in reviewed_words.items()
            if isinstance(review, dict)
        },
    }


async def _audit_current_draft_for_auto_approval(
    platform: str,
    platform_id: str,
    batch_id: str,
) -> Dict:
    try:
        list_result = await keytao_list_draft_items(
            platform,
            platform_id,
            batch_id=batch_id,
        )
        if not list_result.get("success"):
            return {
                "success": False,
                "verdict": "needs_admin",
                "autoApprove": False,
                "summary": list_result.get("message", "无法读取草稿，需要管理员审核"),
                "issues": [list_result.get("message", "无法读取草稿")],
            }
        listed_batch_id = str(list_result.get("batchId") or "")
        content_version = list_result.get("contentVersion")
        if (
            listed_batch_id != batch_id
            or not isinstance(content_version, int)
            or isinstance(content_version, bool)
            or content_version < 0
        ):
            return {
                "success": False,
                "verdict": "needs_admin",
                "autoApprove": False,
                "summary": "草稿版本不完整，已停止提交",
                "issues": ["草稿批次或内容版本不匹配"],
            }

        items = list_result.get("items", [])

        def bind_snapshot(review: Dict) -> Dict:
            snapshot_items = [
                {
                    key: item.get(key)
                    for key in (
                        "id", "action", "word", "oldWord", "code", "type",
                        "weight", "remark", "needsManualReview",
                    )
                }
                for item in items
                if isinstance(item, dict)
            ]
            approved_item_ids = _bind_approved_item_ids(items, review)
            snapshot_digest = hashlib.sha256(json.dumps(
                {
                    "batchId": batch_id,
                    "contentVersion": content_version,
                    "items": snapshot_items,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            return {
                **review,
                "batchId": batch_id,
                "contentVersion": content_version,
                "snapshotItems": snapshot_items,
                "snapshotDigest": snapshot_digest,
                "approvedItemIds": approved_item_ids,
                "autoApprove": (
                    review.get("autoApprove") is True
                    and bool(approved_item_ids)
                    and len(approved_item_ids) == len(snapshot_items)
                ),
            }

        locked_items = [
            item for item in items
            if isinstance(item, dict) and item.get("needsManualReview") is True
        ]
        audit_timeout = _draft_audit_timeout()
        try:
            deterministic_audit = await asyncio.wait_for(
                audit_draft_items(_review_config(), items),
                timeout=audit_timeout,
            )
        except asyncio.TimeoutError:
            reason = f"确定性来源审查超过 {audit_timeout:.0f} 秒"
            logger.warning(f"[auto_review] deterministic audit timed out: {reason}")
            deterministic_audit = await _fallback_draft_audit_with_encode(items, reason)
        verified_ids = set(deterministic_audit.get("verifiedMoveItemIds") or [])
        if locked_items and verified_ids and all(item.get("id") in verified_ids for item in locked_items):
            locked_pairs = {(item.get("word"), item.get("type") or "Phrase") for item in locked_items}
            missing_ids = [
                item["id"] for item in items if item.get("id") in verified_ids
                and (item.get("word"), item.get("type") or "Phrase") in locked_pairs
                and item.get("verifiedMoveReview") is not True
            ]
            if missing_ids:
                try:
                    for offset in range(0, len(missing_ids), 12):
                        response = await http_client.keytao_request(
                            "POST", f"/api/bot/batches/{quote(batch_id, safe='')}/auto-review",
                            json_body={"prIds": missing_ids[offset:offset + 12]}, timeout=180.0, retries=0,
                        )
                        payload = response.json() if response.status_code == 200 else None
                        if not isinstance(payload, dict) or payload.get("success") is not True:
                            break
                except (KeytaoApiError, httpx.HTTPError, ValueError) as error:
                    logger.warning(f"[auto_review] move re-review unavailable: {type(error).__name__}")
                refreshed = await keytao_list_draft_items(platform, platform_id, batch_id=batch_id)
                if refreshed.get("success") and refreshed.get("batchId") == batch_id and refreshed.get("contentVersion") == content_version:
                    items = refreshed.get("items", [])
            signed_ids = {item.get("id") for item in items if item.get("verifiedMoveReview") is True}
            locked_items = [item for item in locked_items if item.get("id") not in signed_ids]
        if locked_items:
            deterministic_audit["manualReviewLocked"] = True
            deterministic_audit["autoApprove"] = False
        if locked_items or deterministic_audit.get("autoApprove") or not can_llm_override_audit_issues(deterministic_audit):
            return bind_snapshot(deterministic_audit)
        llm_audit = await _try_llm_auto_review_for_draft(list_result, deterministic_audit)
        return bind_snapshot(llm_audit or deterministic_audit)
    except Exception as error:
        logger.warning(f"[auto_review] audit failed: {error}")
        return {
            "success": False,
            "verdict": "needs_admin",
            "autoApprove": False,
            "summary": "自动审核异常，需要管理员审核",
            "issues": [str(error)],
        }


async def _try_llm_auto_review_for_draft(list_result: Dict, deterministic_audit: Dict) -> Optional[Dict]:
    try:
        from keytao_bot.utils.keytao_batch_review import review_keytao_batch_with_llm

        items = list_result.get("items", [])
        batch = {
            "id": list_result.get("batchId") or list_result.get("batch_id") or "current-draft",
            "status": "Draft",
            "description": "键道助手草稿批次",
            "pullRequests": items,
        }
        review_result = await review_keytao_batch_with_llm(
            batch,
            precomputed_audit=deterministic_audit,
        )
        if not review_result.get("success") or review_result.get("warning"):
            logger.warning(f"[auto_review] LLM fallback failed: {review_result.get('message')}")
            return None

        ai_review = review_result.get("aiReview") or {}
        review_items = ai_review.get("items") if isinstance(ai_review.get("items"), list) else []
        item_ids = [item.get("id") for item in items if isinstance(item, dict)]
        if not item_ids or not review_flags.approved_item_ids_match(
            [item.get("prId") for item in review_items if isinstance(item, dict)], item_ids,
        ):
            return None
        approved_ids = [
            item["prId"] for item in review_items
            if isinstance(item, dict) and item.get("status") == "pass"
            and not review_flags.item_requires_manual_review(item)
        ]
        non_pass_items = [
            item for item in review_items
            if isinstance(item, dict) and item.get("prId") not in approved_ids
        ]
        if ai_review.get("verdict") == "pass" and not non_pass_items:
            approved_items = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                action = item.get("action") or "Create"
                word = item.get("word") or ""
                code = item.get("code") or ""
                if word and code:
                    approved_items.append(f"{action}：{word}@{code}，本喵审核通过")
            return {
                **deterministic_audit,
                "success": True,
                "verdict": "pass",
                "autoApprove": True,
                "summary": ai_review.get("headline") or "语言常识、读音和编码检查一致",
                "issues": [],
                "approvedItems": approved_items or deterministic_audit.get("approvedItems", []),
                "approvedItemIds": approved_ids,
                "llmReview": ai_review,
                "llmFallback": True,
                "encodeOnly": False,
            }

        issues = []
        for item in non_pass_items[:10]:
            reasons = item.get("reasons") if isinstance(item.get("reasons"), list) else []
            title = item.get("title") or "该草稿条目需要复核"
            reason = reasons[0] if reasons else title
            issues.append(str(reason))

        return {
            **deterministic_audit,
            "summary": ai_review.get("headline") or deterministic_audit.get("summary", "存在不确定项，需要管理员审核"),
            "issues": issues or deterministic_audit.get("issues", []),
            "approvedItemIds": approved_ids,
            "llmReview": ai_review,
            "llmFallback": True,
        }
    except Exception as error:
        logger.warning(f"[auto_review] LLM fallback error: {error}")
        return None


_audit_allows_batch_auto_approve = review_flags.audit_allows_batch_auto_approve


def _auto_review_confirmation_digest(auto_review: Dict) -> str:
    """Bind confirmation to the safety-relevant outcome of the bot-side audit."""
    payload = {
        "batchId": auto_review.get("batchId"),
        "contentVersion": auto_review.get("contentVersion"),
        "snapshotDigest": auto_review.get("snapshotDigest"),
        "success": auto_review.get("success"),
        "verdict": auto_review.get("verdict"),
        "autoApprove": auto_review.get("autoApprove"),
        "summary": auto_review.get("summary"),
        "issues": auto_review.get("issues") or [],
        "approvedItems": auto_review.get("approvedItems") or [],
        "approvedItemIds": auto_review.get("approvedItemIds") or [],
        "manualReviewLocked": bool(auto_review.get("manualReviewLocked")),
        "llmFallback": bool(auto_review.get("llmFallback")),
        "encodeOnly": bool(auto_review.get("encodeOnly")),
        "timeout": bool(auto_review.get("timeout")),
        "evidence": auto_review.get("evidence") or [],
    }
    return hashlib.sha256(json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")).hexdigest()


def _is_exact_submit_preview(
    data: object,
    batch_id: str,
    content_version: int,
) -> bool:
    """Accept only a complete, read-only server ticket for submission."""
    return bool(
        isinstance(data, dict)
        and data.get("success") is False
        and data.get("requiresConfirmation") is True
        and data.get("batchId") == batch_id
        and data.get("contentVersion") == content_version
        and not isinstance(data.get("contentVersion"), bool)
        and isinstance(data.get("warnings"), list)
        and isinstance(data.get("warningDigest"), str)
        and re.fullmatch(r"[0-9a-f]{64}", data["warningDigest"])
        and isinstance(data.get("snapshotDigest"), str)
        and re.fullmatch(r"[0-9a-f]{64}", data["snapshotDigest"])
    )


async def _auto_approve_submitted_batch(
    platform: str,
    platform_id: str,
    batch_id: str,
    auto_review: Dict,
    expected_content_version: int,
) -> Dict:
    if not _audit_allows_batch_auto_approve(auto_review):
        return {
            "success": False,
            "message": "整批审核未达到逐项通过条件，已保留给管理员审核",
        }
    KEYTAO_API_BASE = get_keytao_url()
    review_note = build_review_note(auto_review)
    safe_batch_id = _safe_path_segment(batch_id)
    if not safe_batch_id:
        logger.error(f"[auto_review] refusing unsafe batch id: {batch_id!r}")
        return {"success": False, "message": "批次编号非法，已保留给管理员审核"}
    url = f"{KEYTAO_API_BASE}/api/bot/batches/{safe_batch_id}/auto-approve"
    request_data = {
        "platform": platform,
        "platformId": platform_id,
        "reviewNote": review_note,
        "expectedContentVersion": expected_content_version,
    }
    request_body = _json_request_body(request_data)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path=f"/api/bot/batches/{safe_batch_id}/auto-approve",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="POST",
                url=f"/api/bot/batches/{safe_batch_id}/auto-approve",
            )
        try:
            data = response.json()
        except Exception:
            return {"success": False, "message": f"自动批准接口返回异常（HTTP {response.status_code}）"}
        if not isinstance(data, dict):
            return {"success": False, "message": f"自动批准接口返回异常（HTTP {response.status_code}）"}
        if response.is_success:
            approved_batch = data.get("batch")
            if (
                data.get("success") is True
                and isinstance(approved_batch, dict)
                and approved_batch.get("id") == batch_id
                and approved_batch.get("status") == "Approved"
            ):
                return data
            return {"success": False, "message": "批次已提交，但暂时无法确认最终审核结果"}
        return {
            "success": False,
            "message": data.get("message") or data.get("error") or f"自动批准失败: HTTP {response.status_code}",
            "details": data,
        }
    except httpx.TimeoutException:
        return {
            "success": False,
            "message": render_remediation_reply(
                "批次已提交，自动批准超时且可能已经生效；"
                "转交管理员属于站外处理",
                command="查看草稿",
            ),
        }
    except Exception as error:
        logger.warning(f"[auto_review] approve failed: {error}")
        return {
            "success": False,
            "message": "批次已提交，自动批准失败，转交管理员审核",
        }


async def _community_approve_submitted_batch(
    platform: str,
    platform_id: str,
    batch_id: str,
    voters: list[dict],
    expected_content_version: int,
) -> dict:
    """Make one request; only an explicit successful response proves approval."""
    safe_batch_id = _safe_path_segment(batch_id)
    creator = (platform, platform_id)
    if (
        not isinstance(batch_id, str)
        or safe_batch_id != batch_id
        or not isinstance(expected_content_version, int)
        or isinstance(expected_content_version, bool)
        or expected_content_version < 0
        or any(
            not isinstance(value, str) or _safe_path_segment(value) != value
            for value in creator
        )
        or not isinstance(voters, list)
        or len(voters) < 1
    ):
        return {"success": False, "retryable": False, "message": "投票批准参数不完整或非法"}
    request_voters = []
    identities = set()
    for voter in voters:
        if not isinstance(voter, dict):
            return {"success": False, "retryable": False, "message": "投票人信息非法"}
        identity = (voter.get("platform"), voter.get("platformId"))
        if (
            any(
                not isinstance(value, str) or _safe_path_segment(value) != value
                for value in identity
            )
            or identity == creator
            or identity in identities
        ):
            return {"success": False, "retryable": False, "message": "投票人必须互不重复且不能包含提交人"}
        identities.add(identity)
        request_voters.append({"platform": identity[0], "platformId": identity[1]})
    path = f"/api/bot/batches/{safe_batch_id}/community-approve"
    request_body = _json_request_body({
        "platform": platform,
        "platformId": platform_id,
        "voters": request_voters,
        "expectedContentVersion": expected_content_version,
    })
    try:
        headers = get_bot_headers(
            platform,
            platform_id,
            content_type=True,
            method="POST",
            path=path,
            raw_body=request_body,
        )
    except Exception:
        return {"success": False, "retryable": False, "message": "投票批准签名配置异常"}
    try:
        # An uncertain write is retried only by the next explicit vote.
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{get_keytao_url()}{path}",
                headers=headers,
                content=request_body,
            )
    except Exception:
        return {"success": False, "retryable": True, "message": "投票批准暂未确认，请再次回复同意重试"}
    try:
        data = response.json()
    except Exception:
        data = None
    if response.is_success and isinstance(data, dict) and data.get("success") is True:
        return {**data, "retryable": False}
    retryable = response.is_success or response.status_code >= 500
    message = data.get("message") or data.get("error") if isinstance(data, dict) else None
    return {
        "success": False,
        "retryable": retryable,
        "message": message if isinstance(message, str) and message else (
            "投票批准暂未确认，请再次回复同意重试"
            if retryable else f"投票批准被拒绝（HTTP {response.status_code}）"
        ),
    }


async def keytao_submit_batch(
    platform: str,
    platform_id: str,
    confirmed: bool = False,
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    expected_server_snapshot_digest: str = "",
    expected_warning_digest: str = "",
    expected_audit_digest: str = "",
    preview_only: bool = False,
) -> Dict:
    """
    Submit current draft batch for review
    提交当前草稿批次进行审核
    
    Automatically finds and submits the user's latest draft batch.
    自动查找并提交用户的最新草稿批次。
    
    Args:
        platform: Platform type ('qq' or 'telegram')
        platform_id: User's platform ID
        confirmed: Whether the exact server preview ticket is being confirmed
        
    Returns:
        dict: API response with success status
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()
    
    if not BOT_API_TOKEN:
        return {
            "success": False,
            "message": "喵喵配置错误：缺少服务访问凭据"
        }
    
    if confirmed and (
        not batch_id
        or not isinstance(expected_content_version, int)
        or isinstance(expected_content_version, bool)
        or expected_content_version < 0
        or not re.fullmatch(r"[0-9a-f]{64}", expected_server_snapshot_digest)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_warning_digest)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_audit_digest)
    ):
        return _inject_known_batch_url({
            "success": False,
            "message": render_remediation_reply(
                "提交确认缺少有效的批次版本",
                command="提交",
            ),
        }, batch_id)

    # The first request may resolve the latest draft. A confirmation must use
    # the exact batch/version returned by that first server warning.
    if not batch_id:
        try:
            batch_id = await get_latest_draft_batch(platform, platform_id)
        except UserNotFoundError:
            return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}
    if not batch_id:
        return {"success": False, "message": "没有找到待提交的草稿批次"}

    confirmation_claimed = False
    confirmation_generation = ""

    def consume_confirmation() -> None:
        if not confirmation_claimed or not confirmation_generation:
            return
        _SUBMIT_AUDIT_TICKETS.consume(
            platform,
            platform_id,
            batch_id,
            expected_content_version,
            expected_audit_digest,
            confirmation_generation,
        )

    def mark_confirmation_uncertain() -> None:
        if not confirmation_claimed or not confirmation_generation:
            return
        _SUBMIT_AUDIT_TICKETS.mark_uncertain(
            platform,
            platform_id,
            batch_id,
            expected_content_version,
            expected_audit_digest,
            confirmation_generation,
        )

    if confirmed:
        claim_status, auto_review, confirmation_generation = _SUBMIT_AUDIT_TICKETS.claim(
            platform,
            platform_id,
            batch_id,
            expected_content_version,
            expected_audit_digest,
        )
        if claim_status == "claimed":
            return _inject_known_batch_url({
                "success": False,
                "uncertain": True,
                "error": "submit_confirmation_already_claimed",
                "message": render_remediation_reply(
                    "这次提交正在执行或结果尚不确定",
                    command="查看草稿",
                ),
                "batchId": batch_id,
            }, batch_id)
        if claim_status != "ok" or auto_review is None:
            return _inject_known_batch_url({
                "success": False,
                "staleConfirmation": True,
                "error": "submit_confirmation_missing",
                "message": (
                    render_remediation_reply(
                        "提交检查已过期或不匹配；若这是加词后提交，"
                        "当前结果不含可绑定的词条和编码",
                        command="提交",
                    )
                ),
                "batchId": batch_id,
            }, batch_id)
        confirmation_claimed = True
    else:
        auto_review = await _audit_current_draft_for_auto_approval(
            platform,
            platform_id,
            batch_id,
        )
    audited_content_version = auto_review.get("contentVersion")
    audited_digest = _auto_review_confirmation_digest(auto_review)
    if (
        not isinstance(audited_content_version, int)
        or isinstance(audited_content_version, bool)
        or audited_content_version < 0
    ):
        consume_confirmation()
        return _inject_known_batch_url({
            "success": False,
            "error": "invalid_audit_content_version",
            "message": auto_review.get("summary") or "草稿版本不完整，已停止提交",
            "autoReview": auto_review,
        }, batch_id)
    if confirmed and expected_content_version != audited_content_version:
        consume_confirmation()
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "error": "submit_content_version_changed",
            "message": render_remediation_reply(
                "草稿内容已变化，本次确认已失效",
                command="提交",
            ),
            "batchId": batch_id,
            "contentVersion": audited_content_version,
            "autoReview": auto_review,
        }, batch_id)
    if confirmed and expected_audit_digest != audited_digest:
        consume_confirmation()
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "error": "submit_audit_digest_changed",
            "message": render_remediation_reply(
                "提交检查与当前内容不匹配，本次确认已失效",
                command="提交",
            ),
            "batchId": batch_id,
            "contentVersion": audited_content_version,
            "auditDigest": audited_digest,
            "autoReview": auto_review,
        }, batch_id)
    if not confirmed:
        # Web or multi-step drafts can still hold a delete that strands a code.
        gap_check = await _empty_code_gaps(list(auto_review.get("snapshotItems") or []))
        if gap_check.get("success") is not True or gap_check["gaps"]:
            return _inject_known_batch_url({
                "success": False,
                "batchId": batch_id,
                **(
                    {
                        "gapFillRequired": True,
                        "gapFills": gap_check["gaps"],
                        "message": _gap_fill_message(
                            gap_check["gaps"], link=f"草稿地址：{make_batch_url(batch_id)}", submit=True,
                        ),
                    }
                    if gap_check.get("success") is True
                    else {"message": f"{gap_check['message']}；本次未提交。"}
                ),
            }, batch_id)
    submission_content_version = audited_content_version
    approved_item_ids = auto_review.get("approvedItemIds") or []
    snapshot_item_ids = [item.get("id") for item in auto_review.get("snapshotItems", [])]

    def prepare_submit_preview(data: object) -> Dict:
        if not _is_exact_submit_preview(
            data,
            batch_id,
            audited_content_version,
        ):
            return _inject_known_batch_url({
                "success": False,
                "uncertain": True,
                "error": "invalid_submit_preview",
                "message": render_remediation_reply(
                    "提交检查不完整",
                    command="查看草稿",
                ),
                "batchId": batch_id,
                "contentVersion": audited_content_version,
            }, batch_id)
        preview_data = dict(data)
        preview_data["autoReview"] = auto_review
        preview_data["auditDigest"] = audited_digest
        preview_data.setdefault("snapshotItems", auto_review.get("snapshotItems", []))
        preview_data["auditSnapshotDigest"] = auto_review.get("snapshotDigest", "")
        _inject_batch_url(preview_data)
        stored = _SUBMIT_AUDIT_TICKETS.put(
            platform,
            platform_id,
            batch_id,
            audited_content_version,
            audited_digest,
            auto_review,
        )
        if not stored:
            return _inject_known_batch_url({
                "success": False,
                "error": "audit_snapshot_not_stored",
                "message": render_remediation_reply(
                    "提交检查无法保存，请缩小范围",
                    command="查看草稿",
                ),
                "batchId": batch_id,
                "contentVersion": audited_content_version,
            }, batch_id)
        return preview_data
    
    safe_batch_id = _safe_path_segment(batch_id)
    if not safe_batch_id:
        logger.error(f"[keytao_submit_batch] refusing unsafe batch id: {batch_id!r}")
        return {"success": False, "message": "批次编号非法，无法提交"}
    url = f"{KEYTAO_API_BASE}/api/bot/batches/{safe_batch_id}/submit"
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            request_data = {
                "platform": platform,
                "platformId": platform_id,
                "confirmed": confirmed,
                "previewOnly": preview_only,
            }
            request_data["expectedContentVersion"] = submission_content_version
            if approved_item_ids:
                request_data["approvedItemIds"] = approved_item_ids
            if confirmed:
                request_data["expectedSnapshotDigest"] = expected_server_snapshot_digest
                request_data["expectedWarningDigest"] = expected_warning_digest
            request_body = _json_request_body(request_data)
            response = await http_client.request_with_retries(
                lambda: client.post(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path=f"/api/bot/batches/{safe_batch_id}/submit",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="POST",
                url=f"/api/bot/batches/{safe_batch_id}/submit",
                idempotent=preview_only,
            )
            
            if response.status_code == 200:
                data = response.json()
                if not confirmed:
                    return prepare_submit_preview(data)
                data["batchId"] = batch_id  # inject so _inject_batch_url can build batchUrl
                submitted_batch = data.get("batch")
                reported_content_version = data.get("contentVersion")
                if (
                    not isinstance(reported_content_version, int)
                    or isinstance(reported_content_version, bool)
                    or reported_content_version < 0
                ) and isinstance(submitted_batch, dict):
                    reported_content_version = submitted_batch.get("contentVersion")
                if (
                    not isinstance(reported_content_version, int)
                    or isinstance(reported_content_version, bool)
                    or reported_content_version < 0
                ):
                    reported_content_version = submission_content_version
                data["contentVersion"] = reported_content_version
                _inject_batch_url(data)
                data["autoReview"] = auto_review
                data["auditDigest"] = audited_digest
                data.setdefault("snapshotItems", auto_review.get("snapshotItems", []))
                data["auditSnapshotDigest"] = auto_review.get("snapshotDigest", "")
                consume_confirmation()
                if data.get("success") is True and _audit_allows_batch_auto_approve(auto_review):
                    if (
                        not approved_item_ids
                        or not review_flags.approved_item_ids_match(approved_item_ids, snapshot_item_ids)
                        or not review_flags.approved_item_ids_match(data.get("approvedItemIds"), approved_item_ids)
                        or not isinstance(submitted_batch, dict)
                        or submitted_batch.get("id") != batch_id
                        or submitted_batch.get("status") != "Submitted"
                        or reported_content_version != submission_content_version + 1
                    ):
                        approve_result = {"success": False, "message": "批次已提交，但未确认每条词的审核已记录"}
                    else:
                        approve_result = await _auto_approve_submitted_batch(
                            platform,
                            platform_id,
                            batch_id,
                            auto_review,
                            reported_content_version,
                        )
                    data["autoApproveResult"] = approve_result
                    data["autoApproved"] = bool(approve_result.get("success"))
                return data
            elif response.status_code == 404:
                consume_confirmation()
                return _inject_known_batch_url({
                    "success": False,
                    "error": "batch_not_found",
                    "message": "批次不存在或已被删除"
                }, batch_id)
            elif response.status_code == 403:
                consume_confirmation()
                return _inject_known_batch_url({
                    "success": False,
                    "error": "batch_forbidden",
                    "message": "无权限操作此批次"
                }, batch_id)
            elif response.status_code == 400:
                data = response.json()
                if not confirmed and data.get("requiresConfirmation") is True:
                    return prepare_submit_preview(data)
                consume_confirmation()
                data.setdefault("error", "submit_rejected")
                data.setdefault("batchId", batch_id)
                data.setdefault("contentVersion", submission_content_version)
                data["autoReview"] = auto_review
                data["auditDigest"] = audited_digest
                data.setdefault("snapshotItems", auto_review.get("snapshotItems", []))
                data["auditSnapshotDigest"] = auto_review.get("snapshotDigest", "")
                _inject_known_batch_url(data, batch_id)
                return data
            elif response.status_code == 409:
                data = response.json()
                consume_confirmation()
                return _inject_known_batch_url({
                    **data,
                    "success": False,
                    "error": data.get("error") or "submit_snapshot_changed",
                    "staleConfirmation": True,
                    "batchId": batch_id,
                    "message": data.get("message") or render_remediation_reply(
                        "草稿内容已变化",
                        command="提交",
                    ),
                }, batch_id)
            else:
                if confirmed:
                    mark_confirmation_uncertain()
                    return _inject_known_batch_url({
                        "success": False,
                        "uncertain": True,
                        "error": "submit_result_uncertain",
                        "message": render_remediation_reply(
                            "提交结果暂时无法确定",
                            command="查看草稿",
                        ),
                        "batchId": batch_id,
                    }, batch_id)
                return _inject_known_batch_url({
                    "success": False,
                    "error": "submit_http_error",
                    "message": f"提交失败: HTTP {response.status_code}",
                }, batch_id)
                
    except asyncio.CancelledError:
        mark_confirmation_uncertain()
        raise
    except httpx.TimeoutException:
        if preview_only:
            return _inject_known_batch_url({
                "success": False,
                "error": "submit_preview_timeout",
                "message": _draft_tool_failure(
                    "提交预检超时",
                    command="查看草稿",
                ),
            }, batch_id)
        if confirmed:
            mark_confirmation_uncertain()
            return _inject_known_batch_url({
                "success": False,
                "uncertain": True,
                "error": "submit_result_uncertain",
                "message": render_remediation_reply(
                    "提交请求超时，结果可能已经生效",
                    command="查看草稿",
                ),
                "batchId": batch_id,
            }, batch_id)
        return _inject_known_batch_url({
            "success": False,
            "uncertain": True,
            "error": "submit_timeout",
            "message": render_remediation_reply(
                "提交请求超时，草稿可能已经写入",
                command="查看草稿",
            ),
        }, batch_id)
    except Exception as e:
        if confirmed:
            mark_confirmation_uncertain()
            return _inject_known_batch_url({
                "success": False,
                "uncertain": True,
                "error": "submit_result_uncertain",
                "message": render_remediation_reply(
                    "提交结果无法确定",
                    command="查看草稿",
                ),
                "batchId": batch_id,
            }, batch_id)
        return _inject_known_batch_url({
            "success": False,
            "error": "submit_failed",
            "message": _draft_tool_failure(
                "提交服务暂时不可用",
                command="查看草稿",
                error=e,
                log_context="submit_batch",
            ),
        }, batch_id)


async def keytao_get_batch_preview(
    platform: str,
    platform_id: str,
    batch_id: Optional[str] = None,
) -> Dict:
    """
    Fetch the diff preview of the user's current draft batch.
    Returns summary stats and a formatted unified-diff text block.

    ``batch_id`` anchors the preview to a known batch, so a caller that just
    operated on one cannot be shown a different batch that happens to be the
    newest draft.
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()

    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    batch_id = str(batch_id or "").strip() or None
    if not batch_id:
        try:
            batch_id = await get_latest_draft_batch(platform, platform_id)
        except UserNotFoundError:
            return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}
    if not batch_id:
        return {"success": False, "message": "没有找到草稿批次"}

    safe_batch_id = _safe_path_segment(batch_id)
    if not safe_batch_id:
        logger.error(f"[keytao_get_batch_preview] refusing unsafe batch id: {batch_id!r}")
        return {"success": False, "message": "批次编号非法，无法获取预览"}
    path = f"/api/bot/batches/{safe_batch_id}/preview"
    url = f"{KEYTAO_API_BASE}{path}"
    logger.info(f"[keytao_get_batch_preview] batchId={batch_id}")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.get(
                    url,
                    headers=get_bot_headers(platform, platform_id, method="GET", path=path),
                    params={"platform": platform, "platformId": platform_id},
                ),
                method="GET",
                url=path,
            )

        try:
            data = response.json()
        except Exception:
            return {"success": False, "message": f"API 返回异常（HTTP {response.status_code}）"}

        if response.status_code != 200:
            return {"success": False, "message": f"获取预览失败: HTTP {response.status_code}"}

        preview = data.get("preview", {})
        summary = preview.get("summary", {})
        diff_text = _format_preview_text(preview)

        return {
            "success": True,
            "batchId": batch_id,
            "batchUrl": make_batch_url(batch_id),
            "summary": summary,
            "diff_text": diff_text,
        }

    except httpx.TimeoutException:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "草稿预览请求超时",
                command="查看草稿",
            ),
        }
    except Exception as e:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "草稿预览暂时不可用",
                command="查看草稿",
                error=e,
                log_context="get_batch_preview",
            ),
        }


async def keytao_recall_batch(
    platform: str,
    platform_id: str,
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
) -> Dict:
    """
    Recall (un-submit) the latest submitted batch, reverting it back to Draft.
    撤回最近一次提审，将批次状态恢复为草稿。
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()

    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    try:
        existing_claim = _draft_mutation_claims().get(platform, platform_id)
    except Exception as error:
        logger.error(
            "Failed to read recall claim: %s: %s",
            type(error).__name__,
            error,
        )
        return _locked_mutation_result(
            str(batch_id or ""),
            "无法读取上一次草稿操作的安全状态，本次未执行撤回。",
        )

    existing_recall_payload: Optional[Dict] = None
    existing_recall_fingerprint = ""
    reuse_existing_claim = False
    if existing_claim is not None:
        operation_kind = str(existing_claim.get("operationKind") or "")
        claim_payload = existing_claim.get("payload")
        claimed_batch_id = str((claim_payload or {}).get("batchId") or "")
        if operation_kind != "recall" or not isinstance(claim_payload, dict):
            return _locked_mutation_result(
                claimed_batch_id or str(batch_id or ""),
                "上一次草稿操作结果仍不确定；已锁定原操作，本次不会撤回其他批次。",
            )
        replay = _replay_resolved_mutation_claim(existing_claim)
        if replay is not None:
            return replay
        existing_recall_payload = claim_payload
        existing_recall_fingerprint = str(existing_claim.get("fingerprint") or "")
        claimed_version = claim_payload.get("contentVersion")
        if (
            not claimed_batch_id
            or not existing_recall_fingerprint
            or not isinstance(claimed_version, int)
            or isinstance(claimed_version, bool)
        ):
            return _locked_mutation_result(
                claimed_batch_id or str(batch_id or ""),
                "上一次撤回操作的安全记录不完整，本次不会撤回其他批次。",
            )
        recalled_snapshot = await keytao_list_draft_items(
            platform,
            platform_id,
            batch_id=claimed_batch_id,
        )
        if (
            recalled_snapshot.get("success")
            and str(recalled_snapshot.get("batchId") or "") == claimed_batch_id
            and str(recalled_snapshot.get("status") or "") == "Draft"
            and isinstance(recalled_snapshot.get("items"), list)
        ):
            applied = {
                "success": True,
                "alreadyApplied": True,
                "batchId": claimed_batch_id,
                "contentVersion": recalled_snapshot.get("contentVersion"),
                "items": recalled_snapshot.get("items") or [],
                "message": "上一次撤回已确认生效",
            }
            if recalled_snapshot.get("batchUrl"):
                applied["batchUrl"] = recalled_snapshot.get("batchUrl")
            applied = _inject_known_batch_url(applied, claimed_batch_id)
            if not _resolve_draft_mutation_claim(
                platform,
                platform_id,
                "recall",
                existing_recall_fingerprint,
                applied,
            ):
                return _locked_mutation_result(
                    claimed_batch_id,
                    "原撤回已核验，但结果无法保存；本次不会继续操作。",
                )
            return applied
        if batch_id:
            if (
                str(batch_id) != claimed_batch_id
                or expected_content_version != claimed_version
            ):
                return _locked_mutation_result(
                    claimed_batch_id,
                    "上一次撤回结果仍无法确认；已锁定原批次，不会撤回其他批次。",
                )
            reuse_existing_claim = True

    if not batch_id and existing_recall_payload is None:
        current_draft = await keytao_list_draft_items(platform, platform_id)
        if current_draft.get("not_bound"):
            return current_draft
        current_items = current_draft.get("items")
        if not current_draft.get("success") or not isinstance(current_items, list):
            return {
                **current_draft,
                "success": False,
                "message": "无法核验当前草稿，请先查看草稿后再撤回。",
            }
        if current_items:
            return {
                "success": False,
                "batchId": current_draft.get("batchId"),
                "batchUrl": current_draft.get("batchUrl"),
                "message": f"当前草稿已有 {len(current_items)} 条，暂不能撤回。请先提交或清空当前草稿。",
            }

    url = f"{KEYTAO_API_BASE}/api/bot/batches/recall"
    logger.info(f"[keytao_recall_batch] platform={platform} platformId={platform_id}")

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if not batch_id:
                response = await http_client.request_with_retries(
                    lambda: client.get(
                        url,
                        headers=get_bot_headers(
                            platform,
                            platform_id,
                            method="GET",
                            path="/api/bot/batches/recall",
                        ),
                        params={"platform": platform, "platformId": platform_id},
                    ),
                    method="GET",
                    url="/api/bot/batches/recall",
                )
                try:
                    data = response.json()
                except Exception:
                    if existing_recall_payload is not None:
                        return _locked_mutation_result(
                            str(existing_recall_payload.get("batchId") or ""),
                            "撤回核验接口返回异常；已锁定原批次，不会选择新的提交批次。",
                        )
                    return {"success": False, "message": f"API 返回异常（HTTP {response.status_code}）"}
                if not response.is_success:
                    if existing_recall_payload is not None:
                        return _locked_mutation_result(
                            str(existing_recall_payload.get("batchId") or ""),
                            "上一次撤回结果仍无法确认；已锁定原批次，不会选择新的提交批次。",
                        )
                    error_result = {
                        **data,
                        "success": False,
                        "message": data.get("message") or f"获取待撤回批次失败（HTTP {response.status_code}）",
                    }
                    _inject_batch_url(error_result)
                    return error_result
                preview_batch_id = str(data.get("batchId") or "")
                preview_version = data.get("contentVersion")
                if (
                    not preview_batch_id
                    or not isinstance(preview_version, int)
                    or isinstance(preview_version, bool)
                    or preview_version < 0
                ):
                    if existing_recall_payload is not None:
                        return _locked_mutation_result(
                            str(existing_recall_payload.get("batchId") or ""),
                            "撤回核验结果不完整；已锁定原批次，不会选择新的提交批次。",
                        )
                    return {"success": False, "message": "待撤回批次缺少可验证版本"}
                if existing_recall_payload is not None:
                    if (
                        preview_batch_id
                        != str(existing_recall_payload.get("batchId") or "")
                        or preview_version
                        != existing_recall_payload.get("contentVersion")
                    ):
                        return _locked_mutation_result(
                            str(existing_recall_payload.get("batchId") or ""),
                            "上一次撤回结果仍不确定；已锁定原批次，不会撤回新的提交批次。",
                        )
                preview_data = {
                    **data,
                    "success": False,
                    "requiresConfirmation": True,
                    "confirmationKind": "recallBatch",
                    "message": "即将撤回这个已提交批次并恢复为草稿",
                }
                _inject_batch_url(preview_data)
                return preview_data
            if (
                not isinstance(expected_content_version, int)
                or isinstance(expected_content_version, bool)
                or expected_content_version < 0
            ):
                return {"success": False, "message": "撤回确认缺少有效的批次版本"}
            request_data = {
                "platform": platform,
                "platformId": platform_id,
                "batchId": batch_id,
                "expectedContentVersion": expected_content_version,
            }
            claim_payload = {
                "batchId": str(batch_id),
                "contentVersion": int(expected_content_version),
            }
            claim_fingerprint = (
                existing_recall_fingerprint
                if reuse_existing_claim
                else None
            )
            if claim_fingerprint is None:
                try:
                    claim_fingerprint = _draft_mutation_claims().begin(
                        platform,
                        platform_id,
                        "recall",
                        claim_payload,
                    )
                except Exception as error:
                    logger.error(
                        "Failed to acquire recall claim: %s: %s",
                        type(error).__name__,
                        error,
                    )
                    claim_fingerprint = None
            if not claim_fingerprint:
                return _locked_mutation_result(
                    str(batch_id),
                    "另一个草稿操作正在核验，本次未执行撤回。",
                )
            request_body = _json_request_body(request_data)
            response = await http_client.request_with_retries(
                lambda: client.post(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path="/api/bot/batches/recall",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="POST",
                url="/api/bot/batches/recall",
            )
            try:
                data = response.json()
            except Exception:
                if batch_id:
                    uncertain = {
                        "success": False,
                        "uncertain": True,
                        "batchId": batch_id,
                        "message": render_remediation_reply(
                            "撤回结果无法确认；请求可能已经生效",
                            command="查看草稿",
                        ),
                    }
                    _inject_batch_url(uncertain)
                    return uncertain
                return {"success": False, "message": f"API 返回异常（HTTP {response.status_code}）"}

            logger.info(f"[keytao_recall_batch] status={response.status_code} success={data.get('success')}")
            data.setdefault("batchId", batch_id)
            if response.status_code == 409:
                stale = {
                    **data,
                    "success": False,
                    "staleConfirmation": True,
                    "message": data.get("message") or "待撤回批次已变化，原确认已失效",
                }
                _inject_batch_url(stale)
                if not _resolve_draft_mutation_claim(
                    platform,
                    platform_id,
                    "recall",
                    claim_fingerprint,
                    stale,
                ):
                    return _locked_mutation_result(
                        str(batch_id),
                        "撤回失败结果无法保存；不会操作其他批次。",
                    )
                return stale
            if response.status_code >= 500:
                data["success"] = False
                data["uncertain"] = True
                data["message"] = render_remediation_reply(
                    "撤回结果无法确认；请求可能已经生效",
                    command="查看草稿",
                )
            _inject_batch_url(data)
            if _definitive_mutation_response(response.status_code, data):
                if not _resolve_draft_mutation_claim(
                    platform,
                    platform_id,
                    "recall",
                    claim_fingerprint,
                    data,
                ):
                    return _locked_mutation_result(
                        str(batch_id),
                        render_remediation_reply(
                            "撤回结果无法保存；不会操作其他批次",
                            command="查看草稿",
                        ),
                    )
            elif response.status_code < 500:
                data["success"] = False
                data["uncertain"] = True
                data["message"] = render_remediation_reply(
                    "撤回接口未返回同步终态；已锁定原批次",
                    command="查看草稿",
                )
            return data

    except asyncio.CancelledError:
        if batch_id:
            logger.warning(
                "Recall cancelled with an unresolved request claim: %s",
                batch_id,
            )
        raise
    except httpx.TimeoutException:
        if batch_id:
            uncertain = {
                "success": False,
                "uncertain": True,
                "batchId": batch_id,
                "message": render_remediation_reply(
                    "撤回请求超时，结果可能已经生效",
                    command="查看草稿",
                ),
            }
            _inject_batch_url(uncertain)
            return uncertain
        if existing_recall_payload is not None:
            return _locked_mutation_result(
                str(existing_recall_payload.get("batchId") or ""),
                "撤回核验请求超时；已锁定原批次，不会选择新的提交批次。",
            )
        return {
            "success": False,
            "message": _draft_tool_failure(
                "撤回预检请求超时",
                command="查看草稿",
            ),
        }
    except Exception as e:
        if batch_id:
            uncertain = {
                "success": False,
                "uncertain": True,
                "batchId": batch_id,
                "message": render_remediation_reply(
                    "撤回结果无法确认",
                    command="查看草稿",
                ),
            }
            _inject_batch_url(uncertain)
            return uncertain
        if existing_recall_payload is not None:
            return _locked_mutation_result(
                str(existing_recall_payload.get("batchId") or ""),
                "撤回核验失败；已锁定原批次，不会选择新的提交批次。",
            )
        return {
            "success": False,
            "message": _draft_tool_failure(
                "撤回核验暂时不可用",
                command="查看草稿",
                error=e,
                log_context="recall_batch",
            ),
        }


async def keytao_list_draft_items(
    platform: str,
    platform_id: str,
    batch_id: Optional[str] = None,
    offset: int = 0,
    limit: int = 50,
) -> Dict:
    """
    List all PR items in the user's latest draft batch.

    ``offset``/``limit`` select the model-visible window in the harness; this
    function deliberately returns the full item set so deterministic item-set
    validation continues to consume full-fidelity server data.
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()

    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    if platform == "web-anon":
        return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}

    url = f"{KEYTAO_API_BASE}/api/bot/batches/latest-draft/items"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.get(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        method="GET",
                        path="/api/bot/batches/latest-draft/items",
                    ),
                    params={
                        "platform": platform,
                        "platformId": platform_id,
                        **({"batchId": batch_id} if batch_id else {}),
                    },
                ),
                method="GET",
                url="/api/bot/batches/latest-draft/items",
            )

            try:
                data = response.json()
            except Exception:
                logger.error(f"[keytao_list_draft_items] Non-JSON response ({response.status_code}): {response.text[:200]}")
                return {"success": False, "message": f"API 返回异常（HTTP {response.status_code}）"}

            if response.status_code == 404:
                return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}

            logger.info(f"[keytao_list_draft_items] status={response.status_code} count={data.get('count', 0)}")
            if data.get("success") and isinstance(data.get("items"), list):
                data["items"] = [enrich_pr_item_labels(item) for item in data["items"]]
                data["summary"] = compute_draft_summary(data["items"])
            _inject_batch_url(data)
            return data

    except httpx.TimeoutException:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "查看草稿请求超时",
                command="查看草稿",
            ),
        }
    except httpx.TransportError as e:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "查看草稿时网络暂时不可用",
                command="查看草稿",
                error=e,
                log_context="list_draft_items",
            ),
        }
    except Exception as e:
        return {
            "success": False,
            "message": _draft_tool_failure(
                "查看草稿暂时不可用",
                command="查看草稿",
                error=e,
                log_context="list_draft_items",
            ),
        }


def _normalized_pending_words(words: object) -> Optional[List[str]]:
    if not isinstance(words, list):
        return None
    normalized: List[str] = []
    for value in words:
        if not isinstance(value, str):
            return None
        word = unicodedata.normalize("NFKC", value).strip()
        if not word or len(word) > 50 or any(ch in word for ch in "\r\n\x00"):
            return None
        if word not in normalized:
            normalized.append(word)
    return normalized if 1 <= len(normalized) <= 50 else None


async def keytao_pending_items_by_words(
    platform: str,
    platform_id: str,
    words: List[str],
) -> Dict:
    """Read the actor's current draft and all discoverable Submitted items."""
    requested_words = _normalized_pending_words(words)
    if requested_words is None:
        return {
            "success": False,
            "complete": False,
            "message": "待审核词条查询需要 1–50 个完整词语",
        }
    api_base = get_keytao_url()
    if not get_bot_token():
        return {
            "success": False,
            "complete": False,
            "message": "喵喵配置错误：缺少服务访问凭据",
        }

    find_body = _json_request_body({
        "platform": platform,
        "platformId": platform_id,
    })

    async def find_actor() -> Optional[int]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    f"{api_base}/api/bot/user/find",
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path="/api/bot/user/find",
                        raw_body=find_body,
                    ),
                    content=find_body,
                ),
                method="POST",
                url="/api/bot/user/find",
                idempotent=True,
            )
            if response.status_code == 404:
                return None
            if response.status_code != 200:
                raise KeytaoApiError(
                    f"user find returned HTTP {response.status_code}"
                )
            payload = response.json()
            user = payload.get("user") if isinstance(payload, dict) else None
            actor_id = _safe_numeric_id(
                user.get("id") if isinstance(user, dict) else None
            )
            if payload.get("found") is not True or actor_id is None:
                raise KeytaoApiError("user find returned an incomplete actor")
            return actor_id

    try:
        draft_result, actor_id = await asyncio.gather(
            keytao_list_draft_items(platform, platform_id),
            find_actor(),
        )
        if actor_id is None:
            return {
                "success": True,
                "complete": True,
                "othersComplete": False,
                "bound": False,
                "notBound": True,
                "words": requested_words,
                "items": [],
            }
        if not draft_result.get("success") or not isinstance(
            draft_result.get("items"), list
        ):
            raise KeytaoApiError("current draft snapshot was incomplete")

        pending_items: List[Dict] = []
        others_complete = True
        requested_set = set(requested_words)
        draft_batch_id = str(draft_result.get("batchId") or "").strip()
        if draft_batch_id:
            draft_url = make_batch_url(draft_batch_id)
            for item in draft_result.get("items") or []:
                if not isinstance(item, dict):
                    continue
                item_word = str(item.get("word") or "").strip()
                old_word = str(item.get("oldWord") or item.get("old_word") or "").strip()
                if item_word not in requested_set and old_word not in requested_set:
                    continue
                pending_items.append({
                    "source": "draft",
                    "batchId": draft_batch_id,
                    "batchUrl": draft_url,
                    "batchStatus": "Draft",
                    "itemStatus": str(item.get("status") or "Draft"),
                    "action": str(item.get("action") or "Create"),
                    "word": item_word,
                    "oldWord": old_word,
                    "code": str(item.get("code") or "").strip().lower(),
                    "type": str(item.get("type") or "Phrase"),
                })

        candidate_batches: Dict[str, Dict] = {}
        async with httpx.AsyncClient(timeout=20.0) as client:
            for word in requested_words:
                page = 1
                while True:
                    response = await http_client.request_with_retries(
                        lambda page=page, word=word: client.get(
                            f"{api_base}/api/batches",
                            params={
                                "status": "Submitted",
                                "search": word,
                                "page": page,
                                "pageSize": 100,
                            },
                        ),
                        method="GET",
                        url="/api/batches",
                        idempotent=True,
                    )
                    if response.status_code != 200:
                        raise KeytaoApiError(
                            f"batch search returned HTTP {response.status_code}"
                        )
                    payload = response.json()
                    batches = payload.get("batches") if isinstance(payload, dict) else None
                    pagination = payload.get("pagination") if isinstance(payload, dict) else None
                    if not isinstance(batches, list) or not isinstance(pagination, dict):
                        raise KeytaoApiError("batch search returned an incomplete page")
                    total_pages = pagination.get("totalPages")
                    current_page = pagination.get("page")
                    if (
                        not isinstance(total_pages, int)
                        or isinstance(total_pages, bool)
                        or total_pages < 0
                        or total_pages > 100
                        or current_page != page
                    ):
                        raise KeytaoApiError("batch search pagination was incomplete")
                    for batch in batches:
                        creator = batch.get("creator") if isinstance(batch, dict) else None
                        candidate_id = _safe_path_segment(
                            batch.get("id") if isinstance(batch, dict) else None
                        )
                        creator_id = _safe_numeric_id(
                            creator.get("id") if isinstance(creator, dict) else None
                        )
                        if (
                            candidate_id
                            and creator_id is not None
                            and batch.get("status") == "Submitted"
                        ):
                            candidate_batches[candidate_id] = batch
                        else:
                            others_complete = False
                    if page >= total_pages:
                        break
                    page += 1

            other_details = 0
            for batch_id, candidate in candidate_batches.items():
                creator_id = _safe_numeric_id(candidate["creator"]["id"])
                own_batch = creator_id == actor_id
                if not own_batch:
                    if other_details >= 10:
                        others_complete = False
                        continue
                    other_details += 1
                try:
                    if own_batch:
                        response = await http_client.request_with_retries(
                            lambda batch_id=batch_id: client.get(
                                f"{api_base}/api/batches/{batch_id}"
                            ),
                            method="GET",
                            url="/api/batches/{id}",
                            idempotent=True,
                        )
                    else:
                        response = await client.get(f"{api_base}/api/batches/{batch_id}")
                    if response.status_code != 200:
                        raise KeytaoApiError(
                            f"batch detail returned HTTP {response.status_code}"
                        )
                    payload = response.json()
                    batch = payload.get("batch") if isinstance(payload, dict) else None
                    if (
                        not isinstance(batch, dict)
                        or str(batch.get("id") or "") != batch_id
                        or _safe_numeric_id(batch.get("creatorId")) != creator_id
                        or batch.get("status") != "Submitted"
                        or not isinstance(batch.get("pullRequests"), list)
                    ):
                        raise KeytaoApiError("batch detail did not match the actor/status claim")
                except Exception as error:
                    if own_batch:
                        raise
                    others_complete = False
                    logger.warning(
                        "[pending_items_by_words] Other submitted detail skipped: "
                        f"{type(error).__name__}"
                    )
                    continue
                batch_url = make_batch_url(batch_id)
                for item in batch["pullRequests"]:
                    if not isinstance(item, dict):
                        others_complete = False
                        continue
                    item_word = str(item.get("word") or "").strip()
                    old_word = str(item.get("oldWord") or "").strip()
                    if not item_word or not isinstance(item.get("status"), str):
                        others_complete = False
                    if (
                        item.get("status") != "Pending"
                        or item_word not in requested_set
                        and old_word not in requested_set
                    ):
                        continue
                    pending_items.append({
                        "source": "submitted" if own_batch else "others_submitted",
                        "batchId": batch_id,
                        "batchUrl": batch_url,
                        "batchStatus": "Submitted",
                        "itemStatus": "Pending",
                        "action": str(item.get("action") or "Create"),
                        "word": item_word,
                        "oldWord": old_word,
                        "code": str(item.get("code") or "").strip().lower(),
                        "type": str(item.get("type") or "Phrase"),
                    })

        trusted = trusted_pending_word_items(pending_items)
        others_complete = others_complete and len(trusted) == len(pending_items)
        trusted.sort(key=lambda item: (
            0 if item["source"] == "submitted" else 1,
            item["word"],
            item["code"],
            item["batchId"],
        ))
        return {
            "success": True,
            "complete": True,
            "othersComplete": others_complete,
            "bound": True,
            "words": requested_words,
            "items": trusted,
        }
    except (httpx.TimeoutException, httpx.TransportError, KeytaoApiError) as error:
        return {
            "success": False,
            "complete": False,
            "message": _draft_tool_failure(
                "暂时无法核验当前草稿和待审核批次",
                command="查看草稿",
                error=error,
                log_context="pending_items_by_words",
            ),
        }
    except Exception as error:
        return {
            "success": False,
            "complete": False,
            "message": _draft_tool_failure(
                "暂时无法核验当前草稿和待审核批次",
                command="查看草稿",
                error=error,
                log_context="pending_items_by_words",
            ),
        }


async def _pending_create_guard(
    platform: str,
    platform_id: str,
    items: List[Dict],
    *,
    duplicate_confirmed: bool,
    shown_others_submitted: Optional[List[Dict]] = None,
) -> Tuple[Optional[Dict], List[Dict]]:
    creates = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("action") or "Create") == "Create"
        and str(item.get("word") or "").strip()
    ]
    if not creates:
        return None, []
    words = list(OrderedDict.fromkeys(
        str(item.get("word") or "").strip() for item in creates
    ))
    pending = await keytao_pending_items_by_words(platform, platform_id, words)
    if pending.get("success") is not True or pending.get("complete") is not True:
        return {
            "success": False,
            "pendingFactsIncomplete": True,
            "message": pending.get("message")
            or "暂时无法核验待审核词条，本次未写入",
        }, []
    pending_items = trusted_pending_word_items(pending.get("items"))
    requested_pairs = {
        (
            str(item.get("word") or "").strip(),
            str(item.get("code") or "").strip().lower(),
        )
        for item in creates
    }
    shown_others = trusted_pending_word_items(shown_others_submitted)
    duplicates = [
        item for item in pending_items
        if item["source"] in {"submitted", "others_submitted"}
        and item["action"] == "Create"
        and (item["word"], item["code"]) in requested_pairs
        and item not in shown_others
    ]
    if duplicates and not duplicate_confirmed:
        return {
            "success": False,
            "requiresConfirmation": True,
            "localConfirmationRequired": True,
            "pendingDuplicateConfirmation": True,
            "message": "该词已在审核中，确认再提交一条相同词条吗？",
            "warnings": [{
                "warningType": "pending_submitted_duplicate",
                "word": item["word"],
                "code": item["code"],
                "batchUrl": item["batchUrl"],
            } for item in duplicates],
            "warnedCount": len(duplicates),
            "pendingItems": pending_items,
        }, pending_items
    return None, pending_items


async def _attach_pending_items(result: Dict, pending_items: List[Dict]) -> Dict:
    if pending_items:
        result["pendingItems"] = [dict(item) for item in pending_items]
    deleted = {
        (item["word"], item["code"], item["type"])
        for item in trusted_pending_word_items(pending_items)
        if item["source"] == "draft" and item["action"] == "Delete"
    }
    warnings = [
        warning for warning in result.get("warnings") or []
        if isinstance(warning, dict) and warning.get("warningType") == "multiple_code"
    ]
    words = list(dict.fromkeys(
        str((warning.get("item") or warning).get("word") or "").strip()
        for warning in warnings
        if isinstance(warning.get("item") or warning, dict)
    )) if deleted else []
    lookup = await _lookup_words_raw(words) if words and all(words) else {}
    results = lookup.get("results") if lookup.get("success") is True else None
    existing_by_word = {}
    if (
        isinstance(results, list) and len(results) == len(words)
        and all(
            isinstance(row, dict) and isinstance(row.get("word"), str)
            and row.get("success", True) is True
            for row in results
        )
        and {row.get("word") for row in results} == set(words)
    ):
        for row in results:
            if isinstance(row.get("phrases"), list):
                existing_by_word[row["word"]] = row["phrases"]
    for warning in warnings:
        warning.pop("existingCodesDeletedInDraft", None)
        item = warning.get("item") if isinstance(warning.get("item"), dict) else warning
        word = str(item.get("word") or "").strip()
        rows = existing_by_word.get(word)
        if rows and all(
            isinstance(row, dict)
            and row.get("word") == word
            and re.fullmatch(r"[a-z]{1,6}", str(row.get("code") or ""))
            and isinstance(row.get("type"), str)
            and (word, row.get("code"), row.get("type")) in deleted
            for row in rows
        ):
            warning["existingCodesDeletedInDraft"] = True
    return result


async def keytao_update_draft_item_weight(
    platform: str,
    platform_id: str,
    word: str,
    code: str,
    weight: int,
    *,
    batch_id: Optional[str] = None,
    snapshot: Optional[Dict] = None,
) -> Dict:
    """Update one exact server-known draft item through a CAS-bound route."""
    word = str(word or "").strip()
    code = str(code or "").strip().lower()
    if (
        not word
        or not code
        or not isinstance(weight, int)
        or isinstance(weight, bool)
    ):
        return {
            "success": False,
            "message": "权重调整需要完整的词条、编码和整数权重，本次未写入。",
        }

    requested_batch_id = str(batch_id or "").strip()
    if snapshot is None:
        snapshot = await keytao_list_draft_items(
            platform,
            platform_id,
            batch_id=requested_batch_id or None,
        )
    elif not isinstance(snapshot, dict):
        return {
            "success": False,
            "message": "草稿内容格式无效，本次未写入。",
        }
    if not snapshot.get("success"):
        return snapshot
    snapshot_batch_id = str(snapshot.get("batchId") or "").strip()
    if requested_batch_id and snapshot_batch_id != requested_batch_id:
        return {
            "success": False,
            "staleConfirmation": True,
            "message": "草稿批次已变化，本次未写入。",
        }
    matches = [
        item
        for item in snapshot.get("items", [])
        if isinstance(item, dict)
        and str(item.get("word") or "").strip() == word
        and str(item.get("code") or "").strip().lower() == code
    ]
    if len(matches) != 1:
        reason = "没有找到" if not matches else "找到多条"
        return {
            "success": False,
            "message": render_remediation_reply(
                f"草稿中{reason}“{word}” {code} 的唯一条目，本次未写入",
                command="查看草稿",
            ),
            "matchedCount": len(matches),
        }
    item = matches[0]
    phrase_type = str(item.get("type") or "").strip()
    base_weight = PHRASE_TYPE_BASE_WEIGHTS.get(phrase_type)
    if base_weight is None:
        return {
            "success": False,
            "message": f"草稿条目类型“{phrase_type or '未知'}”没有可验证的基础权重，本次未写入。",
        }
    if weight < base_weight:
        return {
            "success": False,
            "belowBaseWeight": True,
            "type": phrase_type,
            "baseWeight": base_weight,
            "requestedWeight": weight,
            "message": (
                f"{TYPE_LABELS[phrase_type]}的基础权重是 {base_weight}，"
                f"不能调整为 {weight}，也不会自动钳制；本次未写入。"
                "如需让它更靠前，请提高同码同类型中其他词条的权重。"
            ),
        }

    batch_id = snapshot_batch_id
    content_version = snapshot.get("contentVersion")
    item_id = item.get("id")
    if (
        not batch_id
        or not isinstance(content_version, int)
        or isinstance(content_version, bool)
        or content_version < 0
        or not str(item_id).isdigit()
    ):
        return {
            "success": False,
            "message": "草稿批次、版本或条目不完整，本次未写入。",
        }
    canonical_target = {
        "id": int(item_id),
        "word": word,
        "code": code,
        "action": str(item.get("action") or ""),
        "type": phrase_type,
        "weight": item.get("weight"),
    }
    path = f"/api/bot/pull-requests/{int(item_id)}"
    request_data = {
        "platform": platform,
        "platformId": platform_id,
        "batchId": batch_id,
        "expectedContentVersion": content_version,
        "expectedTarget": canonical_target,
        "weight": weight,
    }
    request_body = _json_request_body(request_data)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.request(
                    "PATCH",
                    f"{get_keytao_url()}{path}",
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="PATCH",
                        path=path,
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="PATCH",
                url=path,
            )
            try:
                data = response.json()
            except Exception:
                return {
                    "success": False,
                    "uncertain": True,
                    "batchId": batch_id,
                    "message": render_remediation_reply(
                        "权重调整结果无法确认；不要直接重试",
                        command="查看草稿",
                    ),
                }
            data.setdefault("batchId", batch_id)
            if response.status_code == 409:
                data.update({
                    "success": False,
                    "staleConfirmation": True,
                    "message": data.get("message") or "草稿条目或版本已变化，本次未写入。",
                })
            _inject_batch_url(data)
            return data
    except httpx.TimeoutException:
        return {
            "success": False,
            "uncertain": True,
            "batchId": batch_id,
            "message": render_remediation_reply(
                "权重调整请求超时；不要直接重试",
                command="查看草稿",
            ),
        }
    except httpx.TransportError as error:
        return {
            "success": False,
            "message": f"权重调整网络失败：{type(error).__name__}，本次结果未确认。",
        }


def _canonical_delete_target(item: Dict) -> Dict:
    return {
        "id": int(item.get("id")),
        "word": str(item.get("word") or ""),
        "code": str(item.get("code") or ""),
        "action": str(item.get("action") or ""),
        "type": str(item.get("type") or ""),
    }


async def _prepare_delete_targets(
    platform: str,
    platform_id: str,
    ids: List[int],
    *,
    batch_id: Optional[str] = None,
) -> Dict:
    snapshot = await keytao_list_draft_items(
        platform,
        platform_id,
        batch_id=batch_id,
    )
    if not snapshot.get("success"):
        return snapshot
    current_batch_id = str(snapshot.get("batchId") or "")
    content_version = snapshot.get("contentVersion")
    if (
        not current_batch_id
        or not isinstance(content_version, int)
        or isinstance(content_version, bool)
        or content_version < 0
    ):
        return _inject_known_batch_url(
            {"success": False, "message": "草稿版本不完整"},
            current_batch_id,
        )
    if batch_id and current_batch_id != str(batch_id):
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "message": "草稿查询返回了不同批次，已停止删除",
            "batchId": current_batch_id,
        }, current_batch_id)
    items_by_id = {
        int(item["id"]): item
        for item in snapshot.get("items", [])
        if isinstance(item, dict)
        and isinstance(item.get("id"), (int, str))
        and str(item.get("id")).isdigit()
    }
    requested_ids = list(dict.fromkeys(int(item_id) for item_id in ids))
    missing_ids = [item_id for item_id in requested_ids if item_id not in items_by_id]
    if missing_ids:
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "message": f"草稿条目已变化，找不到 ID：{missing_ids}",
        }, current_batch_id)
    targets = [_canonical_delete_target(items_by_id[item_id]) for item_id in requested_ids]
    digest_payload = {
        "batchId": current_batch_id,
        "contentVersion": content_version,
        "targets": targets,
    }
    digest = hashlib.sha256(json.dumps(
        digest_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    preview = {
        "success": True,
        "batchId": current_batch_id,
        "contentVersion": content_version,
        "targets": targets,
        "targetDigest": digest,
    }
    _inject_batch_url(preview)
    return preview


def _locked_mutation_result(batch_id: str, message: str) -> Dict:
    return _inject_known_batch_url({
        "success": False,
        "uncertain": True,
        "batchId": batch_id,
        "message": render_remediation_reply(
            message.rstrip() + "；网站状态核对属于站外操作",
            command="放弃不确定操作",
        ),
    }, batch_id)


def _resolve_draft_mutation_claim(
    platform: str,
    platform_id: str,
    operation_kind: str,
    fingerprint: str,
    result: Dict,
) -> bool:
    try:
        return _draft_mutation_claims().resolve(
            platform,
            platform_id,
            operation_kind,
            fingerprint,
            result,
        )
    except Exception as error:
        logger.error(
            "Failed to resolve draft mutation claim %s: %s: %s",
            operation_kind,
            type(error).__name__,
            error,
        )
        return False


def _replay_resolved_mutation_claim(claim: Dict) -> Optional[Dict]:
    """Return a cached final response without issuing another write."""
    if str(claim.get("status") or "") != "resolved":
        return None
    result = claim.get("result")
    if not isinstance(result, dict):
        return None
    replay = dict(result)
    replay["replayedResolvedMutation"] = True
    payload = claim.get("payload") if isinstance(claim.get("payload"), dict) else {}
    return _inject_known_batch_url(
        replay,
        str(replay.get("batchId") or payload.get("batchId") or ""),
    )


def _definitive_mutation_response(status_code: int, data: Dict) -> bool:
    """Accept only synchronous JSON terminal responses for claim resolution."""
    if 200 <= status_code < 300:
        return status_code != 202 and isinstance(data.get("success"), bool)
    return 400 <= status_code < 500


async def _resolve_existing_delete_claim(
    platform: str,
    platform_id: str,
    requested_ids: List[int],
    batch_id: Optional[str],
) -> tuple[Optional[Dict], Optional[str]]:
    """Resolve an earlier uncertain delete without selecting any new targets."""
    try:
        claim = _draft_mutation_claims().get(platform, platform_id)
    except Exception as error:
        logger.error(
            "Failed to read delete claim: %s: %s",
            type(error).__name__,
            error,
        )
        return _locked_mutation_result(
            str(batch_id or ""),
            "无法读取上一次删除操作的安全状态，本次未执行删除。",
        ), None
    if claim is None:
        return None, None

    if str(claim.get("operationKind") or "") != "delete":
        payload = claim.get("payload") if isinstance(claim, dict) else None
        result = claim.get("result") if isinstance(claim, dict) else None
        if (
            str(claim.get("operationKind") or "") == "recall"
            and str(claim.get("status") or "") == "resolved"
            and isinstance(payload, dict)
            and isinstance(result, dict)
            and str(payload.get("batchId") or "") == str(batch_id or "")
            and result.get("success") is True
            and str(result.get("batchId") or "") == str(batch_id or "")
        ):
            return None, None
        return _locked_mutation_result(
            str((payload or {}).get("batchId") or batch_id or ""),
            "上一次草稿操作结果仍不确定；已锁定原操作，本次不会删除新目标。",
        ), None

    replay = _replay_resolved_mutation_claim(claim)
    if replay is not None:
        return replay, None

    payload = claim.get("payload") if isinstance(claim, dict) else None
    fingerprint = str(claim.get("fingerprint") or "") if isinstance(claim, dict) else ""
    claimed_batch_id = str((payload or {}).get("batchId") or "")
    claimed_version = (payload or {}).get("contentVersion")
    claimed_targets = (payload or {}).get("targets")
    claimed_ids = (payload or {}).get("ids")
    if (
        not claimed_batch_id
        or not fingerprint
        or not isinstance(claimed_version, int)
        or isinstance(claimed_version, bool)
        or not isinstance(claimed_targets, list)
        or not isinstance(claimed_ids, list)
    ):
        return _locked_mutation_result(
            claimed_batch_id or str(batch_id or ""),
            "上一次删除操作的安全记录不完整，本次未执行删除。",
        ), None

    snapshot = await keytao_list_draft_items(
        platform,
        platform_id,
        batch_id=claimed_batch_id,
    )
    if (
        not snapshot.get("success")
        or str(snapshot.get("batchId") or "") != claimed_batch_id
        or str(snapshot.get("status") or "") != "Draft"
        or not isinstance(snapshot.get("items"), list)
    ):
        return _locked_mutation_result(
            claimed_batch_id,
            "上一次删除结果仍无法确认；已锁定原批次，不会改动新的草稿目标。",
        ), None

    current_targets = []
    for item in snapshot.get("items") or []:
        if not isinstance(item, dict) or not str(item.get("id") or "").isdigit():
            return _locked_mutation_result(
                claimed_batch_id,
                "草稿核验结果不完整；已锁定原批次，不会继续删除。",
            ), None
        current_targets.append(_canonical_delete_target(item))
    current_by_id = {target["id"]: target for target in current_targets}
    normalized_claimed_ids = [
        int(item_id)
        for item_id in claimed_ids
        if isinstance(item_id, int)
        and not isinstance(item_id, bool)
        and item_id > 0
    ]
    if len(normalized_claimed_ids) != len(claimed_ids):
        return _locked_mutation_result(
            claimed_batch_id,
            "上一次删除目标记录不完整，本次未执行删除。",
        ), None

    if all(item_id not in current_by_id for item_id in normalized_claimed_ids):
        result = {
            "success": True,
            "alreadyApplied": True,
            "batchId": claimed_batch_id,
            "successCount": len(normalized_claimed_ids),
            "draftItems": snapshot.get("items") or [],
            "message": "上一次删除已确认生效",
        }
        batch_url = snapshot.get("batchUrl")
        if batch_url:
            result["batchUrl"] = batch_url
        result = _inject_known_batch_url(result, claimed_batch_id)
        if not _resolve_draft_mutation_claim(
            platform,
            platform_id,
            "delete",
            fingerprint,
            result,
        ):
            return _locked_mutation_result(
                claimed_batch_id,
                "原删除已核验，但结果无法保存；本次不会继续删除。",
            ), None
        return result, None

    current_claimed_targets = [
        current_by_id.get(item_id)
        for item_id in normalized_claimed_ids
    ]
    same_unchanged_snapshot = bool(
        snapshot.get("contentVersion") == claimed_version
        and current_claimed_targets == claimed_targets
    )
    same_retry_target = bool(
        str(batch_id or "") == claimed_batch_id
        and list(requested_ids) == normalized_claimed_ids
    )
    if same_unchanged_snapshot and same_retry_target:
        return None, fingerprint

    return _locked_mutation_result(
        claimed_batch_id,
        "上一次删除结果仍不确定；已锁定原批次和原目标，不会删除变化后的内容。",
    ), None


def _begin_delete_claim(
    platform: str,
    platform_id: str,
    batch_id: str,
    content_version: int,
    target_digest: str,
    targets: List[Dict],
    ids: List[int],
) -> Optional[str]:
    payload = {
        "batchId": batch_id,
        "contentVersion": content_version,
        "targetDigest": target_digest,
        "targets": targets,
        "ids": ids,
    }
    try:
        store = _draft_mutation_claims()
        fingerprint = store.begin(
            platform,
            platform_id,
            "delete",
            payload,
        )
        if fingerprint:
            return fingerprint
        existing = store.get(platform, platform_id)
        existing_payload = (
            existing.get("payload")
            if isinstance(existing, dict)
            and isinstance(existing.get("payload"), dict)
            else {}
        )
        existing_result = (
            existing.get("result")
            if isinstance(existing, dict)
            and isinstance(existing.get("result"), dict)
            else {}
        )
        if (
            isinstance(existing, dict)
            and existing.get("status") == "resolved"
            and existing.get("operationKind") == "recall"
            and existing_payload.get("batchId") == batch_id
            and existing_result.get("success") is True
            and existing_result.get("batchId") == batch_id
        ):
            payload["continuation"] = "recall_clear"
            return store.transition_resolved(
                platform,
                platform_id,
                "recall",
                str(existing.get("fingerprint") or ""),
                "delete",
                payload,
            )
        return None
    except Exception as error:
        logger.error(
            "Failed to acquire delete claim: %s: %s",
            type(error).__name__,
            error,
        )
        return None


async def keytao_remove_draft_item(
    platform: str,
    platform_id: str,
    pr_id: int,
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    expected_target_digest: str = "",
    expected_targets: Optional[List[Dict]] = None,
) -> Dict:
    """
    Remove a specific PR item from the user's draft batch
    从用户草稿批次中删除指定的词条条目

    Args:
        platform: Platform type ('qq' or 'telegram')
        platform_id: User's platform ID
        pr_id: The numeric ID of the PR to delete (obtainable from keytao_list_draft_items)
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()

    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    safe_pr_id = _safe_numeric_id(pr_id)
    if safe_pr_id is None:
        logger.error(f"[keytao_remove_draft_item] rejected invalid PR id: {pr_id!r}")
        return {"success": False, "message": f"条目 ID 非法：{pr_id}，必须是正整数"}
    pr_id = safe_pr_id

    existing_claim_result, reusable_claim_fingerprint = await _resolve_existing_delete_claim(
        platform,
        platform_id,
        [pr_id],
        batch_id,
    )
    if existing_claim_result is not None:
        return existing_claim_result

    preview = await _prepare_delete_targets(
        platform,
        platform_id,
        [pr_id],
        batch_id=batch_id,
    )
    if not preview.get("success"):
        return preview
    if not expected_target_digest:
        return {
            **preview,
            "success": False,
            "requiresConfirmation": True,
            "confirmationKind": "deleteTargets",
            "message": "删除会永久移除以下草稿条目，请核对完整目标",
        }
    if (
        batch_id != preview.get("batchId")
        or expected_content_version != preview.get("contentVersion")
        or expected_target_digest != preview.get("targetDigest")
        or expected_targets != preview.get("targets")
    ):
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "message": "删除目标或草稿版本已变化，旧确认已失效",
        }, str(preview.get("batchId") or batch_id or ""))

    claim_fingerprint = reusable_claim_fingerprint or _begin_delete_claim(
        platform,
        platform_id,
        str(batch_id or ""),
        int(expected_content_version),
        expected_target_digest,
        expected_targets or [],
        [pr_id],
    )
    if not claim_fingerprint:
        return _locked_mutation_result(
            str(batch_id or ""),
            "另一个草稿操作正在核验，本次未执行删除。",
        )

    url = f"{KEYTAO_API_BASE}/api/bot/pull-requests/{pr_id}"
    request_data = {
        "platform": platform,
        "platformId": platform_id,
        "batchId": batch_id,
        "expectedContentVersion": expected_content_version,
        "expectedTargets": expected_targets,
    }
    request_body = _json_request_body(request_data)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.request(
                    "DELETE",
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="DELETE",
                        path=f"/api/bot/pull-requests/{pr_id}",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="DELETE",
                url=f"/api/bot/pull-requests/{pr_id}",
            )

            try:
                data = response.json()
            except Exception:
                logger.error(f"[keytao_remove_draft_item] Non-JSON response ({response.status_code}): {response.text[:200]}")
                uncertain = {
                    "success": False,
                    "uncertain": True,
                    "batchId": batch_id,
                    "message": render_remediation_reply(
                        "删除结果无法确认；请求可能已经生效",
                        command="查看草稿",
                    ),
                }
                _inject_batch_url(uncertain)
                return uncertain

            logger.info(f"[keytao_remove_draft_item] PR#{pr_id} status={response.status_code}")
            data.setdefault("batchId", batch_id)
            if response.status_code == 409:
                stale = {
                    **data,
                    "success": False,
                    "staleConfirmation": True,
                    "message": data.get("message") or "删除目标已变化，原确认已失效",
                }
                _inject_batch_url(stale)
                if not _resolve_draft_mutation_claim(
                    platform,
                    platform_id,
                    "delete",
                    claim_fingerprint,
                    stale,
                ):
                    return _locked_mutation_result(
                        str(batch_id or ""),
                        "删除失败结果无法保存；不会操作其他批次。",
                    )
                return stale
            if response.status_code >= 500:
                data["success"] = False
                data["uncertain"] = True
                data["message"] = render_remediation_reply(
                    "删除结果无法确认；请求可能已经生效",
                    command="查看草稿",
                )
            if data.get("success"):
                snapshot = await _fetch_draft_snapshot(
                    platform, platform_id, str(data.get("batchId") or batch_id or "") or None
                )
                if snapshot is not None:
                    data["draft_snapshot"] = snapshot
            _inject_batch_url(data)
            if _definitive_mutation_response(response.status_code, data):
                if not _resolve_draft_mutation_claim(
                    platform,
                    platform_id,
                    "delete",
                    claim_fingerprint,
                    data,
                ):
                    return _locked_mutation_result(
                        str(batch_id or ""),
                        render_remediation_reply(
                            "删除结果无法保存；不会操作其他批次",
                            command="查看草稿",
                        ),
                    )
            elif response.status_code < 500:
                data["success"] = False
                data["uncertain"] = True
                data["message"] = render_remediation_reply(
                    "删除接口未返回同步终态；已锁定原批次",
                    command="查看草稿",
                )
            return data

    except asyncio.CancelledError:
        logger.warning(
            "Delete draft item cancelled with an unresolved request claim: %s",
            batch_id,
        )
        raise
    except httpx.TimeoutException:
        uncertain = {
            "success": False,
            "uncertain": True,
            "batchId": batch_id,
            "message": render_remediation_reply(
                "删除请求超时，结果可能已经生效",
                command="查看草稿",
            ),
        }
        _inject_batch_url(uncertain)
        return uncertain
    except Exception as e:
        logger.error(f"Remove draft item error: {e}")
        uncertain = {
            "success": False,
            "uncertain": True,
            "batchId": batch_id,
            "message": render_remediation_reply(
                "删除结果无法确认",
                command="查看草稿",
            ),
        }
        _inject_batch_url(uncertain)
        return uncertain


# Tool definitions for OpenAI Function Calling
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "keytao_create_phrase",
            "description": (
                "创建、修改或删除键道词条。新词相对现有词的前后位置也调用本工具，code 传参照词所在编码；"
                "执行器会根据同码标记、服务端候选链和占用快照决定顺延、后续空位或同码权重。"
                "信息性单条重码由程序绑定服务端票据自动确认一次，其他警告保留确认流程。自动追加到草稿批次。"
                "注意：把已有词条迁移到其他分类（如补充词条→词组）不能用 Change，必须改用 keytao_batch_add_to_draft 成对传入 Delete(原分类)+Create(目标分类)。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {
                        "type": "string",
                        "description": "要操作的词条内容（中文词组）"
                    },
                    "code": {
                        "type": "string",
                        "description": "键道输入法编码（纯字母）"
                    },
                    "action": {
                        "type": "string",
                        "enum": ["Create", "Change", "Delete"],
                        "description": "操作类型：Create（创建）、Change（修改）、Delete（删除），默认为 Create"
                    },
                    "old_word": {
                        "type": "string",
                        "description": "【Change 操作必填，不传会被后端拒绝】修改前的原词条内容。必须先调用 keytao_lookup_by_codes_batch 查出该编码当前的词，再将查询结果填入此字段。例如：lookup 返回 fpnm 当前词为\"防粘\"，则 old_word=\"防粘\"，word=\"防黏\"。"
                    },
                    "type": {
                        "type": "string",
                        "enum": ["Single", "Phrase", "Supplement", "Symbol", "Link", "CSS", "CSSSingle", "English"],
                        "description": "词条类型。用户明确指定类型时必须传：声笔笔=CSS，声笔笔单字=CSSSingle，词组=Phrase，单字=Single，补充=Supplement，符号=Symbol，链接=Link，英文=English。Change/Delete 若不传会默认词组，可能改错词库。"
                    },
                    "remark": {
                        "type": "string",
                        "description": "可选的备注说明"
                    },
                    "confirmed": {
                        "type": "boolean",
                        "description": "仅供程序回放已保存的精确服务端确认状态；模型不得设置。默认false"
                    }
                },
                "required": ["word", "code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_submit_batch",
            "description": '提交当前草稿批次进行审核。仅当用户明确说"提交"、"提审"、"发起审核"、"submit"时才调用，不得因"确认"、"好"、"是"等模糊词而触发。',
            "parameters": {
                "type": "object",
                "properties": {
                    "confirmed": {
                        "type": "boolean",
                        "description": "⚠️ 重要：当提交返回重码警告（requiresConfirmation=true）后，用户确认时必须设置为true。默认false"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_list_draft_items",
            "description": "查看当前草稿批次中所有待审词条。用于用户询问草稿内容、想确认已添加了哪些词条时调用。返回条目列表包含 id、词条、编码、操作类型。",
            "parameters": {
                "type": "object",
                "properties": {
                    "batch_id": {
                        "type": "string",
                        "description": "可选：要查看的批次编号，必须是本轮工具结果里出现过的 batchId；不传表示当前草稿"
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "可选：模型可见分页起点，从 0 开始；默认 0"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "可选：模型可见分页条数，最多 50；默认 50"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_remove_draft_item",
            "description": "从草稿批次中删除指定词条。用于用户要撤销、取消或删除某个已添加的词条时调用。需要先用 keytao_list_draft_items 获取条目 ID。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pr_id": {
                        "type": "integer",
                        "description": "要删除的条目 ID（从 keytao_list_draft_items 返回的 items[].id 获取）"
                    }
                },
                "required": ["pr_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_update_draft_item_weight",
            "description": (
                "调整草稿中一个已存在词条的权重。必须先调用 keytao_list_draft_items，"
                "并且只能使用其返回的唯一 word/code；工具会再次读取快照并以版本号和"
                "完整目标做 CAS 校验。权重低于类型基础值时拒绝，不会自动钳制。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {"type": "string", "description": "草稿中的完整词条"},
                    "code": {"type": "string", "description": "草稿中的完整编码"},
                    "weight": {"type": "integer", "description": "目标整数权重"},
                },
                "required": ["word", "code", "weight"],
            },
        },
    }
]


async def _replan_intra_batch_create_collisions(
    platform: str,
    platform_id: str,
    items: List[Dict],
    *,
    batch_id: Optional[str],
    allow_same_code: bool,
) -> Dict:
    """Move later-priority Creates off duplicate short codes before any write."""
    normalized = [_normalize_draft_item_for_request(item) for item in items]
    creates_by_code: "OrderedDict[str, List[tuple[int, Dict]]]" = OrderedDict()
    for index, item in enumerate(normalized):
        if str(item.get("action") or "Create") != "Create":
            continue
        word = str(item.get("word") or "").strip()
        code = str(item.get("code") or "").strip().lower()
        if word and code:
            creates_by_code.setdefault(code, []).append((index, item))
    collisions = {
        code: grouped
        for code, grouped in creates_by_code.items()
        if len(grouped) > 1 and len(code) < 6
    }
    if not collisions or allow_same_code is True:
        return {"success": True, "items": normalized, "replanned": False}

    collision_words = tuple(dict.fromkeys(
        str(item.get("word") or "").strip()
        for grouped in collisions.values()
        for _index, item in grouped
    ))
    encoded_results = await asyncio.gather(*(
        _fetch_encode_candidates(word)
        for word in collision_words
    ))
    candidate_codes_by_word: Dict[str, List[str]] = {}
    for word, encoding in zip(collision_words, encoded_results):
        candidate_codes = _clean_code_list(encoding.get("candidateCodes"))
        if not encoding.get("success") or not candidate_codes:
            return {
                "success": False,
                "message": f"无法核验「{word}」的后续候选编码，本批未写入",
            }
        candidate_codes_by_word[word] = candidate_codes

    snapshot_codes = list(dict.fromkeys(
        code
        for candidate_codes in candidate_codes_by_word.values()
        for code in candidate_codes
    ))
    occupancy_result, draft_snapshot = await asyncio.gather(
        _lookup_codes_raw(snapshot_codes),
        (
            _fetch_draft_snapshot(platform, platform_id, batch_id)
            if batch_id
            else asyncio.sleep(0, result={"count": 0, "items": [], "summary": {}})
        ),
    )
    raw_results = occupancy_result.get("results")
    if not occupancy_result.get("success") or not isinstance(raw_results, list):
        return {
            "success": False,
            "message": "无法取得同批候选的服务端占用快照，本批未写入",
        }
    phrases_by_code: Dict[str, List[Dict]] = {}
    for result in raw_results:
        if not isinstance(result, dict):
            return {
                "success": False,
                "message": "同批候选占用快照不完整，本批未写入",
            }
        code = str(result.get("code") or "").strip().lower()
        phrases = result.get("phrases")
        if code and isinstance(phrases, list) and code not in phrases_by_code:
            phrases_by_code[code] = phrases
    if any(code not in phrases_by_code for code in snapshot_codes):
        return {
            "success": False,
            "message": "同批候选占用快照不完整，本批未写入",
        }
    if not isinstance(draft_snapshot, dict) or not isinstance(
        draft_snapshot.get("items"), list
    ):
        return {
            "success": False,
            "message": "无法取得当前草稿占用快照，本批未写入",
        }

    occupied_codes = {
        code for code, phrases in phrases_by_code.items() if phrases
    }
    for draft_item in draft_snapshot["items"]:
        if not isinstance(draft_item, dict):
            return {
                "success": False,
                "message": "当前草稿占用快照不完整，本批未写入",
            }
        if str(draft_item.get("action") or "") in {"Create", "Change"}:
            draft_code = str(draft_item.get("code") or "").strip().lower()
            if draft_code:
                occupied_codes.add(draft_code)

    effective = [dict(item) for item in normalized]
    reserved_counts: Dict[str, int] = {}
    for item in effective:
        if str(item.get("action") or "Create") == "Create":
            code = str(item.get("code") or "").strip().lower()
            if code:
                reserved_counts[code] = reserved_counts.get(code, 0) + 1

    changes: List[tuple[str, str, str]] = []
    for collision_code, grouped in collisions.items():
        grouped_words = [
            str(item.get("word") or "").strip()
            for _index, item in grouped
        ]
        ranking_entries = [
            {
                "word": word,
                "code": collision_code,
                "type": str(item.get("type") or "Phrase"),
                "weight": priority,
            }
            for priority, ((_index, item), word) in enumerate(
                zip(grouped, grouped_words)
            )
        ]
        ranking = await rank_code_chain_by_commonness(
            ranking_entries,
            tie_break_words=grouped_words,
        )
        proposed = ranking.get("proposedOrder") if isinstance(ranking, dict) else None
        priority_words = [
            str(entry.get("word") or "").strip()
            for entry in proposed
            if isinstance(entry, dict)
        ] if isinstance(proposed, list) else []
        if (
            len(priority_words) != len(grouped_words)
            or set(priority_words) != set(grouped_words)
        ):
            priority_words = grouped_words
        index_by_word = {
            str(item.get("word") or "").strip(): index
            for index, item in grouped
        }
        for word in priority_words[1:]:
            item_index = index_by_word[word]
            candidate_codes = candidate_codes_by_word[word]
            if collision_code not in candidate_codes:
                return {
                    "success": False,
                    "message": f"{collision_code} 不在「{word}」的当前候选链中，本批未写入",
                }
            reserved_counts[collision_code] -= 1
            collision_position = candidate_codes.index(collision_code)
            next_code = next(
                (
                    code
                    for code in candidate_codes[collision_position + 1:]
                    if (
                        len(code) == 6
                        or (
                            code not in occupied_codes
                            and reserved_counts.get(code, 0) == 0
                        )
                    )
                ),
                "",
            )
            if not next_code:
                reserved_counts[collision_code] += 1
                return {
                    "success": False,
                    "message": (
                        f"「{word}」在 {collision_code} 后没有已核验空位；"
                        "请明确是否同码，本批未写入"
                    ),
                }
            effective[item_index]["code"] = next_code
            reserved_counts[next_code] = reserved_counts.get(next_code, 0) + 1
            changes.append((word, collision_code, next_code))

    if not changes:
        return {"success": True, "items": normalized, "replanned": False}
    change_copy = "；".join(
        f"「{word}」{old_code}→{new_code}"
        for word, old_code, new_code in changes
    )
    return {
        "success": True,
        "items": effective,
        "replanned": True,
        "line": f"已调整：{change_copy}（同批短码不重码）",
    }


async def keytao_batch_add_to_draft(
    platform: str,
    platform_id: str,
    items: List[Dict],
    batch_id: Optional[str] = None,
    confirmed: bool = False,
    expected_content_version: Optional[int] = None,
    expected_warning_digest: str = "",
    preview_only: bool = False,
    _allow_same_code: bool = False,
    _pending_submitted_confirmed: bool = False,
    _shown_others_submitted: Optional[List[Dict]] = None,
) -> Dict:
    """Guard every model/deterministic batch Create at the shared sink."""
    guard, pending_items = await _pending_create_guard(
        platform,
        platform_id,
        items,
        duplicate_confirmed=_pending_submitted_confirmed is True,
        shown_others_submitted=_shown_others_submitted,
    )
    if guard is not None:
        return guard
    result = await _keytao_batch_add_to_draft_after_pending_check(
        platform,
        platform_id,
        items,
        batch_id=batch_id,
        confirmed=confirmed,
        expected_content_version=expected_content_version,
        expected_warning_digest=expected_warning_digest,
        preview_only=preview_only,
        _allow_same_code=_allow_same_code,
    )
    return await _attach_pending_items(result, pending_items)


async def _keytao_batch_add_to_draft_after_pending_check(
    platform: str,
    platform_id: str,
    items: List[Dict],
    batch_id: Optional[str] = None,
    confirmed: bool = False,
    expected_content_version: Optional[int] = None,
    expected_warning_digest: str = "",
    preview_only: bool = False,
    _allow_same_code: bool = False,
) -> Dict:
    """
    Batch add word entries to draft (tolerant mode).
    The first call is a complete read-only preview. Any confirmed write must
    carry the exact batch, content version, and warning digest from the server.

    Args:
        platform: Platform type ('qq' or 'telegram')
        platform_id: User's platform ID
        items: List of dicts with keys: word, code, action (optional), type (optional), remark (optional)
        batch_id: Optional existing draft batch ID
        confirmed: Whether the exact server preview ticket is being confirmed

    Returns:
        dict with successCount, failedCount, skippedCount, failed[], skipped[], draftItems[], draftTotal
    """
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()

    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    if not batch_id:
        try:
            batch_id = await get_latest_draft_batch(platform, platform_id)
        except UserNotFoundError:
            return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}
    absence_baseline = not batch_id
    # A missing draft batch is no longer an error: the server creates one on
    # demand for the first write.  Only a confirmed ticket must still name the
    # exact batch it was issued against.
    if confirmed and not batch_id:
        return _inject_known_batch_url({
            "success": False,
            "message": "批量添加确认缺少目标批次，已停止执行",
        }, batch_id)
    if confirmed and (
        not isinstance(expected_content_version, int)
        or isinstance(expected_content_version, bool)
        or expected_content_version < 0
        or not re.fullmatch(r"[0-9a-f]{64}", expected_warning_digest)
    ):
        return _inject_known_batch_url({
            "success": False,
            "message": "批量添加确认内容不完整",
        }, batch_id)

    collision_plan = await _replan_intra_batch_create_collisions(
        platform,
        platform_id,
        items,
        batch_id=batch_id,
        allow_same_code=_allow_same_code is True,
    )
    if not collision_plan.get("success"):
        return _inject_known_batch_url({
            "success": False,
            "collisionBlocked": True,
            "message": collision_plan.get("message") or "同批短码冲突无法安全调整，本批未写入",
        }, batch_id)
    items = collision_plan.get("items") or []
    collision_replanned = collision_plan.get("replanned") is True
    collision_replan_line = str(collision_plan.get("line") or "").strip()
    if collision_replanned:
        # Even a caller presenting an old confirmed ticket must see and confirm
        # the changed exact set. This invocation can only mint a new preview.
        confirmed = False
        preview_only = True
        expected_content_version = None
        expected_warning_digest = ""

    valid_items, validation_failed = await _split_items_by_code_validation(items)
    if validation_failed and not valid_items:
        result = {
            "success": False,
            "message": f"{len(validation_failed)} 条编码校验失败，未写入草稿",
            "batchId": batch_id,
            "batchUrl": make_batch_url(batch_id),
            "successCount": 0,
            "failedCount": len(validation_failed),
            "skippedCount": 0,
            "failed": validation_failed,
            "skipped": [],
            "draftItems": [],
            "draftTotal": 0,
        }
        snapshot = await _fetch_draft_snapshot(platform, platform_id, batch_id)
        if snapshot is not None:
            result["draft_snapshot"] = snapshot
            result["draftItems"] = snapshot.get("items", [])
            result["draftTotal"] = snapshot.get("count", 0)
        return result

    gap_block = await _gap_fill_guard(platform, platform_id, valid_items, batch_id)
    if gap_block is not None:
        return gap_block

    url = f"{KEYTAO_API_BASE}/api/bot/pull-requests/batch-draft"
    request_data = {
        "platform": platform,
        "platformId": platform_id,
        "batchId": batch_id,
        "confirmed": confirmed,
        "previewOnly": preview_only,
        **(
            {
                "expectedContentVersion": expected_content_version,
                "expectedWarningDigest": expected_warning_digest,
            }
            if confirmed
            else {}
        ),
        "items": [
            {**{k: v for k, v in item.items() if k != "old_word"},
             **({"oldWord": item["old_word"]} if "old_word" in item else {})}
            for item in valid_items
        ],
    }

    logger.info(
        f"[keytao_batch_add_to_draft] Sending {len(valid_items)} items to batch-draft "
        f"({len(validation_failed)} validation failures)"
    )
    request_body = _json_request_body(request_data)

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path="/api/bot/pull-requests/batch-draft",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="POST",
                url="/api/bot/pull-requests/batch-draft",
                idempotent=preview_only,
            )
            try:
                data = response.json()
            except Exception:
                result = {
                    "success": False,
                    "message": f"API 返回异常（HTTP {response.status_code}）",
                }
                if confirmed:
                    result.update({
                        "uncertain": True,
                        "message": render_remediation_reply(
                            "批量添加结果无法确认；请求可能已经生效",
                            command="查看草稿",
                        ),
                    })
                return _inject_known_batch_url(result, batch_id)

            logger.info(
                f"[keytao_batch_add_to_draft] status={response.status_code} "
                f"success={data.get('successCount',0)} failed={data.get('failedCount',0)}"
            )
            # Enrich draft item labels
            if isinstance(data.get("draftItems"), list):
                data["draftItems"] = [enrich_pr_item_labels(item) for item in data["draftItems"]]
            data.setdefault("batchId", batch_id)
            if not confirmed:
                await _attach_delete_meaning_warnings(valid_items, data)
            if collision_replanned:
                data["collisionReplanned"] = True
                data["effectiveItems"] = [dict(item) for item in valid_items]
                data["collisionReplanLine"] = collision_replan_line
            if preview_only and not data.get("requiresConfirmation"):
                return _inject_known_batch_url({
                    "success": False,
                    "uncertain": True,
                    "message": "批量添加确认内容不完整，已停止后续操作",
                    "batchId": batch_id,
                }, batch_id)
            if validation_failed:
                data["failed"] = [*data.get("failed", []), *validation_failed]
                data["failedCount"] = data.get("failedCount", 0) + len(validation_failed)
                data["message"] = (
                    f"{data.get('message', '已处理草稿')}；"
                    f"{len(validation_failed)} 条编码校验失败未写入"
                )
            if data.get("requiresConfirmation") and absence_baseline:
                _mark_provisional_batch(data)
            if confirmed and (data.get("successCount") or 0) > 0:
                try:
                    from keytao_bot.plugins.auto_review_scheduler import wake_auto_review_scheduler

                    wake_auto_review_scheduler()
                except Exception:
                    pass
            _inject_batch_url(data)
            return data

    except httpx.TimeoutException:
        if preview_only:
            return _inject_known_batch_url({
                "success": False,
                "message": _draft_tool_failure(
                    "批量添加预检超时",
                    command="查看草稿",
                ),
            }, batch_id)
        result = {
            "success": False,
            "uncertain": True,
            "message": render_remediation_reply(
                "批量添加请求超时，草稿可能已经写入；不要直接重试",
                command="查看草稿",
            ),
        }
        return _inject_known_batch_url(result, batch_id)
    except Exception as e:
        result = {
            "success": False,
            "message": (
                render_remediation_reply(
                    "批量添加结果无法确认",
                    command="查看草稿",
                )
                if confirmed
                else _draft_tool_failure(
                    "批量添加服务暂时不可用",
                    command="查看草稿",
                    error=e,
                    log_context="batch_add_to_draft",
                )
            ),
        }
        if confirmed:
            result["uncertain"] = True
        return _inject_known_batch_url(result, batch_id)


async def keytao_batch_remove_draft_items(
    platform: str,
    platform_id: str,
    ids: list[int],
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    expected_target_digest: str = "",
    expected_targets: Optional[List[Dict]] = None,
) -> Dict:
    """Batch delete draft items by their PR IDs."""
    KEYTAO_API_BASE = get_keytao_url()
    BOT_API_TOKEN = get_bot_token()

    if not BOT_API_TOKEN:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    safe_ids: List[int] = []
    invalid_ids: List[object] = []
    for raw_id in ids or []:
        safe_id = _safe_numeric_id(raw_id)
        if safe_id is None:
            invalid_ids.append(raw_id)
        else:
            safe_ids.append(safe_id)
    if invalid_ids:
        logger.error(
            "[keytao_batch_remove_draft_items] rejected invalid PR ids: %r",
            invalid_ids,
        )
        return {
            "success": False,
            "message": f"条目 ID 非法：{invalid_ids}，必须全部是正整数",
        }
    ids = safe_ids

    existing_claim_result, reusable_claim_fingerprint = await _resolve_existing_delete_claim(
        platform,
        platform_id,
        ids,
        batch_id,
    )
    if existing_claim_result is not None:
        return existing_claim_result

    preview = await _prepare_delete_targets(
        platform,
        platform_id,
        ids,
        batch_id=batch_id,
    )
    if not preview.get("success"):
        return preview
    if not expected_target_digest:
        return {
            **preview,
            "success": False,
            "requiresConfirmation": True,
            "confirmationKind": "deleteTargets",
            "message": "批量删除会永久移除以下草稿条目，请核对完整目标",
        }
    if (
        batch_id != preview.get("batchId")
        or expected_content_version != preview.get("contentVersion")
        or expected_target_digest != preview.get("targetDigest")
        or expected_targets != preview.get("targets")
    ):
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "message": "批量删除目标或草稿版本已变化，旧确认已失效",
        }, str(preview.get("batchId") or batch_id or ""))

    claim_fingerprint = reusable_claim_fingerprint or _begin_delete_claim(
        platform,
        platform_id,
        str(batch_id or ""),
        int(expected_content_version),
        expected_target_digest,
        expected_targets or [],
        list(ids),
    )
    if not claim_fingerprint:
        return _locked_mutation_result(
            str(batch_id or ""),
            "另一个草稿操作正在核验，本次未执行批量删除。",
        )

    url = f"{KEYTAO_API_BASE}/api/bot/pull-requests/batch-draft"
    payload = {
        "platform": platform,
        "platformId": platform_id,
        "ids": ids,
        "batchId": batch_id,
        "expectedContentVersion": expected_content_version,
        "expectedTargets": expected_targets,
    }
    logger.info(f"[keytao_batch_remove_draft_items] Deleting ids={ids}")
    request_body = _json_request_body(payload)
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.request(
                    "DELETE",
                    url,
                    content=request_body,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="DELETE",
                        path="/api/bot/pull-requests/batch-draft",
                        raw_body=request_body,
                    ),
                ),
                method="DELETE",
                url="/api/bot/pull-requests/batch-draft",
            )
            try:
                data: Dict = response.json()
            except Exception:
                uncertain = {
                    "success": False,
                    "uncertain": True,
                    "batchId": batch_id,
                    "message": render_remediation_reply(
                        "批量删除结果无法确认；请求可能已经生效",
                        command="查看草稿",
                    ),
                }
                _inject_batch_url(uncertain)
                return uncertain
            logger.info(
                f"[keytao_batch_remove_draft_items] status={response.status_code} "
                f"success={data.get('success')} deleted={data.get('successCount')}"
            )
            data.setdefault("batchId", batch_id)
            if response.status_code == 409:
                stale = {
                    **data,
                    "success": False,
                    "staleConfirmation": True,
                    "message": data.get("message") or "批量删除目标已变化，原确认已失效",
                }
                _inject_batch_url(stale)
                if not _resolve_draft_mutation_claim(
                    platform,
                    platform_id,
                    "delete",
                    claim_fingerprint,
                    stale,
                ):
                    return _locked_mutation_result(
                        str(batch_id or ""),
                        "批量删除失败结果无法保存；不会操作其他批次。",
                    )
                return stale
            if response.status_code >= 500:
                data["success"] = False
                data["uncertain"] = True
                data["message"] = render_remediation_reply(
                    "批量删除结果无法确认；请求可能已经生效",
                    command="查看草稿",
                )
            if isinstance(data.get("draftItems"), list):
                data["draftItems"] = [enrich_pr_item_labels(item) for item in data["draftItems"]]
            _inject_batch_url(data)
            if _definitive_mutation_response(response.status_code, data):
                if not _resolve_draft_mutation_claim(
                    platform,
                    platform_id,
                    "delete",
                    claim_fingerprint,
                    data,
                ):
                    return _locked_mutation_result(
                        str(batch_id or ""),
                        render_remediation_reply(
                            "批量删除结果无法保存；不会操作其他批次",
                            command="查看草稿",
                        ),
                    )
            elif response.status_code < 500:
                data["success"] = False
                data["uncertain"] = True
                data["message"] = render_remediation_reply(
                    "批量删除接口未返回同步终态；已锁定原批次",
                    command="查看草稿",
                )
            return data
    except asyncio.CancelledError:
        logger.warning(
            "Batch delete cancelled with an unresolved request claim: %s",
            batch_id,
        )
        raise
    except httpx.TimeoutException:
        uncertain = {
            "success": False,
            "uncertain": True,
            "batchId": batch_id,
            "message": render_remediation_reply(
                "批量删除请求超时，结果可能已经生效",
                command="查看草稿",
            ),
        }
        _inject_batch_url(uncertain)
        return uncertain
    except Exception as e:
        logger.error(f"[keytao_batch_remove_draft_items] Error: {e}")
        uncertain = {
            "success": False,
            "uncertain": True,
            "batchId": batch_id,
            "message": render_remediation_reply(
                "批量删除结果无法确认",
                command="查看草稿",
            ),
        }
        _inject_batch_url(uncertain)
        return uncertain


async def _keytao_strict_batch_add_to_draft(
    platform: str,
    platform_id: str,
    items: List[Dict],
    *,
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    confirmed: bool = False,
    expected_warning_digest: str = "",
) -> Dict:
    """Write one all-or-nothing plan through the strict batch endpoint."""
    bot_api_token = get_bot_token()
    if not bot_api_token:
        return {"success": False, "message": "喵喵配置错误：缺少服务访问凭据"}

    # A caller that already carries an expected version has a baseline - which
    # may legitimately be "there was no draft" (batch_id None, version 0).
    # Re-resolving it here would silently adopt a batch that appeared after the
    # plan was built, defeating the compare-and-set the server performs.
    if not batch_id and expected_content_version is None:
        try:
            batch_id = await get_latest_draft_batch(platform, platform_id)
        except UserNotFoundError:
            return {"success": False, "not_bound": True, "message": _not_bound_message(platform)}
    absence_baseline = not batch_id and expected_content_version == 0
    valid_items, validation_failed = await _split_items_by_code_validation(items)
    if validation_failed or len(valid_items) != len(items):
        return _inject_known_batch_url({
            "success": False,
            "message": "顺延计划未通过整批编码预检，未写入任何草稿条目",
            "failed": validation_failed,
        }, batch_id)

    request_items = [
        {
            **{key: value for key, value in item.items() if key != "old_word"},
            **({"oldWord": item["old_word"]} if "old_word" in item else {}),
        }
        for item in valid_items
    ]
    url = f"{get_keytao_url()}/api/bot/pull-requests/batch"
    request_data = {
        "platform": platform,
        "platformId": platform_id,
        "items": request_items,
        "confirmed": confirmed,
        # Omitted entirely when there is no draft yet: the server materialises
        # one under its own "no draft existed" assertion.
        **({"batchId": batch_id} if batch_id else {}),
        **(
            {
                "expectedContentVersion": expected_content_version,
                **(
                    {"expectedWarningDigest": expected_warning_digest}
                    if confirmed
                    else {}
                ),
            }
            if expected_content_version is not None
            else {}
        ),
    }
    request_body = _json_request_body(request_data)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await http_client.request_with_retries(
                lambda: client.post(
                    url,
                    headers=get_bot_headers(
                        platform,
                        platform_id,
                        content_type=True,
                        method="POST",
                        path="/api/bot/pull-requests/batch",
                        raw_body=request_body,
                    ),
                    content=request_body,
                ),
                method="POST",
                url="/api/bot/pull-requests/batch",
            )
        try:
            data = response.json()
        except Exception:
            result = {
                "success": False,
                "uncertain": True,
                "message": render_remediation_reply(
                    "整批顺延结果无法确认；请求可能已经生效",
                    command="查看草稿",
                ),
            }
            return _inject_known_batch_url(result, batch_id)
        _inject_known_batch_url(data, batch_id)
        if response.status_code == 409:
            return _inject_known_batch_url({
                **data,
                "success": False,
                "staleConfirmation": True,
                "message": data.get("message") or "草稿内容已变化，顺延计划已作废",
            }, batch_id)
        if data.get("requiresConfirmation"):
            if absence_baseline:
                _mark_provisional_batch(data)
            return data
        if not response.is_success or not data.get("success"):
            result = {
                **data,
                "success": False,
                "message": data.get("message") or f"整批顺延写入失败（HTTP {response.status_code}）",
            }
            if response.status_code >= 500:
                result.update({
                    "uncertain": True,
                    "message": render_remediation_reply(
                        "整批顺延结果无法确认；请求可能已经生效",
                        command="查看草稿",
                    ),
                })
            return _inject_known_batch_url(result, batch_id)
        data["successCount"] = int(
            data.get("successCount")
            or data.get("pullRequestCount")
            or len(request_items)
        )
        snapshot = await _fetch_draft_snapshot(
            platform, platform_id, str(data.get("batchId") or batch_id or "") or None
        )
        if snapshot is not None:
            data["draft_snapshot"] = snapshot
        _inject_batch_url(data)
        return data
    except httpx.TimeoutException:
        result = {
            "success": False,
            "uncertain": True,
            "message": render_remediation_reply(
                "整批顺延请求超时；不要立即重试",
                command="查看草稿",
            ),
        }
        return _inject_known_batch_url(result, batch_id)
    except Exception as error:
        logger.error(f"[keytao_shift_phrase_code] strict batch error: {error}")
        result = {
            "success": False,
            "uncertain": True,
            "message": render_remediation_reply(
                "整批顺延结果无法确认",
                command="查看草稿",
            ),
        }
        return _inject_known_batch_url(result, batch_id)


def _ranked_reorder_draft_projection(
    items: List[Dict],
) -> Optional[Tuple[List[Dict], set[Tuple[str, str, str]]]]:
    projected: List[Dict] = []
    removed: set[Tuple[str, str, str]] = set()
    seen: set[Tuple[str, str, str]] = set()
    for raw_item in items:
        if not isinstance(raw_item, dict):
            return None
        action = str(raw_item.get("action") or "").strip()
        word = str(raw_item.get("word") or "").strip()
        old_word = str(raw_item.get("oldWord") or raw_item.get("old_word") or "").strip()
        code = str(raw_item.get("code") or "").strip().lower()
        phrase_type = str(raw_item.get("type") or "").strip()
        weight = raw_item.get("weight")
        item_id = raw_item.get("id")
        base_weight = PHRASE_TYPE_BASE_WEIGHTS.get(phrase_type)
        if (
            action not in {"Create", "Change", "Delete"}
            or not word
            or not re.fullmatch(r"[a-z]{1,12}", code)
            or base_weight is None
            or not str(item_id).isdigit()
        ):
            return None
        if action == "Change":
            if not old_word:
                return None
            removed.add((phrase_type, code, old_word))
        elif action == "Delete":
            removed.add((phrase_type, code, word))
            continue
        if (
            not isinstance(weight, int)
            or isinstance(weight, bool)
            or weight < base_weight
        ):
            return None
        identity = (phrase_type, code, word)
        if identity in seen:
            return None
        seen.add(identity)
        projected.append({
            "word": word,
            "code": code,
            "type": phrase_type,
            "weight": weight,
            "source": "draft",
            "draftId": int(item_id),
            "draftAction": action,
        })
    return projected, removed


async def _validate_ranked_explicit_destination(word: str, phrase_type: str, code: str) -> Dict:
    """Reuse reviewed-code validation for one explicit noncandidate destination."""
    from keytao_bot.harness.state import PendingAddWord
    from keytao_bot.utils.candidate_inventory import select_candidate_inventory
    from keytao_bot.utils.explicit_code import validate_explicit_code

    review = await prepare_reviewed_word(_review_config(), word)
    if (
        not isinstance(review, dict) or review.get("success") is not True
        or review.get("word") != word
        or str(review.get("type") or "Phrase") != phrase_type
        or review.get("pronunciationUnresolved") is True
        or review_flags.review_blocks_write(review)
    ):
        return {"success": False, "message": f"未能取得「{word}」的已审读音和正确词条类型；本次未写入。"}
    inventory = select_candidate_inventory(review)
    if inventory is None or any(
        not str(inventory.readings.get(candidate) or "").strip()
        for candidate, _occupied in inventory.candidates
    ):
        return {"success": False, "message": f"「{word}」缺少可核验的读音候选；本次未写入。"}
    candidates = list(inventory.candidates)
    validation = validate_explicit_code(PendingAddWord(
        word=word, recommended_code=str(review.get("recommendedCode") or ""),
        candidates=candidates, server_candidates=list(candidates),
        pronunciation_codes=dict(inventory.readings), phrase_type=phrase_type,
    ), code)
    if not validation.valid:
        return {"success": False, "message": validation.reason + "；本次未写入。"}
    return {
        "success": True,
        "pinyin": validation.pinyin,
        "manualReason": validation.manual_reason,
    }


def _complete_edit_draft(draft):
    items = draft.get("items")
    batch_id, version = draft.get("batchId") or "", draft.get("contentVersion")
    return (
        draft.get("success") is True and isinstance(items, list)
        and not draft.get("itemsTruncationNotice") and draft.get("count", len(items)) == len(items)
        and draft.get("batchStatus", draft.get("status", "Draft")) in {None, "Draft"}
        and isinstance(batch_id, str) and type(version) is int and version >= 0
        and (bool(batch_id) or not (items or version)) and _ranked_reorder_draft_projection(items) is not None
    )


async def _prepare_recodes(platform, platform_id, words, root, edit):
    """Reserve explicit destinations before choosing any displaced word's next code."""
    from keytao_bot.harness.recode_plan import CLARIFY, Recodes

    def reject(message=CLARIFY):
        return {"success": False, "message": message}

    request = Recodes.from_edit(edit)
    if not request or list(request.words) != words or request.targets[0][1] != root:
        return reject()
    targets = dict(request.targets)
    codes = tuple(targets.values())
    queries = list(dict.fromkeys([*words, *request.ambiguous_literals]))
    lookup, draft = await asyncio.gather(
        _lookup_words_raw(queries), keytao_list_draft_items(platform, platform_id),
    )
    if not _complete_edit_draft(draft):
        return reject("无法核实当前草稿，本次未写入。")
    results = lookup.get("results")
    if lookup.get("success") is not True or not isinstance(results, list) or len(results) != len(queries):
        return reject()
    live = {}
    seen = set()
    for result in results:
        if not isinstance(result, dict) or result.get("success") is False:
            return reject()
        word, rows = result.get("word"), result.get("phrases")
        if word not in queries or word in seen or not isinstance(rows, list):
            return reject()
        seen.add(word)
        if word in request.ambiguous_literals:
            if rows or word in words:
                return reject(f"「{word}」的词条边界有歧义，请用引号标明词条。本次未写入。")
            continue
        if len(rows) != 1:
            return reject("无法唯一确定每个词的原编码，请核对词条和旧码。本次未写入。")
        row = rows[0]
        if (not isinstance(row, dict) or row.get("word") != word or row.get("type") != "Phrase"
                or not re.fullmatch("[a-z]{1,12}", str(row.get("code") or ""))
                or type(row.get("weight")) is not int or row.get("source", "live") != "live"):
            return reject()
        live[word] = row

    limit = asyncio.Semaphore(4)

    async def candidates_for(word):
        async with limit:
            return await _fetch_encode_candidates(word, targets.get(word, live[word]["code"]))

    encoded = await asyncio.gather(*(candidates_for(word) for word in words))
    candidates, continuations = {}, {}
    relevant = set(codes)
    for word, data in zip(words, encoded):
        old = live[word]["code"]
        chain = _clean_code_list(data.get("candidateCodes"))
        if (data.get("success") is not True or data.get("word", word) != word or old not in chain
                or (word in targets and targets[word] not in chain)):
            return reject(f"无法核实「{word}」的原编码或目标编码，本次未写入。")
        if targets.get(word) == old:
            return reject(f"「{word}」已经是 {old}，请核对整组目标。本次未写入。")
        candidates[word] = chain
        relevant.add(old)
        if word in request.shifts:
            if old not in codes:
                return reject(f"「{word}」没有占用指定的目标码，请核对顺延对象。本次未写入。")
            continuations[word] = _shift_continuations(chain, old, True)
            relevant.update(continuations[word])

    if any(
        item.get("word") in live or (item.get("oldWord") or item.get("old_word")) in live
        or any(str(item.get("code")).lower().startswith(code) for code in relevant)
        for item in draft["items"]
    ):
        return reject("草稿已有涉及这些词条或编码的修改，请先核对草稿。本次未写入。")
    occupants = await _lookup_code_rows(sorted(relevant))
    if occupants is None:
        return reject()
    for word, row in live.items():
        matching = [r for r in occupants[row["code"]] if r.get("word") == word and r.get("type") == "Phrase"]
        if len(matching) != 1 or matching[0].get("weight") != row["weight"]:
            return reject("词库占用情况已变化，请重新核对。本次未写入。")
    # Only the exact rows in the delete set will vacate their slots.
    remaining = {}
    for code, rows in occupants.items():
        remaining[code] = []
        for row in rows:
            if row.get("code", code) != code or not row.get("type"):
                return reject()
            if row["type"] == "Phrase" and row["word"] in live:
                if live[row["word"]]["code"] != code:
                    return reject()
            else:
                remaining[code].append(row["word"])
    notes = [
        f"{code} 仍与「{'、'.join(remaining[code])}」重码，未移动这些词。"
        for code in codes if remaining[code]
    ]
    for word, chain in continuations.items():
        target = next((code for code in chain if code not in targets.values() and not remaining[code]), None)
        if not target:
            return reject(f"「{word}」没有可用的后续编码，请指定目标码。本次未写入。")
        targets[word] = target
    plan = _build_code_shift_plan(
        word=words[0], target_code=root, target_candidate_codes=candidates[words[0]],
        current_phrase=live[words[0]], code_phrase_map={}, word_candidate_code_map=candidates,
        ordered_assignments=[
            {"word": word, "type": "Phrase", "current": live[word],
             "targetCode": targets[word], "targetWeight": live[word]["weight"]}
            for word in words
        ],
    )
    if not plan.get("success"):
        return plan
    checked = await _empty_code_gaps(plan["items"])
    if not checked.get("success"):
        return checked
    if checked["gaps"]:
        empty = "、".join(gap["code"] for gap in checked["gaps"])
        return reject(f"这组改码会留下空码 {empty}，下方仍有长码词，请同时指定补位词。本次未写入。")
    return {
        **plan, "scope": "recodes", "candidateCodes": candidates[words[0]],
        "batchId": draft.get("batchId") or "", "contentVersion": draft["contentVersion"],
        "explicitDestinationReviewNotes": notes,
    }


async def _prepare_family_order(platform, platform_id, ordered_words, root, edit):
    """Revalidate the entire displayed family on preview and again on confirmation."""
    from keytao_bot.utils.dictionary_status import lookup_code_prefix

    stale = {"success": False, "message": "编码列表已变化或不能唯一核实，请重新查询后再排序和删除。本次未写入。"}
    if not isinstance(edit, dict):
        return stale
    members, removed = edit.get("members"), edit.get("removed")
    if (
        not isinstance(removed, list) or not isinstance(members, list)
        or any(not isinstance(w, str) or not w for w in removed)
        or len(ordered_words + removed) != len(members) or not 2 <= len(members) <= 20
        or len(set(ordered_words + removed)) != len(members)
    ):
        return stale
    rows = await lookup_code_prefix(root, 20)
    if not rows or len(rows) != len(members) or any(
        r["type"] != "Phrase" or type(r["weight"]) is not int or r["weight"] < PHRASE_TYPE_BASE_WEIGHTS["Phrase"]
        for r in rows
    ):
        return stale
    rows.sort(key=lambda row: (len(row["code"]), row["code"]))
    by_word = {row["word"]: row for row in rows}
    if (
        [[r["word"], r["code"], r["weight"]] for r in rows] != members
        or set(by_word) != set(ordered_words + removed)
        or rows[0]["code"] != root
        or any(not b["code"].startswith(a["code"]) or a["code"] == b["code"] for a, b in zip(rows, rows[1:]))
    ):
        return stale
    draft = await keytao_list_draft_items(platform, platform_id)
    items = draft.get("items")
    batch_id, version = draft.get("batchId") or "", draft.get("contentVersion")
    if not _complete_edit_draft(draft):
        return stale
    if any(
        str(item.get("code")).strip().lower().startswith(root)
        or item.get("word") in by_word or (item.get("oldWord") or item.get("old_word")) in by_word
        for item in items
    ):
        return {"success": False, "message": "草稿中已有冲突词条，请先核对草稿。本次未写入。"}

    # Only reuse the original slots. No other occupant can be shifted implicitly.
    candidates, assignments = {}, []
    for word, slot in zip(ordered_words, rows):
        if by_word[word]["code"] == slot["code"]:
            # The complete live snapshot already established this unchanged slot and weight.
            codes = [slot["code"]]
        else:
            encoded = await _fetch_encode_candidates(word, slot["code"])
            codes = _clean_code_list(encoded.get("candidateCodes"))
            if encoded.get("success") is not True or slot["code"] not in codes or by_word[word]["code"] not in codes:
                return {"success": False, "message": f"无法核实「{word}」的原编码或目标编码，本次未写入。"}
        candidates[word] = codes
        assignments.append({
            "word": word, "type": "Phrase", "current": by_word[word],
            "targetCode": slot["code"], "targetWeight": slot["weight"],
        })
    plan = _build_code_shift_plan(
        word=ordered_words[0], target_code=root, target_candidate_codes=candidates[ordered_words[0]],
        current_phrase=by_word[ordered_words[0]], code_phrase_map={},
        word_candidate_code_map=candidates, ordered_assignments=assignments,
    )
    if not plan.get("success"):
        return plan
    dropped = [by_word[word] for word in removed]
    plan["items"][:0] = [
        {"action": "Delete", "type": row["type"], "code": row["code"], "word": row["word"]}
        for row in dropped
    ]
    return {
        **plan, "removedEntries": dropped, "scope": "prefix_chain",
        "candidateCodes": candidates[ordered_words[0]], "batchId": batch_id, "contentVersion": version,
    }


async def _prepare_ranked_reorder_plan(
    platform: str,
    platform_id: str,
    ordered_words: List[str],
    target_code: str,
    expected_codes: Optional[List[str]] = None,
    expected_weights: Optional[List[int]] = None,
) -> Dict:
    """Re-resolve an N-word order and feed it through the shared shift planner."""
    if (
        len(ordered_words) < 2
        or len(set(ordered_words)) != len(ordered_words)
        or any(not str(value or "").strip() for value in ordered_words)
        or ordered_words[0] == ""
    ):
        return {"success": False, "message": "常用度重排需要至少两个唯一词条"}

    same_code_weight_scope = bool(
        expected_codes is not None
        and len(expected_codes) == len(ordered_words)
        and set(expected_codes) == {target_code}
    )
    candidate_map: Dict[str, List[str]] = {}
    for ordered_word in ordered_words:
        if same_code_weight_scope:
            # The exact live/draft identity is re-read below. Reweighting an
            # existing code does not need a new pronunciation or shape code.
            candidate_map[ordered_word] = [target_code]
            continue
        encoded = await _fetch_encode_candidates(ordered_word, target_code)
        if not encoded.get("success"):
            return encoded
        candidate_codes = _clean_code_list(encoded.get("candidateCodes"))
        if not candidate_codes:
            return {"success": False, "message": f"无法取得「{ordered_word}」的候选编码链"}
        candidate_map[ordered_word] = candidate_codes

    word_lookup = await _lookup_words_raw(ordered_words)
    if not word_lookup.get("success"):
        return word_lookup
    results = word_lookup.get("results")
    if not isinstance(results, list):
        return {"success": False, "message": "按词查询没有返回完整结果"}
    live_by_word: Dict[str, List[Dict]] = {value: [] for value in ordered_words}
    for result in results:
        if not isinstance(result, dict):
            return {"success": False, "message": "按词查询返回了无效记录"}
        result_word = str(result.get("word") or "").strip()
        phrases = result.get("phrases")
        if result_word not in live_by_word or not isinstance(phrases, list):
            return {"success": False, "message": "按词查询改变了请求词条集合"}
        live_by_word[result_word] = [
            dict(phrase)
            for phrase in phrases
            if isinstance(phrase, dict) and phrase.get("word") == result_word
        ]

    existing_draft = await keytao_list_draft_items(platform, platform_id)
    if not existing_draft.get("success") or not isinstance(existing_draft.get("items"), list):
        return {
            "success": False,
            "message": existing_draft.get("message", "无法读取当前草稿，重排未执行"),
        }
    projection = _ranked_reorder_draft_projection(existing_draft.get("items", []))
    if projection is None:
        return {"success": False, "message": "当前草稿无法形成可验证的重排投影"}
    projected, removed = projection
    projected_by_word: Dict[str, List[Dict]] = {value: [] for value in ordered_words}
    for entry in projected:
        if entry["word"] in projected_by_word:
            projected_by_word[entry["word"]].append(entry)

    current_by_word: Dict[str, Dict] = {}
    for ordered_word in ordered_words:
        effective_live = []
        for raw_phrase in live_by_word.get(ordered_word, []):
            phrase_type = str(raw_phrase.get("type") or "").strip()
            code = str(raw_phrase.get("code") or "").strip().lower()
            weight = raw_phrase.get("weight")
            if (
                (phrase_type, code, ordered_word) in removed
                or PHRASE_TYPE_BASE_WEIGHTS.get(phrase_type) is None
                or not re.fullmatch(r"[a-z]{1,12}", code)
                or not isinstance(weight, int)
                or isinstance(weight, bool)
            ):
                continue
            effective_live.append({
                "word": ordered_word,
                "code": code,
                "type": phrase_type,
                "weight": weight,
                "source": "live",
            })
        matches = [*effective_live, *projected_by_word.get(ordered_word, [])]
        if same_code_weight_scope:
            # An in-place same-code reorder addresses that exact existing
            # location; other codes of the same word are outside its scope.
            matches = [entry for entry in matches if entry["code"] == target_code]
        elif len(matches) > 1:
            chain_matches = [
                entry for entry in matches if entry["code"].startswith(target_code)
            ]
            if len(chain_matches) == 1:
                matches = chain_matches
        if len(matches) != 1:
            return {
                "success": False,
                "message": f"服务端无法为「{ordered_word}」锁定唯一的词库或草稿记录",
            }
        current_by_word[ordered_word] = matches[0]

    # An existing server-backed code remains valid for an in-place weight
    # change even when today's encoder no longer emits that legacy slot.
    for ordered_word, current in current_by_word.items():
        current_code = current["code"]
        if current_code not in candidate_map[ordered_word]:
            candidate_map[ordered_word] = [
                current_code,
                *candidate_map[ordered_word],
            ]

    phrase_types = {entry["type"] for entry in current_by_word.values()}
    current_codes = [entry["code"] for entry in current_by_word.values()]
    if len(phrase_types) != 1:
        return {"success": False, "message": "这些词的类型不同，不能共用一条重排计划"}
    same_code_type = next(iter(phrase_types)) if same_code_weight_scope else None
    same_code_scope = len(set(current_codes)) == 1
    explicit_destination_reviews: Dict[str, Dict] = {}
    if expected_codes is not None and len(expected_codes) == len(ordered_words) and not same_code_weight_scope:
        for ordered_word, expected_code in zip(ordered_words, expected_codes):
            if expected_code in candidate_map[ordered_word]:
                continue
            validation = await _validate_ranked_explicit_destination(
                ordered_word, current_by_word[ordered_word]["type"], expected_code,
            )
            if validation.get("success") is not True:
                return validation
            explicit_destination_reviews[ordered_word] = validation
            candidate_map[ordered_word] = [*candidate_map[ordered_word], expected_code]
    if expected_codes is not None:
        if (
            len(expected_codes) != len(ordered_words)
            or any(
                expected_code not in candidate_map[ordered_word]
                for ordered_word, expected_code in zip(
                    ordered_words,
                    expected_codes,
                )
            )
            or (
                same_code_scope
                and len(set(expected_codes)) != 1
            )
            or (
                not same_code_scope
                and (
                    len(set(expected_codes)) != len(expected_codes)
                    or any(
                        not code.startswith(target_code)
                        for code in current_codes
                    )
                    or any(
                        not code.startswith(target_code)
                        for code in expected_codes
                    )
                )
            )
        ):
            return {
                "success": False,
                "message": "服务端无法把本轮目标编码锁定到同一候选链",
            }
        desired_codes = list(expected_codes)
    elif same_code_scope:
        desired_codes = [current_codes[0]] * len(ordered_words)
    else:
        if (
            any(target_code not in candidate_map[value] for value in ordered_words)
            or any(not code.startswith(target_code) for code in current_codes)
            or any(
                current_by_word[value]["code"] not in candidate_map[value]
                for value in ordered_words
            )
        ):
            return {"success": False, "message": "这些词不属于同一条可验证候选前缀链"}
        desired_codes = []
        for position, ordered_word in enumerate(ordered_words):
            own_chain = candidate_map[ordered_word]
            start_index = own_chain.index(target_code)
            desired_code = next(
                (
                    code
                    for code in own_chain[start_index:]
                    if code.startswith(target_code) and code not in desired_codes
                ),
                None,
            )
            if desired_code is None:
                return {
                    "success": False,
                    "message": f"「{ordered_word}」自己的候选前缀链没有第 {position + 1} 个位置",
                }
            desired_codes.append(desired_code)

    if expected_weights is not None:
        current_weights = [
            current_by_word[value].get("weight") for value in ordered_words
        ]
        if (
            len(expected_weights) != len(ordered_words)
            or any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in current_weights
            )
            or any(
                value not in set(expected_weights)
                for value in current_weights
            )
        ):
            return {
                "success": False,
                "message": "服务端重新读取的优先级无法形成本轮要求的精确互换",
            }

    desired_word_set = set(ordered_words)
    desired_code_set = set(desired_codes)
    unrelated_draft_chain_rows = [
        entry
        for entry in projected
        if entry["word"] not in desired_word_set
        and entry["code"] in desired_code_set
        and (same_code_type is None or entry["type"] == same_code_type)
    ]
    if unrelated_draft_chain_rows:
        return {
            "success": False,
            "requiresDraftCleanup": True,
            "message": "同一候选链还有未列出的草稿词条，必须先明确是否一起重排",
            "relatedDraftItems": unrelated_draft_chain_rows,
        }

    code_phrase_map: Dict[str, List[Dict]] = {}

    async def ensure_code_lookup(code: str) -> Dict:
        if code in code_phrase_map:
            return {"success": True}
        lookup = await _lookup_codes_raw([code])
        if not lookup.get("success"):
            return lookup
        for result in lookup.get("results", []):
            if not isinstance(result, dict):
                return {"success": False, "message": "编码查询返回了无效记录"}
            result_code = str(result.get("code") or "").strip().lower()
            phrases = result.get("phrases")
            if not re.fullmatch(r"[a-z]{1,12}", result_code) or not isinstance(phrases, list):
                return {"success": False, "message": "编码查询缺少完整词条集合"}
            code_phrase_map[result_code] = [
                dict(phrase)
                for phrase in phrases
                if isinstance(phrase, dict)
                and (same_code_type is None or phrase.get("type") == same_code_type)
                and (
                    str(phrase.get("type") or "").strip(),
                    str(phrase.get("code") or result_code).strip().lower(),
                    str(phrase.get("word") or "").strip(),
                ) not in removed
            ]
        code_phrase_map.setdefault(code, [])
        return {"success": True}

    for code in desired_code_set:
        lookup_result = await ensure_code_lookup(code)
        if not lookup_result.get("success"):
            return lookup_result

    reserved_codes = set(desired_code_set)
    queue = [
        phrase
        for code in desired_codes
        for phrase in _ordered_code_occupants(
            code_phrase_map.get(code, []),
            desired_word_set,
        )
    ]
    queued_words: set[str] = set()
    while queue:
        occupant = queue.pop(0)
        occupant_word = str(occupant.get("word") or "").strip()
        probe_code = str(occupant.get("code") or "").strip().lower()
        if not occupant_word or occupant_word in queued_words:
            return {"success": False, "message": "候选链中出现了重复占用词条"}
        queued_words.add(occupant_word)
        occupant_codes = candidate_map.get(occupant_word)
        if occupant_codes is None:
            encoded = await _fetch_encode_candidates(occupant_word)
            if not encoded.get("success"):
                return encoded
            occupant_codes = _clean_code_list(encoded.get("candidateCodes"))
            candidate_map[occupant_word] = occupant_codes
        if probe_code not in occupant_codes:
            return {
                "success": False,
                "message": f"无法顺延「{occupant_word}」：当前编码不在它自己的候选链",
            }
        next_code = next(
            (
                code
                for code in occupant_codes[occupant_codes.index(probe_code) + 1:]
                if code not in reserved_codes
            ),
            None,
        )
        if not next_code:
            return {"success": False, "message": f"无法顺延「{occupant_word}」：没有后续候选编码"}
        lookup_result = await ensure_code_lookup(next_code)
        if not lookup_result.get("success"):
            return lookup_result
        reserved_codes.add(next_code)
        queue.extend(_ordered_code_occupants(
            code_phrase_map.get(next_code, []),
            desired_word_set | queued_words,
        ))

    downstream_draft_chain_rows = [
        entry
        for entry in projected
        if entry["word"] not in desired_word_set
        and entry["code"] in reserved_codes
        and (same_code_type is None or entry["type"] == same_code_type)
    ]
    if downstream_draft_chain_rows:
        return {
            "success": False,
            "requiresDraftCleanup": True,
            "message": "顺延会经过未列出的草稿词条，必须先明确是否一起重排",
            "relatedDraftItems": downstream_draft_chain_rows,
        }

    assignments = [
        {
            "word": ordered_word,
            "targetCode": desired_code,
            "type": current_by_word[ordered_word]["type"],
            "current": current_by_word[ordered_word],
            **(
                {"targetWeight": expected_weights[index]}
                if expected_weights is not None
                else {}
            ),
        }
        for index, (ordered_word, desired_code) in enumerate(
            zip(ordered_words, desired_codes)
        )
    ]
    plan = _build_code_shift_plan(
        word=ordered_words[0],
        target_code=target_code,
        target_candidate_codes=candidate_map[ordered_words[0]],
        current_phrase=current_by_word[ordered_words[0]],
        code_phrase_map=code_phrase_map,
        word_candidate_code_map=candidate_map,
        ordered_assignments=assignments,
    )
    if not plan.get("success"):
        return plan
    for item in plan.get("items", []):
        validation = explicit_destination_reviews.get(item.get("word"))
        if item.get("action") != "Create" or validation is None:
            continue
        item["_reviewed_pinyin"] = validation["pinyin"]
        item["_reviewed_candidate_codes"] = [item["code"]]
        if validation["manualReason"]:
            item["needsManualReview"] = True
            item["manualReviewReason"] = validation["manualReason"]
            item["remark"] = f"喵喵审词：读音 {validation['pinyin']}；{validation['manualReason']}"
    current_batch_id = str(existing_draft.get("batchId") or "")
    current_version = existing_draft.get("contentVersion")
    if not current_batch_id:
        current_version = 0
    if (
        not isinstance(current_version, int)
        or isinstance(current_version, bool)
        or current_version < 0
    ):
        return {"success": False, "message": "当前草稿缺少可验证的内容版本"}
    return {
        "success": True,
        "batchId": current_batch_id,
        "contentVersion": current_version,
        "candidateCodes": candidate_map[ordered_words[0]],
        "scope": "same_code" if same_code_scope else "prefix_chain",
        "explicitDestinationReviewNotes": [
            f"「{word}」：{validation['manualReason']}"
            for word, validation in explicit_destination_reviews.items()
            if validation["manualReason"]
        ],
        **plan,
    }


_SHIFT_DRAFT_SEMANTIC_KEYS = (
    "action",
    "word",
    "code",
    "type",
    "oldWord",
    "old_word",
    "weight",
    "remark",
    "needsManualReview",
)


def _shift_draft_semantics(item: Dict) -> Dict:
    """Return only plan-bearing fields from a server draft row."""
    normalized = {
        key: item.get(key)
        for key in _SHIFT_DRAFT_SEMANTIC_KEYS
        if key in item
    }
    normalized["action"] = str(item.get("action") or "Create").strip()
    normalized["word"] = str(item.get("word") or "").strip()
    normalized["code"] = str(item.get("code") or "").strip().lower()
    normalized["type"] = str(item.get("type") or "Phrase").strip()
    return normalized


def _shift_draft_row_matches_plan(draft_item: Dict, planned_item: Dict) -> bool:
    """Allow server metadata while requiring every planned semantic field."""
    draft = _shift_draft_semantics(draft_item)
    planned = _shift_draft_semantics(planned_item)
    base_keys = {"action", "word", "code", "type"}
    if any(draft.get(key) != planned.get(key) for key in base_keys):
        return False
    return all(
        draft.get(key) == value
        for key, value in planned.items()
        if key not in base_keys
    )


def _merge_existing_shift_draft_rows(
    planned_items: List[Dict],
    related_draft_items: List[Dict],
) -> Dict:
    """Subtract exact existing rows while refusing ambiguous or changed rows."""
    remaining_indices = set(range(len(planned_items)))
    merged_rows: List[Dict] = []
    conflicting_rows: List[Dict] = []
    for draft_item in related_draft_items:
        matches = [
            index
            for index in remaining_indices
            if _shift_draft_row_matches_plan(
                draft_item,
                planned_items[index],
            )
        ]
        if len(matches) != 1:
            conflicting_rows.append(dict(draft_item))
            continue
        remaining_indices.remove(matches[0])
        merged_rows.append(dict(draft_item))
    return {
        "success": not conflicting_rows,
        "remainingItems": [
            dict(item)
            for index, item in enumerate(planned_items)
            if index in remaining_indices
        ],
        "mergedDraftItems": merged_rows,
        "conflictingDraftItems": conflicting_rows,
    }


async def keytao_shift_phrase_code(
    platform: str,
    platform_id: str,
    word: str,
    target_code: str,
    confirmed_plan_digest: str = "",
    batch_id: Optional[str] = None,
    expected_content_version: Optional[int] = None,
    expected_warning_digest: str = "",
    target_type: Optional[str] = None,
    target_remark: str = "",
    target_needs_manual_review: Optional[bool] = None,
    additional_items: Optional[List[Dict]] = None,
    additional_shift_items: Optional[List[Dict]] = None,
    ordered_words: Optional[List[str]] = None,
    listed_words: Optional[List[str]] = None,
    expected_codes: Optional[List[str]] = None,
    expected_weights: Optional[List[int]] = None,
    evidence_lines: Optional[List[str]] = None,
    _reviewed_pinyin: str = "",
    _reviewed_candidate_codes: Optional[List[str]] = None,
    _expected_occupants_by_code: Optional[Dict[str, List[str]]] = None,
    _source_code: str = "",
    _expected_displaced_word: str = "",
    _family_edit: Optional[Dict] = None,
    _recode_edit: Optional[Dict] = None,
) -> Dict:
    """Preview, bind, then CAS-write a complete code-shift plan."""
    word = word.strip()
    target_code = target_code.strip().lower()
    if not word or not target_code:
        return {"success": False, "message": "必须提供词条和目标编码"}
    if _recode_edit is not None and (
        not ordered_words or _family_edit is not None or expected_codes is not None
        or expected_weights is not None or listed_words or evidence_lines
    ):
        return {"success": False, "message": "改码目标不完整，本次未写入。"}
    if _family_edit is not None and (
        not ordered_words or expected_codes is not None or expected_weights is not None or listed_words
    ):
        return {"success": False, "message": "排序与删除的目标不完整，本次未写入。"}
    _source_code = str(_source_code or "").strip().lower()
    if _source_code and (
        re.fullmatch(r"[a-z]{1,12}", _source_code) is None
        or str(target_type or "Phrase") not in VALID_PHRASE_TYPES
        or ordered_words is not None or additional_items or additional_shift_items
    ):
        return {"success": False, "message": "顺延来源编码或类型不完整，本次未写入。"}
    if _expected_displaced_word and (
        not _source_code or len(_source_code) <= len(target_code)
        or _expected_displaced_word == word
    ):
        return {"success": False, "message": "只有长码词能挤掉短码词，本次未写入。"}

    trusted_reviewed_codes = _clean_code_list(_reviewed_candidate_codes)
    trusted_reviewed_code_set = set(trusted_reviewed_codes)
    reviewed_same_word_plan = bool(
        _reviewed_pinyin.strip()
        and target_code in trusted_reviewed_code_set
    )
    multi_shift_items: List[Dict] = []
    if additional_shift_items is not None:
        if (
            not isinstance(additional_shift_items, list)
            or not additional_shift_items
            or len(additional_shift_items) > 19
        ):
            return {"success": False, "message": "同批附加顺延集合无效"}
        seen_shift_keys = {(word, target_code)}
        seen_shift_codes = {target_code}
        for raw_item in additional_shift_items:
            if not isinstance(raw_item, dict):
                return {"success": False, "message": "同批附加顺延集合无效"}
            item_word = str(raw_item.get("word") or "").strip()
            item_code = str(raw_item.get("code") or "").strip().lower()
            item_type = str(raw_item.get("type") or "Phrase").strip()
            item_review = raw_item.get("needsManualReview", True)
            item_pinyin = str(raw_item.get("_reviewed_pinyin") or "").strip()
            item_codes = _clean_code_list(
                raw_item.get("_reviewed_candidate_codes")
            )
            if (
                str(raw_item.get("action") or "Create") != "Create"
                or not item_word
                or re.fullmatch(r"[a-z]{1,12}", item_code) is None
                or (item_word, item_code) in seen_shift_keys
                or item_code in seen_shift_codes
                or item_type not in PHRASE_TYPE_BASE_WEIGHTS
                or not isinstance(item_review, bool)
                or not item_pinyin
                or item_code not in item_codes
            ):
                return {"success": False, "message": "同批附加顺延集合无效"}
            normalized = {
                "action": "Create",
                "word": item_word,
                "code": item_code,
                "type": item_type,
                "needsManualReview": item_review,
                "_reviewed_pinyin": item_pinyin,
                "_reviewed_candidate_codes": item_codes,
            }
            remark = str(raw_item.get("remark") or "").strip()
            if remark:
                normalized["remark"] = remark
            multi_shift_items.append(normalized)
            seen_shift_keys.add((item_word, item_code))
            seen_shift_codes.add(item_code)
    companion_items: List[Dict] = []
    if additional_items is not None:
        if not isinstance(additional_items, list) or len(additional_items) > 20:
            return {"success": False, "message": "同批附加词条集合无效"}
        seen_companion_keys: set[Tuple[str, str]] = set()
        seen_companion_codes = {target_code, *(item["code"] for item in multi_shift_items)}
        for raw_item in additional_items:
            if not isinstance(raw_item, dict):
                return {"success": False, "message": "同批附加词条集合无效"}
            companion_word = str(raw_item.get("word") or "").strip()
            companion_code = str(raw_item.get("code") or "").strip().lower()
            companion_type = str(raw_item.get("type") or "Phrase").strip()
            needs_manual_review = raw_item.get("needsManualReview", True)
            if (
                str(raw_item.get("action") or "Create") != "Create"
                or not companion_word
                or (
                    companion_word == word
                    and (
                        not reviewed_same_word_plan
                        or companion_code == target_code
                        or companion_code not in trusted_reviewed_code_set
                    )
                )
                or (companion_word, companion_code) in seen_companion_keys
                or companion_code in seen_companion_codes
                or re.fullmatch(r"[a-z]{1,12}", companion_code) is None
                or companion_type not in PHRASE_TYPE_BASE_WEIGHTS
                or not isinstance(needs_manual_review, bool)
            ):
                return {"success": False, "message": "同批附加词条集合无效"}
            companion_item = {
                "action": "Create",
                "word": companion_word,
                "code": companion_code,
                "type": companion_type,
                "needsManualReview": needs_manual_review,
            }
            remark = str(raw_item.get("remark") or "").strip()
            manual_reason = str(raw_item.get("manualReviewReason") or "").strip()
            if remark:
                companion_item["remark"] = remark
            if manual_reason:
                companion_item["manualReviewReason"] = manual_reason
            companion_pinyin = str(raw_item.get("_reviewed_pinyin") or "").strip()
            companion_codes = _clean_code_list(raw_item.get("_reviewed_candidate_codes"))
            if companion_pinyin and companion_code in companion_codes:
                companion_item["_reviewed_pinyin"] = companion_pinyin
                companion_item["_reviewed_candidate_codes"] = companion_codes
            companion_items.append(companion_item)
            seen_companion_keys.add((companion_word, companion_code))
            seen_companion_codes.add(companion_code)

    if ordered_words is not None:
        if companion_items or multi_shift_items:
            return {
                "success": False,
                "message": "常用度重排不接受额外的同批加词",
            }
        normalized_order = [str(value or "").strip() for value in ordered_words]
        normalized_listed = [str(value or "").strip() for value in listed_words or []]
        normalized_expected_codes = (
            [str(value or "").strip().lower() for value in expected_codes]
            if expected_codes is not None
            else None
        )
        normalized_expected_weights = (
            list(expected_weights)
            if expected_weights is not None
            else None
        )
        normalized_evidence = [str(value or "").strip() for value in evidence_lines or []]
        if (
            len(normalized_order) < 2
            or len(set(normalized_order)) != len(normalized_order)
            or any(not value for value in normalized_order)
            or normalized_order[0] != word
            or any(not value for value in normalized_listed)
            or (normalized_listed and set(normalized_listed) != set(normalized_order))
            or (
                normalized_expected_codes is not None
                and (
                    len(normalized_expected_codes) != len(normalized_order)
                    or any(
                        re.fullmatch(r"[a-z]{1,12}", value) is None
                        for value in normalized_expected_codes
                    )
                )
            )
            or (
                normalized_expected_weights is not None
                and (
                    len(normalized_expected_weights) != len(normalized_order)
                    or any(
                        not isinstance(value, int) or isinstance(value, bool)
                        for value in normalized_expected_weights
                    )
                )
            )
            or any(not value for value in normalized_evidence)
        ):
            return {"success": False, "message": "常用度重排参数不完整"}
        if _recode_edit is not None:
            prepared = await _prepare_recodes(platform, platform_id, normalized_order, target_code, _recode_edit)
        elif _family_edit is not None:
            prepared = await _prepare_family_order(platform, platform_id, normalized_order, target_code, _family_edit)
        else:
            prepared = await _prepare_ranked_reorder_plan(
                platform,
                platform_id,
                normalized_order,
                target_code,
                expected_codes=normalized_expected_codes,
                expected_weights=normalized_expected_weights,
            )
        if not prepared.get("success"):
            return prepared
        if prepared.get("draftReplacements"):
            return _inject_known_batch_url({
                "success": False,
                "requiresDraftCleanup": True,
                "message": render_remediation_reply(
                    "常用度顺序需要改变现有草稿词条的编码；当前服务端只能原子调整草稿权重，"
                    "本次未写入；请先处理这些草稿条目"
                ),
                "relatedDraftItems": prepared.get("draftReplacements"),
            }, str(prepared.get("batchId") or ""))
        shift_plan = {
            "word": word,
            "targetCode": target_code,
            "candidateCodes": prepared.get("candidateCodes", []),
            "scope": prepared.get("scope"),
            "items": prepared.get("items", []),
            "shifted": prepared.get("shifted", []),
            "draftUpdates": prepared.get("draftUpdates", []),
            "draftReplacements": [],
            "currentState": prepared.get("currentState", []),
            "proposedState": prepared.get("proposedState", []),
            **({"removedEntries": prepared["removedEntries"]} if _family_edit is not None else {}),
            "listedWords": normalized_listed,
            "evidenceLines": [*normalized_evidence, *prepared.get("explicitDestinationReviewNotes", [])],
        }
        current_batch_id = str(prepared.get("batchId") or "")
        current_content_version = int(prepared.get("contentVersion") or 0)
        plan_items = prepared.get("items", [])
        warning_digest = str(expected_warning_digest or "").strip().lower()
        warnings: List[Any] = []
        if plan_items and not confirmed_plan_digest:
            strict_preview = await _keytao_strict_batch_add_to_draft(
                platform,
                platform_id,
                plan_items,
                batch_id=current_batch_id or None,
                expected_content_version=current_content_version,
            )
            if _recode_edit is not None:
                effective = strict_preview.get("effectiveItems", plan_items)
                if (strict_preview.get("skippedCount") or strict_preview.get("failedCount")
                        or strict_preview.get("skipped") or strict_preview.get("failed")
                        or not isinstance(effective, list) or len(effective) != len(plan_items)
                        or not all(isinstance(row, dict) and _shift_draft_row_matches_plan(row, planned)
                                   for row, planned in zip(effective, plan_items))):
                    return {"success": False, "message": "服务端未核实整组改码，未生成确认卡。本次未写入。"}
            if strict_preview.get("requiresConfirmation") is not True:
                return _inject_known_batch_url({
                    **strict_preview,
                    "success": False,
                    "message": strict_preview.get("message") or "重排修改内容不完整",
                    "shiftPlan": shift_plan,
                }, current_batch_id)
            warning_digest = str(strict_preview.get("warningDigest") or "").strip().lower()
            warnings = list(strict_preview.get("warnings") or [])
            if not re.fullmatch(r"[0-9a-f]{64}", warning_digest):
                return _inject_known_batch_url({
                    "success": False,
                    "message": "服务端重排预览缺少风险摘要",
                    "shiftPlan": shift_plan,
                }, current_batch_id)
        digest_payload = {
            "batchId": current_batch_id,
            "contentVersion": current_content_version,
            "warningDigest": warning_digest,
            "shiftPlan": shift_plan,
        }
        plan_digest = hashlib.sha256(json.dumps(
            digest_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        if not confirmed_plan_digest:
            return _inject_known_batch_url({
                "success": False,
                "requiresConfirmation": True,
                "confirmationKind": "rankedShiftPlan",
                "message": ("请核对整组改码及顺延计划" if _recode_edit is not None
                            else "常用度重排会同时调整编码链和草稿权重，请核对完整计划"),
                "batchId": current_batch_id,
                "contentVersion": current_content_version,
                "planDigest": plan_digest,
                "warningDigest": warning_digest,
                "warnings": warnings,
                "shiftPlan": shift_plan,
            }, current_batch_id)
        if (
            confirmed_plan_digest.strip().lower() != plan_digest
            or str(batch_id or "") != current_batch_id
            or expected_content_version != current_content_version
            or (plan_items and not re.fullmatch(r"[0-9a-f]{64}", warning_digest))
        ):
            return _inject_known_batch_url({
                "success": False,
                "staleConfirmation": True,
                "message": render_remediation_reply(
                    ("改码计划或草稿内容已变化，旧确认已失效" if _recode_edit is not None
                     else "常用度重排计划或草稿内容已变化，旧确认已失效"),
                    command="查看草稿",
                ),
                "batchId": current_batch_id,
                "contentVersion": current_content_version,
            }, current_batch_id)

        receipts: List[Dict[str, Any]] = []
        write_result: Dict = {
            "success": True,
            "batchId": current_batch_id,
            "successCount": 0,
        }
        if plan_items:
            write_result = await _keytao_strict_batch_add_to_draft(
                platform,
                platform_id,
                plan_items,
                batch_id=current_batch_id or None,
                expected_content_version=current_content_version,
                confirmed=True,
                expected_warning_digest=warning_digest,
            )
            if write_result.get("success") is not True:
                write_result["shiftPlan"] = shift_plan
                write_result["planDigest"] = plan_digest
                return _inject_known_batch_url(write_result, current_batch_id)
            receipts.append({
                "step": "dictionary",
                "status": "applied",
                "changes": [
                    {
                        "word": str(change.get("word") or ""),
                        "fromCode": str(change.get("fromCode") or ""),
                        "toCode": str(change.get("toCode") or ""),
                    }
                    for change in shift_plan.get("shifted") or []
                    if isinstance(change, dict)
                    and str(change.get("word") or "").strip()
                    and str(change.get("fromCode") or "").strip()
                    and str(change.get("toCode") or "").strip()
                ],
                "itemCount": len(plan_items),
            })

        exact_batch_id = str(write_result.get("batchId") or current_batch_id or "")
        draft_updates = shift_plan["draftUpdates"]
        for update_index, update in enumerate(draft_updates):
            refreshed = await keytao_list_draft_items(
                platform,
                platform_id,
                batch_id=exact_batch_id or None,
            )
            matches = [
                item
                for item in refreshed.get("items", [])
                if isinstance(item, dict)
                and str(item.get("word") or "").strip()
                == str(update.get("word") or "").strip()
                and str(item.get("code") or "").strip().lower()
                == str(update.get("code") or "").strip().lower()
            ] if refreshed.get("success") is True else []
            current_weight = matches[0].get("weight") if len(matches) == 1 else None
            if len(matches) == 1 and current_weight == update.get("toWeight"):
                receipts.append({
                    "step": "draftWeight",
                    "status": "alreadyApplied",
                    "word": str(update.get("word") or ""),
                    "code": str(update.get("code") or ""),
                    "fromWeight": update.get("fromWeight"),
                    "toWeight": update.get("toWeight"),
                })
                continue
            if (
                refreshed.get("success") is not True
                or str(refreshed.get("batchId") or "") != exact_batch_id
                or len(matches) != 1
                or current_weight != update.get("fromWeight")
            ):
                reason = str(
                    refreshed.get("message")
                    or "草稿版本或目标条目已变化"
                ).strip()
                receipts.append({
                    "step": "draftWeight",
                    "status": "failed",
                    "word": str(update.get("word") or ""),
                    "code": str(update.get("code") or ""),
                    "fromWeight": update.get("fromWeight"),
                    "toWeight": update.get("toWeight"),
                    "reason": reason,
                })
                receipts.extend({
                    "step": "draftWeight",
                    "status": "pending",
                    "word": str(remaining.get("word") or ""),
                    "code": str(remaining.get("code") or ""),
                    "fromWeight": remaining.get("fromWeight"),
                    "toWeight": remaining.get("toWeight"),
                } for remaining in draft_updates[update_index + 1:])
                return _inject_known_batch_url({
                    "success": False,
                    "partialWrite": any(
                        receipt.get("status") in {"applied", "alreadyApplied"}
                        for receipt in receipts
                    ),
                    "message": "计划只完成了一部分，剩余步骤需要按最新草稿重新锁定。",
                    "contentVersion": write_result.get("contentVersion"),
                    "pullRequestCount": write_result.get("pullRequestCount"),
                    "receipts": receipts,
                    "shiftPlan": shift_plan,
                    "planDigest": plan_digest,
                }, exact_batch_id)
            updated = await keytao_update_draft_item_weight(
                platform,
                platform_id,
                str(update.get("word") or ""),
                str(update.get("code") or ""),
                int(update.get("toWeight")),
                batch_id=exact_batch_id,
                snapshot=refreshed,
            )
            if updated.get("success") is not True:
                reason = str(
                    updated.get("message") or "草稿权重调整失败"
                ).strip()
                receipts.append({
                    "step": "draftWeight",
                    "status": "failed",
                    "word": str(update.get("word") or ""),
                    "code": str(update.get("code") or ""),
                    "fromWeight": update.get("fromWeight"),
                    "toWeight": update.get("toWeight"),
                    "reason": reason,
                })
                receipts.extend({
                    "step": "draftWeight",
                    "status": "pending",
                    "word": str(remaining.get("word") or ""),
                    "code": str(remaining.get("code") or ""),
                    "fromWeight": remaining.get("fromWeight"),
                    "toWeight": remaining.get("toWeight"),
                } for remaining in draft_updates[update_index + 1:])
                return _inject_known_batch_url({
                    **updated,
                    "success": False,
                    "partialWrite": any(
                        receipt.get("status") in {"applied", "alreadyApplied"}
                        for receipt in receipts
                    ),
                    "message": "计划只完成了一部分，剩余步骤需要按最新草稿重新锁定。",
                    "contentVersion": write_result.get("contentVersion"),
                    "pullRequestCount": write_result.get("pullRequestCount"),
                    "receipts": receipts,
                    "shiftPlan": shift_plan,
                    "planDigest": plan_digest,
                }, exact_batch_id)
            # Keep the final mutation acknowledgement, not a later read's version.
            write_result["contentVersion"] = updated.get("contentVersion")
            receipts.append({
                "step": "draftWeight",
                "status": "applied",
                "word": str(update.get("word") or ""),
                "code": str(update.get("code") or ""),
                "fromWeight": update.get("fromWeight"),
                "toWeight": update.get("toWeight"),
            })

        final_snapshot = await keytao_list_draft_items(
            platform,
            platform_id,
            batch_id=str(write_result.get("batchId") or current_batch_id or "") or None,
        )
        if final_snapshot.get("success") is True:
            write_result["draft_snapshot"] = final_snapshot
            write_result["batchId"] = final_snapshot.get("batchId") or write_result.get("batchId")
        write_result["success"] = True
        write_result["successCount"] = len(plan_items) + len(shift_plan["draftUpdates"])
        write_result["receipts"] = receipts
        write_result["shiftPlan"] = shift_plan
        write_result["planDigest"] = plan_digest
        return _inject_known_batch_url(write_result, str(write_result.get("batchId") or current_batch_id))

    if _reviewed_pinyin.strip() and target_code in trusted_reviewed_codes:
        target_encode = {
            "success": True,
            "word": word,
            "candidateCodes": trusted_reviewed_codes,
            "reviewedPinyin": _reviewed_pinyin.strip(),
        }
    else:
        target_encode = await _fetch_encode_candidates(word, target_code)
    if not target_encode.get("success"):
        return target_encode
    target_candidate_codes = target_encode.get("candidateCodes", [])
    if target_code not in target_candidate_codes:
        requested_analysis = target_encode.get("requestedCodeAnalysis")
        return {
            "success": False,
            "message": f"{target_code} 不是「{word}」的有效候选编码，可选：{', '.join(target_candidate_codes)}",
            "candidateCodes": target_candidate_codes,
            "requestedCodeAnalysis": requested_analysis,
        }

    target_specs: List[Dict] = [{
        "action": "Create",
        "word": word,
        "code": target_code,
        "type": str(target_type or "Phrase"),
        "remark": target_remark,
        "needsManualReview": target_needs_manual_review,
        "_reviewed_pinyin": _reviewed_pinyin.strip(),
        "_reviewed_candidate_codes": list(target_candidate_codes),
    }]
    target_specs.extend(multi_shift_items)
    target_words = tuple(dict.fromkeys(
        str(item.get("word") or "").strip()
        for item in target_specs
    ))
    word_candidate_code_map: Dict[str, List[str]] = {}
    for item in target_specs:
        item_word = str(item.get("word") or "").strip()
        item_codes = _clean_code_list(item.get("_reviewed_candidate_codes"))
        combined = word_candidate_code_map.setdefault(item_word, [])
        combined.extend(code for code in item_codes if code not in combined)

    word_lookup = await _lookup_words_raw(list(target_words))
    if not word_lookup.get("success"):
        return word_lookup
    word_results = {
        str(item.get("word") or "").strip(): item
        for item in word_lookup.get("results", [])
        if isinstance(item, dict) and str(item.get("word") or "").strip()
    }
    if any(target_word not in word_results for target_word in target_words):
        return {"success": False, "message": "多目标顺延缺少完整词条快照"}
    current_phrases = {
        target_word: _select_current_phrase(
            target_word,
            word_results[target_word].get("phrases", []),
        )
        for target_word in target_words
    }
    source_draft: Optional[Dict] = None
    source_phrase: Optional[Dict] = None
    source_draft_item: Optional[Dict] = None
    source_original_phrase: Optional[Dict] = None
    draft_affected_codes: set[str] = set()
    if _source_code:
        source_type = str(target_type or "Phrase")
        source_draft = await keytao_list_draft_items(platform, platform_id, batch_id=batch_id)
        if source_draft.get("success") is not True or not isinstance(source_draft.get("items"), list):
            return {"success": False, "message": source_draft.get("message") or "无法核验顺延来源草稿。"}
        if batch_id and str(source_draft.get("batchId") or "") != str(batch_id):
            return {"success": False, "staleConfirmation": True, "message": "顺延来源草稿批次已变化，本次未写入。"}
        projection = _ranked_reorder_draft_projection(source_draft["items"])
        if projection is None:
            return {"success": False, "message": "当前草稿无法形成可验证的顺延来源，本次未写入。"}
        projected, removed = projection
        if _expected_displaced_word:
            draft_affected_codes = {entry["code"] for entry in projected}
            draft_affected_codes.update(code for _, code, _ in removed)
            if _source_code in draft_affected_codes:
                return {"success": False, "message": f"草稿已改动原码 {_source_code}，请先核对草稿。"}
        live_sources = [
            phrase for phrase in word_results[word].get("phrases", [])
            if isinstance(phrase, dict) and phrase.get("word") == word
            and phrase.get("code") == _source_code
            and str(phrase.get("type") or "Phrase") == source_type
            and (source_type, _source_code, word) not in removed
        ]
        draft_sources = [
            entry for entry in projected
            if (entry["word"], entry["code"], entry["type"]) == (word, _source_code, source_type)
        ]
        if len(live_sources) + len(draft_sources) != 1:
            return _inject_known_batch_url({
                "success": False, "staleConfirmation": True,
                "message": f"「{word}」在 {_source_code} 的来源已变化或不唯一，本次未写入。",
            }, str(source_draft.get("batchId") or batch_id or ""))
        source = live_sources[0] if live_sources else draft_sources[0]
        source_phrase = {
            "word": word, "code": _source_code, "type": source_type,
            "weight": source.get("weight"), "remark": source.get("remark"),
            "source": "live" if live_sources else "draft",
        }
        current_phrases[word] = source if live_sources else None
        if draft_sources:
            if not str(source_draft.get("batchId") or ""):
                return {"success": False, "message": "顺延来源缺少原草稿批次，本次未写入。"}
            original = next(item for item in source_draft["items"] if str(item.get("id")) == str(source["draftId"]))
            source_draft_item = {**_shift_draft_semantics(original), "id": source["draftId"]}
            if source.get("draftAction") == "Change":
                old_word = str(original.get("oldWord") or original.get("old_word") or "").strip()
                original_lookup = await _lookup_codes_raw([_source_code])
                if original_lookup.get("success") is not True:
                    return original_lookup
                original_phrases = [
                    phrase for result in original_lookup.get("results", [])
                    if isinstance(result, dict) and result.get("code") == _source_code
                    for phrase in result.get("phrases", [])
                    if isinstance(phrase, dict)
                    and (phrase.get("word"), phrase.get("code"), str(phrase.get("type") or "Phrase"))
                    == (old_word, _source_code, source_type)
                ]
                if len(original_phrases) != 1:
                    return _inject_known_batch_url({
                        "success": False, "staleConfirmation": True,
                        "message": f"原词「{old_word}」在 {_source_code} 的词库记录已变化或不唯一，本次未写入。",
                    }, str(source_draft.get("batchId") or ""))
                source_original_phrase = dict(original_phrases[0])
            target_remark = target_remark or str(original.get("remark") or "")
            target_needs_manual_review = bool(
                target_needs_manual_review or original.get("needsManualReview") is not False
                or review_flags.remark_indicates_manual_review(target_remark)
            )
            target_specs[0]["remark"] = target_remark
            target_specs[0]["needsManualReview"] = target_needs_manual_review
        if _source_code == target_code:
            return _inject_known_batch_url({
                "success": True, "noWrite": True,
                "message": f"「{word}」已在 {target_code}，无需顺延。",
                "batchId": source_draft.get("batchId"), "contentVersion": source_draft.get("contentVersion"),
            }, str(source_draft.get("batchId") or ""))
    current_phrase = current_phrases.get(word)
    if (
        target_needs_manual_review is not None
        and not isinstance(target_needs_manual_review, bool)
    ):
        return {"success": False, "message": "人工审核标记必须是布尔值"}
    if current_phrase is None and target_needs_manual_review is None:
        target_needs_manual_review = True
        target_specs[0]["needsManualReview"] = True
    if multi_shift_items and any(
        current_phrases.get(target_word) is not None
        for target_word in target_words
    ):
        return {
            "success": False,
            "message": "多目标添加顺延要求目标新词尚未收录；本次未写入",
        }

    ignored_words = set(target_words)
    code_phrase_map: Dict[str, List[Dict]] = {}
    pending_occupants_by_code: Dict[str, List[Dict]] = {}
    require_longer_continuations = bool(_expected_displaced_word)

    async def ensure_code_lookup(code: str) -> Dict:
        if code in draft_affected_codes:
            return {"success": False, "message": f"草稿已改动编码 {code}，请先核对草稿。"}
        if code in code_phrase_map:
            return {"success": True}
        code_lookup = await _lookup_codes_raw([code])
        if not code_lookup.get("success"):
            return code_lookup
        results = code_lookup.get("results", [])
        if require_longer_continuations and (
            not isinstance(results, list) or len(results) != 1
            or not isinstance(results[0], dict) or results[0].get("code") != code
            or not isinstance(results[0].get("phrases"), list)
            or any(
                not isinstance(row, dict) or not row.get("word") or row.get("code") != code
                for row in results[0]["phrases"]
            )
        ):
            return {"success": False, "message": f"无法核验编码 {code} 的完整占用记录。"}
        for item in results:
            item_code = item.get("code", "")
            occupants = _ordered_code_occupants(item.get("phrases", []), ignored_words)
            if source_original_phrase:
                occupants = [phrase for phrase in occupants
                             if (phrase.get("word"), phrase.get("code"), str(phrase.get("type") or "Phrase"))
                             != (source_original_phrase["word"], _source_code, str(target_type or "Phrase"))]
            code_phrase_map[item_code] = list(occupants)
            pending_occupants_by_code[item_code] = list(occupants)
        code_phrase_map.setdefault(code, [])
        pending_occupants_by_code.setdefault(code, [])
        return {"success": True}

    target_codes = tuple(
        str(item.get("code") or "").strip().lower()
        for item in target_specs
    )
    for requested_target_code in target_codes:
        lookup_result = await ensure_code_lookup(requested_target_code)
        if not lookup_result.get("success"):
            return lookup_result

    if _expected_displaced_word:
        occupants = pending_occupants_by_code[target_code]
        if len(occupants) != 1 or (
            occupants[0].get("word"), occupants[0].get("code"), occupants[0].get("type")
        ) != (_expected_displaced_word, target_code, target_type):
            return {
                "success": False, "staleConfirmation": True,
                "message": f"{target_code} 的唯一占位词不是「{_expected_displaced_word}」，请重新核对词条。",
            }

    reserved_codes = set(target_codes)
    queue: List[Dict] = [
        occupant
        for requested_target_code in target_codes
        for occupant in pending_occupants_by_code.get(requested_target_code, [])
    ]
    for requested_target_code in target_codes:
        pending_occupants_by_code[requested_target_code] = []

    while queue:
        occupant = queue.pop(0)
        occupant_word = occupant.get("word", "")
        probe_code = occupant.get("code", "")
        occupant_codes = word_candidate_code_map.get(occupant_word)
        if not occupant_codes:
            if require_longer_continuations:
                occupant_encode = await _fetch_encode_candidates(occupant_word, probe_code)
            else:
                occupant_encode = await _fetch_encode_candidates(occupant_word)
            if not occupant_encode.get("success"):
                return occupant_encode
            occupant_codes = occupant_encode.get("candidateCodes", [])
            word_candidate_code_map[occupant_word] = occupant_codes
        if probe_code not in occupant_codes:
            return {
                "success": False,
                "message": f"无法顺延「{occupant_word}」：当前编码 {probe_code} 不在它自己的候选编码中",
                "word": occupant_word,
                "candidateCodes": occupant_codes,
            }
        found_next = False
        for candidate_code in _shift_continuations(occupant_codes, probe_code, require_longer_continuations):
            if candidate_code in reserved_codes:
                continue
            lookup_result = await ensure_code_lookup(candidate_code)
            if not lookup_result.get("success"):
                return lookup_result
            reserved_codes.add(candidate_code)
            evicted = list(pending_occupants_by_code.get(candidate_code, []))
            if evicted:
                queue.extend(evicted)
                pending_occupants_by_code[candidate_code] = []
            found_next = True
            break

        if not found_next:
            if len(probe_code) == 6 and not require_longer_continuations:
                continue
            return {
                "success": False,
                "message": f"无法顺延「{occupant_word}」：{probe_code} 之后没有可用候选编码",
                "word": occupant_word,
                "candidateCodes": occupant_codes,
            }

    expected_occupants = _expected_occupants_by_code
    if multi_shift_items or expected_occupants is not None:
        if not isinstance(expected_occupants, dict) or set(
            str(code or "").strip().lower() for code in expected_occupants
        ) != set(target_codes):
            return {"success": False, "message": "顺延计划缺少完整的占位记录"}
        for requested_target_code in target_codes:
            expected = tuple(dict.fromkeys(
                str(value or "").strip()
                for value in expected_occupants.get(requested_target_code, [])
                if str(value or "").strip()
            ))
            actual = tuple(
                str(item.get("word") or "").strip()
                for item in code_phrase_map.get(requested_target_code, [])
                if str(item.get("word") or "").strip()
            )
            if actual != expected:
                return {
                    "success": False,
                    "message": (
                        f"编码 {requested_target_code} 的占用者已变化；"
                        "本次未生成顺延计划，未写入草稿。"
                    ),
                }
    if multi_shift_items:
        plan = _build_multi_code_shift_plan(
            target_items=target_specs,
            code_phrase_map=code_phrase_map,
            word_candidate_code_map=word_candidate_code_map,
        )
    else:
        plan = _build_code_shift_plan(
            word,
            target_code,
            target_candidate_codes,
            current_phrase,
            code_phrase_map,
            word_candidate_code_map,
            target_type=target_type,
            target_remark=target_remark,
            target_needs_manual_review=target_needs_manual_review,
            require_longer_continuations=require_longer_continuations,
        )
    if not plan.get("success"):
        return plan

    if expected_occupants is not None and not multi_shift_items:
        shifted_at_target = {row["word"] for row in plan["shifted"] if row["fromCode"] == target_code}
        if not set(expected_occupants.get(target_code, ())) <= shifted_at_target:
            return {"success": False, "message": f"{target_code} 的占位词没有可用的后续编码，本次未写入。"}

    plan_items = [
        dict(item)
        for item in plan.get("items", [])
        if isinstance(item, dict)
    ]
    if source_original_phrase:
        plan_items.insert(0, {
            "action": "Delete", "word": source_original_phrase["word"],
            "code": _source_code, "type": str(target_type or "Phrase"),
        })
    reviewed_targets = {(item["word"], item["code"]): item for item in target_specs}
    for item in plan_items:
        target = reviewed_targets.get((item.get("word"), item.get("code")))
        if item.get("action") == "Create" and target and target.get("_reviewed_pinyin"):
            item["_reviewed_pinyin"] = target["_reviewed_pinyin"]
            item["_reviewed_candidate_codes"] = list(target["_reviewed_candidate_codes"])
    shift_words = {
        str(item.get("word") or "").strip()
        for item in plan_items
        if str(item.get("word") or "").strip()
    }
    shift_codes = {
        str(item.get("code") or "").strip().lower()
        for item in plan_items
        if str(item.get("code") or "").strip()
    }
    released_slots = set()
    for companion in companion_items:
        slot = (companion["type"], companion["code"])
        same_slot = [item for item in plan_items if (item.get("type"), item.get("code")) == slot]
        if not same_slot or any(item.get("action") != "Delete" for item in same_slot):
            continue
        lookup = await _lookup_codes_raw([slot[1]])
        results = lookup.get("results") if lookup.get("success") is True else None
        if not isinstance(results, list) or len(results) != 1 or results[0].get("code") != slot[1]:
            return {"success": False, "message": "无法核验同批腾出的编码，本次未写入"}
        occupants = results[0].get("phrases")
        if not isinstance(occupants, list) or any(not isinstance(row, dict) or not row.get("word") for row in occupants):
            return {"success": False, "message": "无法核验同批腾出的编码，本次未写入"}
        deleted = {(item["type"], item["code"], item["word"]) for item in same_slot}
        if all(
            (str(row.get("type") or "Phrase"), slot[1], row["word"]) in deleted
            for row in occupants if str(row.get("type") or "Phrase") == slot[0]
        ):
            released_slots.add(slot)
    if any(
        item["code"] in shift_codes and (item["type"], item["code"]) not in released_slots
        or (
            item["word"] in shift_words
            and not (
                reviewed_same_word_plan
                and item["word"] == word
                and item["code"] in trusted_reviewed_code_set
            )
        )
        for item in companion_items
    ):
        return {"success": False, "message": "同批附加词条与顺延计划冲突"}
    plan_items.extend(companion_items)
    planned_words = {
        item.get("word") for item in plan_items if item.get("word")
    }
    existing_draft = source_draft if source_draft is not None else await keytao_list_draft_items(
        platform,
        platform_id,
        batch_id=batch_id,
    )
    if not existing_draft.get("success"):
        return {
            "success": False,
            "message": existing_draft.get("message", "无法读取当前草稿，顺延未执行"),
        }
    related_draft_items = [
        item for item in existing_draft.get("items", [])
        if isinstance(item, dict) and item.get("word") in planned_words
        and not (source_draft_item and str(item.get("id")) == str(source_draft_item["id"]))
        and not (
            _source_code and item.get("word") == word
            and (item.get("code") not in {_source_code, target_code}
                 or str(item.get("type") or "Phrase") != str(target_type or "Phrase"))
        )
    ]
    full_plan_items = [dict(item) for item in plan_items]
    merge_result = _merge_existing_shift_draft_rows(
        full_plan_items,
        related_draft_items,
    )
    if not merge_result.get("success"):
        conflict_lines = "；".join(
            f"{item.get('action') or 'Create'} 「{item.get('word') or '未知词条'}」"
            f"@{item.get('code') or item.get('fromCode') or '未知编码'}"
            for item in merge_result.get("conflictingDraftItems", [])[:8]
        )
        return _inject_known_batch_url({
            "success": False,
            "policyBlocked": True,
            "requiresDraftCleanup": True,
            "message": render_remediation_reply(
                "现有草稿行与本轮顺延计划冲突："
                f"{conflict_lines or '草稿行内容不完整'}；本次未修改草稿",
                command="查看草稿",
            ),
            "relatedDraftItems": related_draft_items[:20],
            "conflictingDraftItems": merge_result.get(
                "conflictingDraftItems", []
            )[:20],
            "shiftPlan": {
                "word": word,
                "targetCode": target_code,
                "candidateCodes": target_candidate_codes,
                **({"targetItems": target_specs} if multi_shift_items else {}),
                "items": full_plan_items,
                "shifted": plan.get("shifted", []),
                "removedDraftIds": [],
            },
            "batchId": str(existing_draft.get("batchId") or batch_id or ""),
            "contentVersion": existing_draft.get("contentVersion"),
        }, str(existing_draft.get("batchId") or batch_id or ""))
    plan_items = list(merge_result.get("remainingItems") or [])
    merged_draft_items = list(merge_result.get("mergedDraftItems") or [])

    current_batch_id = str(existing_draft.get("batchId") or "")
    current_content_version = existing_draft.get("contentVersion")
    # "No draft at all" is a legitimate baseline, not a missing version: the
    # server states it as batchId=null + contentVersion=0 and enforces CAS on
    # that absence, so a shift right after submitting everything still works.
    # It is part of the digest, so a draft appearing in between voids the plan.
    if not current_batch_id:
        current_content_version = 0
    if (
        not isinstance(current_content_version, int)
        or isinstance(current_content_version, bool)
        or current_content_version < 0
    ):
        return _inject_known_batch_url({
            "success": False,
            "message": "当前草稿缺少可验证的内容版本，顺延未执行",
        }, current_batch_id or batch_id)

    shift_plan = {
        "word": word,
        "targetCode": target_code,
        "candidateCodes": target_candidate_codes,
        **({"targetItems": target_specs} if multi_shift_items else {}),
        "items": plan_items,
        "plannedItems": full_plan_items,
        "mergedDraftItems": merged_draft_items,
        "remainingItems": plan_items,
        "shifted": plan.get("shifted", []),
        "removedDraftIds": [],
        **({"sourceCode": _source_code, "sourcePhrase": source_phrase,
            "sourceDraftItem": source_draft_item, "sourceOriginalPhrase": source_original_phrase}
           if _source_code else {}),
    }
    warning_digest = str(expected_warning_digest or "").strip().lower()
    warnings: List[Any] = []
    if not plan_items:
        return _inject_known_batch_url({
            "success": source_draft_item is None,
            "noWrite": True,
            "message": (f"「{word}」的 {_source_code} 和 {target_code} 草稿均已存在，请先查看草稿核对。"
                        if source_draft_item else "本轮顺延计划已完整存在于当前草稿，无需重复写入"),
            "batchId": current_batch_id,
            "contentVersion": current_content_version,
            "shiftPlan": shift_plan,
        }, current_batch_id)
    if plan_items and not confirmed_plan_digest:
        strict_preview = await _keytao_strict_batch_add_to_draft(
            platform,
            platform_id,
            plan_items,
            batch_id=current_batch_id or None,
            expected_content_version=current_content_version,
        )
        if strict_preview.get("requiresConfirmation") is not True:
            return _inject_known_batch_url({
                **strict_preview,
                "success": False,
                "message": strict_preview.get("message") or "顺延修改内容不完整",
                "shiftPlan": shift_plan,
            }, current_batch_id)
        warning_digest = str(
            strict_preview.get("warningDigest") or ""
        ).strip().lower()
        warnings = list(strict_preview.get("warnings") or [])
        if not re.fullmatch(r"[0-9a-f]{64}", warning_digest):
            return _inject_known_batch_url({
                "success": False,
                "message": "服务端顺延预览缺少风险摘要",
                "shiftPlan": shift_plan,
            }, current_batch_id)
    digest_payload = {
        "batchId": current_batch_id,
        "contentVersion": current_content_version,
        "warningDigest": warning_digest,
        "shiftPlan": shift_plan,
    }
    plan_digest = hashlib.sha256(json.dumps(
        digest_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()

    if not confirmed_plan_digest:
        preview = {
            "success": False,
            "requiresConfirmation": True,
            "confirmationKind": "shiftPlan",
            "message": "顺延会移动当前编码链中的其他词条，请核对完整计划",
            "batchId": current_batch_id,
            "contentVersion": current_content_version,
            "planDigest": plan_digest,
            "warningDigest": warning_digest,
            "warnings": warnings,
            "shiftPlan": shift_plan,
        }
        _inject_batch_url(preview)
        return preview
    if (
        confirmed_plan_digest.strip().lower() != plan_digest
        or str(batch_id or "") != current_batch_id
        or expected_content_version != current_content_version
        or (plan_items and not re.fullmatch(r"[0-9a-f]{64}", warning_digest))
    ):
        return _inject_known_batch_url({
            "success": False,
            "staleConfirmation": True,
            "message": render_remediation_reply(
                "顺延计划或草稿内容已变化，旧确认已失效",
                command=(
                    f"「{word}」挤掉「{_expected_displaced_word}」"
                    if _expected_displaced_word else f"顺延「{word}」到 {target_code}"
                ),
                words=(word,),
            ),
            "batchId": current_batch_id,
            "contentVersion": current_content_version,
        }, current_batch_id)

    write_result = await _keytao_strict_batch_add_to_draft(
        platform,
        platform_id,
        plan_items,
        # No draft yet: send no batch id and let the server materialise one
        # under the same absence baseline the plan was built on.
        batch_id=current_batch_id or None,
        expected_content_version=current_content_version,
        confirmed=True,
        expected_warning_digest=warning_digest,
    )
    write_result["shiftPlan"] = shift_plan
    write_result["planDigest"] = plan_digest
    if source_draft_item and write_result.get("uncertain"):
        write_result["sourceCleanup"] = "not_attempted"
        write_result["message"] = render_remediation_reply(
            f"「{word}」的新编码 {target_code} 写入结果无法确认；"
            f"未删除旧编码 {_source_code} 的草稿条目，不会自动重试",
            command="查看草稿",
        )
        return _inject_known_batch_url(write_result, current_batch_id)
    if source_draft_item and write_result.get("success") is True:
        def partial_source_shift(reason: str, *, uncertain: bool = False) -> Dict:
            return _inject_known_batch_url({
                **write_result, "success": False, "partialWrite": True,
                "uncertain": uncertain, "sourceCleanup": "uncertain" if uncertain else "incomplete",
                "message": render_remediation_reply(
                    f"「{word}」的新编码 {target_code} 已加入草稿；"
                    f"旧编码 {_source_code} 的草稿条目移除尚未完成：{reason}；不会自动重试",
                    command="查看草稿",
                ),
            }, current_batch_id)

        appended_version = write_result.get("contentVersion")
        if (
            str(write_result.get("batchId") or "") != current_batch_id
            or not isinstance(appended_version, int) or isinstance(appended_version, bool)
            or appended_version != current_content_version + 1
        ):
            return partial_source_shift("新增结果缺少原批次的准确版本", uncertain=True)
        try:
            refreshed = await keytao_list_draft_items(platform, platform_id, batch_id=current_batch_id)
            original_rows = [item for item in refreshed.get("items", []) if isinstance(item, dict)
                             and str(item.get("id")) == str(source_draft_item["id"])]
            target_rows = [item for item in refreshed.get("items", []) if isinstance(item, dict)
                           and (item.get("word"), item.get("code"), item.get("type"), item.get("action"))
                           == (word, target_code, str(target_type or "Phrase"), "Create")]
            target_create = next(item for item in full_plan_items
                                 if (item.get("word"), item.get("code"), item.get("action"))
                                 == (word, target_code, "Create"))
            if (
                refreshed.get("success") is not True
                or str(refreshed.get("batchId") or "") != current_batch_id
                or refreshed.get("contentVersion") != appended_version
                or len(original_rows) != 1 or len(target_rows) != 1
                or {**_shift_draft_semantics(original_rows[0]), "id": source_draft_item["id"]} != source_draft_item
                or not _shift_draft_row_matches_plan(target_rows[0], target_create)
            ):
                return partial_source_shift("草稿版本或原条目已变化，未继续删除")
            targets = [_canonical_delete_target(original_rows[0])]
            target_digest = hashlib.sha256(json.dumps({
                "batchId": current_batch_id, "contentVersion": appended_version, "targets": targets,
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            cleanup = await keytao_batch_remove_draft_items(
                platform, platform_id, [source_draft_item["id"]], batch_id=current_batch_id,
                expected_content_version=appended_version,
                expected_target_digest=target_digest, expected_targets=targets,
            )
        except Exception as error:
            logger.error(f"[keytao_shift_phrase_code] source cleanup error: {type(error).__name__}")
            return partial_source_shift("移除结果无法确认", uncertain=True)
        if cleanup.get("success") is not True or cleanup.get("uncertain"):
            return partial_source_shift(str(cleanup.get("message") or "旧条目移除失败"),
                                        uncertain=bool(cleanup.get("uncertain")))
        if (
            str(cleanup.get("batchId") or "") != current_batch_id
            or cleanup.get("contentVersion") != appended_version + 1
            or cleanup.get("successCount") != 1 or cleanup.get("failedCount")
            or not isinstance(cleanup.get("draftItems"), list)
            or any(not isinstance(item, dict) or str(item.get("id")) == str(source_draft_item["id"])
                   for item in cleanup["draftItems"])
            or not any((item.get("word"), item.get("code"), item.get("type"), item.get("action"))
                       == (word, target_code, str(target_type or "Phrase"), "Create")
                       for item in cleanup["draftItems"])
        ):
            return partial_source_shift("旧条目移除回执不完整", uncertain=True)
        write_result["removedDraftIds"] = [source_draft_item["id"]]
        write_result["contentVersion"] = cleanup["contentVersion"]
        write_result["draft_snapshot"] = {
            "count": len(cleanup["draftItems"]), "items": cleanup["draftItems"],
            "summary": compute_draft_summary(cleanup["draftItems"]),
        }
        write_result["sourceCleanup"] = "applied"
        write_result["message"] = f"已将「{word}」从 {_source_code} 顺延到 {target_code}"
    if plan.get("shifted"):
        shifted_text = "；".join(
            f"{item['word']} {item['fromCode']}→{item['toCode']}"
            for item in plan.get("shifted", [])
        )
        write_result["message"] = f"{write_result.get('message', '已写入草稿')}；顺延：{shifted_text}"
    return _inject_known_batch_url(write_result, current_batch_id)


TOOLS += [
    {
        "type": "function",
        "function": {
            "name": "keytao_batch_add_to_draft",
            "description": (
                "批量将词条加入草稿。适合一次提交多个词条或成对修改（如跨分类迁移）时使用。"
                "首次调用只返回完整预览，不写入；所有条目和风险（包括重码、跳过更短空位）都必须由用户明确确认。"
                "确认时必须原样携带服务端返回的 batchId、contentVersion 和 warningDigest，快照变化会拒绝写入。"
                "跨分类迁移已有词条（如将补充词条挪到词组分区）：先用 keytao_lookup_by_code 或 keytao_lookup_by_word 核实原词文本、编码与当前分类；"
                "若已在目标分类则直接说明无需修改；否则立即直接调用本工具成对传入 [{\"action\":\"Delete\",\"word\":原词,\"code\":编码,\"type\":原分类}, {\"action\":\"Create\",\"word\":原词,\"code\":编码,\"type\":目标分类}] 获取服务端只读预览"
                "（不要调用 keytao_encode，不要用 Change，也不要先用纯文本向用户追问或提供选项）。"
                "收到 requiresConfirmation=true 预览后，向用户清楚列出拟删除与拟新增条目（含原分类与目标分类）及警告，并用陈述句提示回复「确认」「确认并提交」或「取消」。"
                "删除词库已有词条时先用 lookup 核实原词与原分类，再传 Delete(type=原分类) 获取预览；批量换字（用户已给旧词和编码）直接传 Change(old_word, word, code) 获取预览。"
                "如需把词插入已占用编码并顺延后续词，必须先使用 keytao_shift_phrase_code，不要手工计算顺延。"
                "操作完成后返回成功数、失败数及当前草稿快照。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "要添加的词条列表",
                        "items": {
                            "type": "object",
                            "properties": {
                                "word": {"type": "string", "description": "词条内容"},
                                "code": {"type": "string", "description": "键道编码（纯字母）"},
                                "action": {
                                    "type": "string",
                                    "enum": ["Create", "Change", "Delete"],
                                    "description": "操作类型，默认 Create",
                                },
                                "old_word": {
                                    "type": "string",
                                    "description": "【Change 操作必填】修改前的原词条内容，不传后端会拒绝",
                                },
                                "type": {
                                    "type": "string",
                                    "enum": ["Single", "Phrase", "Supplement", "Symbol", "Link", "CSS", "CSSSingle", "English"],
                                    "description": "词条类型。用户明确指定类型时必须传：声笔笔=CSS，声笔笔单字=CSSSingle，词组=Phrase，单字=Single，补充=Supplement，符号=Symbol，链接=Link，英文=English。Change/Delete 若不传会默认词组，可能改错词库。",
                                },
                                "remark": {
                                    "type": "string",
                                    "description": (
                                        "审词备注。若本轮调用过 keytao_prepare_reviewed_add，必须完整传入该词的读音、"
                                        "来源和自动审核结论；批次会按任一需管理员项锁定整批人工审核。"
                                    ),
                                },
                            },
                            "required": ["word", "code"],
                        },
                    },
                    "confirmed": {
                        "type": "boolean",
                        "description": "当工具首次返回 requiresConfirmation=true 后，用户确认继续时必须设置为 true。默认 false",
                    },
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_shift_phrase_code",
            "description": (
                "将一个词改到指定编码，并按每个被挤走词自己的 keytao_encode 候选编码链逐个顺延；"
                "也支持同码重排与双词互换位置（先用 lookup 核实涉及词条所在编码，再传 word=新顺序首词、target_code=共同编码、ordered_words=[新顺序完整词条列表]）。"
                "会检查目标编码是否是目标词的有效编码、每个顺延目标是否可继续挪动或为空，"
                "会把与完整计划精确相同的现有草稿行合并为已满足项，只对剩余 delta 做严格预览；"
                "内容不同的相关草稿行会逐条报告冲突并要求选择处理方式。返回 shiftPlan.shifted 说明顺延了哪些词。"
                "用户要求改码、插入已占用编码、抢占码位、同码调序、互换位置时优先使用此工具（空码批量改码也可用 keytao_batch_add_to_draft 成对传 Delete(原码,原分类)+Create(新码,原分类)）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {"type": "string", "description": "要移动/插入的目标词；同码重排或互换时传新顺序排第一的词"},
                    "target_code": {"type": "string", "description": "目标编码（纯字母），如 hyfio；同码重排时传共同编码"},
                    "ordered_words": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：同码重排、双词互换或多词指定顺序时，按目标先后顺序列出全部涉及词条（首项须等于 word）",
                    },
                    "expected_codes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：多词分别改到指定编码时，与 ordered_words 一一对应的目标编码列表",
                    },
                },
                "required": ["word", "target_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_batch_remove_draft_items",
            "description": (
                "批量从草稿中删除词条，通过条目 ID 列表指定要删除的内容。"
                "只能删除属于当前用户且处于草稿状态的条目。"
                "禁止在普通改码请求中批量删除大量草稿条目；只有用户明确要求删除/清空/撤销/只保留指定条目时才可批量删除。"
                "清空草稿或只保留指定条目时，先调用 keytao_list_draft_items 获取当前全部草稿条目 ID，再将要删除的条目 ID 列表传入本工具获取预览确认（只保留场景排除需保留词条的 ID）。"
                "操作完成后返回成功数、失败信息及当前草稿快照。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ids": {
                        "type": "array",
                        "description": "要删除的草稿条目 ID 列表（整数）",
                        "items": {"type": "integer"},
                    }
                },
                "required": ["ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_recall_batch",
            "description": (
                "撤回最近一次提审，将批次从\"审核中\"状态恢复为草稿。"
                "⚠️ 仅当用户明确说\"撤回\"、\"撤销提交\"、\"取消提审\"时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keytao_get_batch_preview",
            "description": (
                "获取当前草稿批次的 diff 预览。"
                "返回 summary（新增/修改/删除数量）和 diff_text（文字版 unified diff，含上下文行）。"
                "用户查看草稿时，优先调用此工具（而非 keytao_list_draft_items），以便展示完整 diff 效果。"
                "若需要条目 ID 进行删除操作，再补充调用 keytao_list_draft_items。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "batch_id": {
                        "type": "string",
                        "description": "可选：要查看的批次编号，必须是本轮工具结果里出现过的 batchId；不传表示当前草稿"
                    }
                },
                "required": [],
            },
        },
    },
]


# Tool registry for dynamic calling
TOOL_FUNCTIONS = {
    "_community_approve_submitted_batch": _community_approve_submitted_batch,
    "keytao_pending_items_by_words": keytao_pending_items_by_words,
    "keytao_create_phrase": keytao_create_phrase,
    "keytao_submit_batch": keytao_submit_batch,
    "keytao_list_draft_items": keytao_list_draft_items,
    "keytao_remove_draft_item": keytao_remove_draft_item,
    "keytao_update_draft_item_weight": keytao_update_draft_item_weight,
    "keytao_batch_add_to_draft": keytao_batch_add_to_draft,
    "keytao_batch_remove_draft_items": keytao_batch_remove_draft_items,
    "keytao_shift_phrase_code": keytao_shift_phrase_code,
    "keytao_recall_batch": keytao_recall_batch,
    "keytao_get_batch_preview": keytao_get_batch_preview,
}
