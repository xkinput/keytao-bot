"""Read and render the public KeyTao dictionary status sources."""

import asyncio
from datetime import datetime, timedelta, timezone
import re

from . import http_client
from .pending_confirmation import ServerBackedQueryReply


DICTIONARY_STATUS_TOPICS = ("overview", "updates", "sync", "pending")
SYNC_HISTORY_LIMIT = 6
_GITHUB_REPO = "https://github.com/xkinput/KeyTao"
_DISPLAY_TIMEZONE = timezone(timedelta(hours=8))
_VERSION = re.compile(r"v?\d{1,8}(?:\.\d{1,8}){1,3}(?:[-+][a-zA-Z0-9.-]{1,24})?")
_BATCH_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
_SYNC_STATUS = {
    "Pending": "等待开始", "Running": "进行中", "Completed": "已完成",
    "Failed": "失败", "Cancelled": "已取消",
}


async def _public_json(path: str, **params) -> dict:
    import httpx

    try:
        async with asyncio.timeout(6):
            client = await http_client.get_keytao_client()
            response = await client.get(f"{http_client.get_keytao_url()}{path}", params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, TimeoutError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


async def lookup_code_prefix(root: str, limit: int) -> list[dict] | None:
    """Read a bounded, complete public prefix result. Never rank a partial page."""
    if not re.fullmatch(r"[a-z]{2,6}", root):
        return None
    rows = []
    seen = set()
    total = None
    page = 1
    try:
        async with asyncio.timeout(8):
            while True:
                result = await _public_json("/api/phrases/by-code", code=root, page=page)
                info, items = result.get("pagination"), result.get("phrases")
                if not isinstance(info, dict) or not isinstance(items, list) or not all(
                    _count(info.get(k)) for k in ("total", "pageSize", "page", "totalPages")
                ):
                    return None
                if total is None:
                    total = info["total"]
                if (info["page"] != page or info["pageSize"] != 6 or info["total"] != total
                        or total > limit or info["totalPages"] != (total + 5) // 6
                        or len(items) != min(6, total - len(rows))):
                    return None
                for row in items:
                    if (not isinstance(row, dict) or not _count(row.get("id"))
                            or not row["id"] or row["id"] in seen
                            or not isinstance(row.get("word"), str) or not row["word"].strip()
                            or not isinstance(row.get("code"), str) or not row["code"].startswith(root)
                            or not re.fullmatch(r"[a-z]{2,12}", row["code"])):
                        return None
                    seen.add(row["id"])
                    rows.append({k: row.get(k) for k in ("word", "code", "type", "weight")})
                if len(rows) == total:
                    return rows
                page += 1
    except TimeoutError:
        return None


def _timestamp(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is not None:
                return parsed.astimezone(_DISPLAY_TIMEZONE)
        except (ValueError, OverflowError):
            pass
    return None


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _pending_line(data: dict, base: str) -> str:
    pagination = data.get("pagination")
    total = pagination.get("total") if isinstance(pagination, dict) else None
    if not _count(total):
        return f"暂时查不到公开待审批次数量。改词批次 {base}/"
    checked_at = datetime.now(_DISPLAY_TIMEZONE).strftime("%m-%d %H:%M")
    return f"截至 {checked_at}（UTC+8），公开队列有 {total} 个已提交待审核的改词批次。来源 {base}/"


def _release_lines(data: dict, base: str) -> str:
    version = data.get("version")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        return f"暂时查不到 GitHub 最新词库版本。安装页 {base}/install"
    published = _timestamp(data.get("publishedAt"))
    when = f"，{published:%Y-%m-%d %H:%M}（UTC+8）发布" if published else ""
    lines = [f"GitHub 最新词库版本 {version}{when}。"]
    body = data.get("body")
    if isinstance(body, str) and (match := re.search(r"^- 总计：\*\*(\d{1,8})\*\* 条词条$", body[:4000], re.M)):
        lines.append(f"发布说明记录了 {match[1]} 条词条变更。")
    lines.append(f"发布说明 {_GITHUB_REPO}/releases/tag/{version}")
    asset = data.get("downloadUrl")
    asset_prefix = f"{_GITHUB_REPO}/releases/download/{version}/"
    if isinstance(asset, str) and re.fullmatch(re.escape(asset_prefix) + r"keytao-[a-zA-Z0-9._+-]{1,80}\.zip", asset):
        lines.append(f"通用方案包 {asset}")
    return "\n".join(lines)


def _sync_record(task: dict, when: datetime | None = None) -> str:
    status = _SYNC_STATUS[task["status"]]
    batches = task.get("batches")
    count = f"，关联 {len(batches)} 个改词批次" if isinstance(batches, list) else ""
    time_text = f"{when:%Y-%m-%d %H:%M}（UTC+8）" if when else ""
    line = f"{time_text}{status}{count}"
    stats = task.get("totalStats")
    if isinstance(batches, list) and batches and isinstance(stats, dict):
        added, changed, deleted = (stats.get(key) for key in ("add", "change", "delete"))
        if all(_count(value) for value in (added, changed, deleted)):
            line += f"，批次提案包含新增 {added}、修改 {changed}、删除 {deleted}"
    return line + "。"


def _sync_lines(data: dict, base: str, topic: str) -> str:
    source = f"同步历史 {base}/sync"
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        return f"暂时查不到 GitHub 同步记录。{source}"
    if not tasks:
        return f"目前没有 GitHub 同步记录。{source}"
    tasks = tasks[:SYNC_HISTORY_LIMIT]
    if any(not isinstance(task, dict) or not isinstance(task.get("status"), str)
           or task["status"] not in _SYNC_STATUS for task in tasks):
        return f"暂时无法核实 GitHub 同步状态。{source}"
    completed = sorted(
        ((when, task) for task in tasks if task["status"] == "Completed"
         and (when := _timestamp(task.get("completedAt"))) is not None),
        key=lambda item: item[0], reverse=True,
    )
    if topic == "updates" and completed:
        lines = ["近期 GitHub 同步完成记录（最多三次）"]
        lines.extend(_sync_record(task, when) for when, task in completed[:3])
    else:
        latest = tasks[0]
        lines = [] if completed and latest is completed[0][1] else [
            "最近发起的 GitHub 同步 " + _sync_record(latest, _timestamp(latest.get("createAt"))),
        ]
        if completed:
            when, task = completed[0]
            lines.append("最近完成的 GitHub 同步 " + _sync_record(task, when))
            pr = task.get("githubPrUrl")
            if isinstance(pr, str) and re.fullmatch(re.escape(_GITHUB_REPO) + r"/pull/[1-9]\d{0,9}", pr):
                lines.append(f"同步 PR {pr}")
            batches = task.get("batches")
            if topic == "sync" and isinstance(batches, list) and batches:
                links = []
                for item in batches[:3]:
                    batch_id = item.get("id") if isinstance(item, dict) else None
                    if isinstance(batch_id, str) and _BATCH_ID.fullmatch(batch_id):
                        total = item.get("totalPullRequests")
                        label = f"{total} 条提案 " if _count(total) else ""
                        links.append(f"{label}{base}/batch/{batch_id}")
                if links:
                    lines.extend(["关联批次链接（节选）", *links])
        else:
            lines.append(f"最近 {len(tasks)} 次任务中没有可核实的完成时间。")
    return "\n".join([*lines, source])


async def keytao_dictionary_status(topic: str) -> dict:
    """Return bounded status text from the same public APIs as the website."""
    if topic not in DICTIONARY_STATUS_TOPICS:
        raise ValueError("Unknown dictionary status topic")
    requests = {}
    if topic in {"overview", "updates"}:
        requests["release"] = _public_json("/api/install/latest-release", platform="github")
    if topic in {"overview", "updates", "sync"}:
        requests["sync"] = _public_json("/api/sync-to-github/tasks", page=1, pageSize=SYNC_HISTORY_LIMIT)
    if topic in {"overview", "pending"}:
        requests["pending"] = _public_json("/api/batches", status="Submitted", pageSize=1)
    data = dict(zip(requests, await asyncio.gather(*requests.values())))
    base = http_client.DEFAULT_KEYTAO_API_BASE
    sections = []
    if "release" in data:
        sections.append(_release_lines(data["release"], base))
    if "sync" in data:
        sections.append(_sync_lines(data["sync"], base, topic))
    if "pending" in data:
        sections.append(_pending_line(data["pending"], base))
    return {"summary": "\n\n".join(sections)}


def parse_dictionary_status_topic(message: str) -> str | None:
    """Recognize standalone status questions before word and draft routing."""
    text = re.sub(r"\s+", "", message).strip().rstrip("。！!？?～~")
    if re.fullmatch(r"(?:查(?:看)?|看看|看下)?(?:键道)?词库(?:动态|概况|近况)", text):
        return "overview"
    if not text or re.search(r"[「『“\"]|不要|别查|触发|重跑|重新同步|怎么打|如何打|怎么同步|如何同步", text):
        return None
    sync = bool(
        re.search(r"git(?:hub)?(?:的)?同步|同步(?:到)?git(?:hub)?", text, re.I)
        and re.search(r"最近|近期|上(?:次|一批|批)|最新|历史|进度|状态|记录|详情|批次|成功了吗|什么时候", text)
    )
    updates = bool(
        "词库" in text and re.search(r"更新|变更|变化|发布|版[本次]|最新版|方案包", text)
        and re.search(r"最近|近期|上次|最新|记录|历史|什么时候|怎么下载|有更新|更新了什么|更新了哪些", text)
    )
    pending = bool(
        re.search(r"待审(?:核)?(?:的)?(?:草稿|改词批次|批次|数量|队列)|(?:草稿|批次|词库)(?:还|在|是)*待审", text)
        and re.search(r"多少|几(?:个|批|份)|数量|队列", text)
    )
    if pending and re.search(r"(?:我|你|他|她|别人)(?:的|还有|现在|有|提交)|个人|用户的", text):
        return None
    if pending and not (sync or updates):
        question = re.sub(
            r"^(?:请|帮我|麻烦|查看|查一下|查查|看看|看下|问下|还有|还剩|仍有|一共有|共有|有|"
            r"目前|当前|现在|近期|最近|全站|全局|公开|键道|系统(?:里|内)?)+",
            "", text,
        )
        if not re.match(r"多少|几(?:个|批|份)|待审|草稿|批次|改词|词库", question):
            return None
    if not (sync or updates or pending):
        return None
    from ..harness.authorization_grammar import looks_like_mutation_grammar_gap, message_authorizes_mutation

    if message_authorizes_mutation(message) or looks_like_mutation_grammar_gap(message):
        return None
    if pending and (sync or updates):
        return "overview"
    return "pending" if pending else "sync" if sync else "updates"


async def dictionary_status_reply(message: str) -> ServerBackedQueryReply | None:
    topic = parse_dictionary_status_topic(message)
    if topic is None:
        return None
    result = await keytao_dictionary_status(topic)
    return ServerBackedQueryReply(result["summary"])
