"""Format GitHub dictionary release notifications for group chat."""
from typing import Any

try:
    from .url_format import public_base_for_platform, separate_url_boundaries
except ImportError:  # pragma: no cover - standalone spec_from_file_location tests
    from keytao_bot.utils.url_format import public_base_for_platform, separate_url_boundaries

_GITHUB_REPO = "https://github.com/xkinput/KeyTao"
_MAX_MANUAL_COMMITS = 8


def _value(data: dict[str, Any], camel_key: str, snake_key: str) -> Any:
    return data.get(camel_key) if data.get(camel_key) is not None else data.get(snake_key)


def _clean_single_line(value: Any, max_len: int = 160) -> str:
    if not isinstance(value, str):
        return ""
    first_line = value.strip().splitlines()[0].strip() if value.strip() else ""
    return first_line[:max_len]


def _dedupe_strings(values: Any, *, max_len: int = 160) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        cleaned = _clean_single_line(item, max_len=max_len)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def build_manual_release_notification(data: dict[str, Any]) -> str:
    """Format a group chat announcement for a manually published KeyTao version tag."""
    tag_name = _clean_single_line(
        _value(data, "tagName", "tag_name") or _value(data, "releaseTag", "release_tag"),
        max_len=64,
    )
    release_url = _clean_single_line(
        _value(data, "releaseUrl", "release_url"),
        max_len=300,
    ) or (f"{_GITHUB_REPO}/releases/tag/{tag_name}" if tag_name else f"{_GITHUB_REPO}/releases")
    install_url = _clean_single_line(
        _value(data, "installUrl", "install_url"),
        max_len=300,
    ) or f"{public_base_for_platform('qq')}/install"
    raw_message = _clean_single_line(data.get("message"), max_len=200)
    custom_message = (
        raw_message
        if raw_message and raw_message.lower() != f"release {tag_name}".lower()
        else ""
    )
    commits = _dedupe_strings(data.get("commits"), max_len=140)
    contributors = _dedupe_strings(data.get("contributors"), max_len=64)

    lines = [
        f"KeyTao 新版本 {tag_name} 已发布！" if tag_name else "KeyTao 新版本已发布！",
        f"发布说明：{release_url}",
    ]
    if custom_message:
        lines.append(f"版本说明：{custom_message}")

    if commits:
        lines.extend(["", "本次更新："])
        for subject in commits[:_MAX_MANUAL_COMMITS]:
            lines.append(f"• {subject}")
        if len(commits) > _MAX_MANUAL_COMMITS:
            lines.append(f"• …其余 {len(commits) - _MAX_MANUAL_COMMITS} 条更新详见发布页")

    if contributors:
        lines.extend([
            "",
            f"本次参与贡献（{len(contributors)} 位）：",
            "、".join(contributors),
            "感谢以上贡献者对键道的支持！",
        ])

    lines.append("")
    if tag_name:
        lines.append(
            f"通用方案包 keytao-{tag_name}.zip 正在自动打包发布，稍后可前往安装页更新：{install_url}"
        )
    else:
        lines.append(f"通用方案包正在自动打包发布，稍后可前往安装页更新：{install_url}")
    return separate_url_boundaries("\n".join(lines))


def _format_type_stat(stat: dict[str, Any]) -> str:
    type_name = str(stat.get("type") or stat.get("typeName") or "未分类").strip()
    parts = []
    for key, label in (("create", "新增"), ("change", "修改"), ("delete", "删除")):
        try:
            count = int(stat.get(key) or 0)
        except (TypeError, ValueError):
            count = 0
        if count > 0:
            parts.append(f"{label} {count}")
    return f"• {type_name}：{'，'.join(parts)}" if parts else ""


def build_github_sync_notification(data: dict[str, Any]) -> str:
    pr_url = _value(data, "prUrl", "pr_url")
    release_url = _value(data, "releaseUrl", "release_url")
    release_tag = _value(data, "releaseTag", "release_tag")
    pending_count = data.get("pendingSyncBatches")
    sync_summary = data.get("syncSummary") or data.get("sync_summary")

    lines = [
        "本喵已完成 GitHub 词库同步并发布。",
        f"同步 PR：{pr_url}",
    ]
    if release_tag or release_url:
        lines.append(f"Release：{release_tag or '已发布'}")
    if release_url:
        lines.append(f"发布地址：{release_url}")

    if isinstance(sync_summary, dict):
        contributors = [
            str(item).strip()
            for item in sync_summary.get("contributors", [])
            if str(item).strip()
        ]
        total_entries = sync_summary.get("totalEntries")
        stats = sync_summary.get("stats", [])
        if isinstance(stats, list):
            stats_total = 0
            for stat in stats:
                if not isinstance(stat, dict):
                    continue
                for key in ("create", "change", "delete"):
                    try:
                        stats_total += max(0, int(stat.get(key) or 0))
                    except (TypeError, ValueError):
                        pass
            if stats_total > 0:
                total_entries = stats_total

        lines.extend(["", "本次更新："])
        if total_entries is not None:
            lines.append(f"• 总计 {total_entries} 条词条")
        if isinstance(stats, list):
            lines.extend(
                formatted
                for stat in stats
                if isinstance(stat, dict) and (formatted := _format_type_stat(stat))
            )

        if contributors:
            lines.extend([
                "",
                f"本次词库贡献者（{len(contributors)} 位）：",
                "、".join(contributors),
                "感谢以上贡献者对键道词库的完善！",
            ])

    if pending_count is not None:
        lines.extend(["", f"本次触发时待同步批次：{pending_count} 个。"])
    if release_tag:
        lines.append(f"通用方案包 keytao-{release_tag}.zip 正在打包发布，完成后即可更新词库。")
    else:
        lines.append("请大家检查并及时更新词库。")
    return "\n".join(lines)
