"""UTC timestamp normalization and asset keyword matching utilities."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from hengseng.schemas import AssetConfig

_REL_EN = re.compile(r"(\d+)\s*(minute|min|hour|hr|day)s?\s*ago", re.IGNORECASE)
_REL_KO = re.compile(r"(\d+)\s*(분|시간|일)\s*전")
_REL_ZH = re.compile(r"(\d+)\s*(分鐘|小時|天|日)\s*前")
_NAVER_DT = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})\s+(\d{2}):(\d{2})")


def parse_timestamp_utc(
    raw_ts: str | int | float | datetime | None,
    default_tz: str = "UTC",
    reference_utc: datetime | None = None,
) -> datetime:
    """Parse heterogeneous timestamps (ISO, epoch, Naver dots, relative KR/ZH/EN) into UTC."""
    now = reference_utc or datetime.now(UTC)
    if raw_ts is None:
        return now

    if isinstance(raw_ts, datetime):
        if raw_ts.tzinfo is None:
            return raw_ts.replace(tzinfo=ZoneInfo(default_tz)).astimezone(UTC)
        return raw_ts.astimezone(UTC)

    if isinstance(raw_ts, (int, float)):
        ts_val = float(raw_ts)
        if ts_val > 1e12:
            ts_val /= 1000.0
        return datetime.fromtimestamp(ts_val, tz=UTC)

    text = str(raw_ts).strip()
    if not text:
        return now

    if text.isdigit():
        return parse_timestamp_utc(int(text), default_tz=default_tz, reference_utc=now)

    # Relative patterns
    if m := _REL_EN.search(text):
        val, unit = int(m.group(1)), m.group(2).lower()
        delta = (
            timedelta(minutes=val)
            if unit.startswith("min")
            else timedelta(hours=val)
            if unit.startswith(("hour", "hr"))
            else timedelta(days=val)
        )
        return (now - delta).astimezone(UTC)

    if m := _REL_KO.search(text):
        val, unit = int(m.group(1)), m.group(2)
        delta = (
            timedelta(minutes=val)
            if unit == "분"
            else timedelta(hours=val)
            if unit == "시간"
            else timedelta(days=val)
        )
        return (now - delta).astimezone(UTC)

    if m := _REL_ZH.search(text):
        val, unit = int(m.group(1)), m.group(2)
        delta = (
            timedelta(minutes=val)
            if unit == "分鐘"
            else timedelta(hours=val)
            if unit == "小時"
            else timedelta(days=val)
        )
        return (now - delta).astimezone(UTC)

    # Naver dot format: 2026.11.28 14:30
    if m := _NAVER_DT.search(text):
        dt = datetime(
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
            tzinfo=ZoneInfo(default_tz),
        )
        return dt.astimezone(UTC)

    # ISO-8601 / RFC-2822 fallback
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(default_tz))
        return dt.astimezone(UTC)
    except ValueError:
        pass

    from email.utils import parsedate_to_datetime

    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(default_tz))
        return dt.astimezone(UTC)
    except Exception:
        return now


def matches_asset(text: str, asset: AssetConfig) -> bool:
    """Match an asset by exact ticker/code tokens or localized names and keywords."""
    lowered = text.lower()
    for token in [asset.ticker, asset.local_code, *asset.cashtags, *asset.keywords]:
        if not token:
            continue
        candidate = token.lower()
        if candidate.isascii() and re.fullmatch(r"[\w$#.-]+", candidate):
            if re.search(rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])", lowered):
                return True
        elif candidate in lowered:
            return True
    return False
