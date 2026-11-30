"""Look-back over recent training so the daily coach can notice training gaps.

The workout analyses in MongoDB only cover days the athlete has opened/synced in
sidekick, so a run of empty days there can mean "didn't train" or just "didn't
sync". This module therefore asks the activity source directly — Intervals.icu
when configured (the athlete's primary feed since its direct Garmin integration),
Strava otherwise — and reports which source answered. When neither answers, the
summary says the history is unavailable rather than reporting an empty (and
misleading) record.

Planned sessions and the athlete's own day notes ("Sick", "Travel") over the same
window are included so the coach can tell a deliberate break from a missed block.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
import requests

from clients.intervals_icu.client import (
    IntervalsIcuClient,
    IntervalsIcuError,
    IntervalsIcuNotConfigured,
)
from clients.strava.client import StravaClient
from database.athlete_repository import AthleteRepository
from models.athlete import AthleteSettings
from models.plan import PlannedActivity

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 28
# A run of this many consecutive days without activity is reported as a gap. Two
# rest days in a row is routine; three or more is worth the coach's attention.
MIN_GAP_DAYS = 3

HistorySource = Literal["intervals_icu", "strava", "unavailable"]


@dataclass(frozen=True)
class CompletedActivity:
    date: str  # YYYY-MM-DD, athlete-local
    sport: str
    duration_min: int


async def fetch_completed_activities(
    athlete_id: int,
    settings: AthleteSettings,
    athlete_repo: AthleteRepository,
    start: date,
    end: date,
) -> tuple[HistorySource, list[CompletedActivity]]:
    """Completed activities in [start, end] (athlete-local dates), from the first
    source that answers."""
    try:
        client = IntervalsIcuClient.from_athlete_settings(settings)
    except IntervalsIcuNotConfigured:
        client = None
    if client is not None:
        try:
            raw = await client.get_activities(start, end)
            return "intervals_icu", [_from_intervals(a) for a in raw if _local_date_str(a)]
        except (IntervalsIcuError, httpx.HTTPError) as e:
            logger.warning(
                "Intervals.icu activity look-back failed for athlete %s: %s; trying Strava",
                athlete_id,
                e,
            )

    tz = ZoneInfo(settings.timezone)
    after = datetime.combine(start, time.min, tzinfo=tz)
    before = datetime.combine(end + timedelta(days=1), time.min, tzinfo=tz)
    try:
        strava = await StravaClient.from_athlete_id(athlete_id, athlete_repo)
        activities = await asyncio.to_thread(strava.fetch_activities_between, after, before)
    except (ValueError, requests.RequestException) as e:
        # ValueError: no stored Strava tokens for this athlete.
        logger.warning("Strava activity look-back failed for athlete %s: %s", athlete_id, e)
        return "unavailable", []
    return "strava", [
        CompletedActivity(
            date=a.start_date_local.date().isoformat(),
            sport=a.sport_type,
            duration_min=round((a.moving_time or 0) / 60),
        )
        for a in activities
    ]


def _local_date_str(activity: dict[str, Any]) -> str | None:
    value = activity.get("start_date_local") or activity.get("start_date")
    return str(value)[:10] if value else None


def _from_intervals(activity: dict[str, Any]) -> CompletedActivity:
    moving = activity.get("moving_time") or activity.get("elapsed_time") or 0
    return CompletedActivity(
        date=_local_date_str(activity) or "",
        sport=str(activity.get("type") or "unknown"),
        duration_min=round(moving / 60),
    )


def _day_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def summarize_training_history(
    analysis_date: str,
    source: HistorySource,
    activities: list[CompletedActivity],
    planned: list[PlannedActivity],
    day_notes: dict[str, list[str]],
    lookback_days: int = LOOKBACK_DAYS,
) -> dict[str, Any]:
    """Deterministic gap summary the coach quotes instead of counting days itself.

    The analysis day is included in the window but excluded from gap runs: the
    athlete may simply not have trained *yet* today, so only completed days count
    towards an ongoing gap.
    """
    end = date.fromisoformat(analysis_date)
    start = end - timedelta(days=lookback_days - 1)
    window = {"start_date": start.isoformat(), "end_date": analysis_date, "days": lookback_days}

    if source == "unavailable":
        return {
            "source": source,
            "window": window,
            "note": (
                "Activity history could not be retrieved. Do not infer a training gap "
                "from missing data."
            ),
        }

    by_day: dict[str, list[CompletedActivity]] = {}
    for a in activities:
        by_day.setdefault(a.date, []).append(a)
    planned_by_day: dict[str, list[PlannedActivity]] = {}
    for p in planned:
        if p.sport != "day_off":
            planned_by_day.setdefault(p.date, []).append(p)

    days = _day_range(start, end)
    completed_days = days[:-1]

    gaps: list[dict[str, Any]] = []
    run: list[date] = []

    def _close_run(ongoing: bool) -> None:
        if len(run) >= MIN_GAP_DAYS:
            day_strs = [d.isoformat() for d in run]
            gap: dict[str, Any] = {
                "start_date": day_strs[0],
                "end_date": day_strs[-1],
                "days": len(run),
                "ongoing": ongoing,
                # A run touching the window start may extend further back.
                "may_extend_before_window": run[0] == start,
                "planned_sessions_missed": sum(len(planned_by_day.get(d, [])) for d in day_strs),
            }
            notes = [n for d in day_strs for n in day_notes.get(d, [])]
            if notes:
                gap["athlete_day_notes"] = notes
            gaps.append(gap)

    for d in completed_days:
        if d.isoformat() in by_day:
            _close_run(ongoing=False)
            run = []
        else:
            run.append(d)
    _close_run(ongoing=True)

    training_dates = sorted(by_day)
    last_activity_date = training_dates[-1] if training_dates else None

    def _week_stats(week_end: date) -> dict[str, Any]:
        week = [week_end - timedelta(days=i) for i in range(7)]
        acts = [a for d in week for a in by_day.get(d.isoformat(), [])]
        return {
            "training_days": sum(1 for d in week if d.isoformat() in by_day),
            "sessions": len(acts),
            "total_minutes": sum(a.duration_min for a in acts),
        }

    return {
        "source": source,
        "window": window,
        "trained_today": analysis_date in by_day,
        "last_activity_date": last_activity_date,
        "days_since_last_activity": (
            (end - date.fromisoformat(last_activity_date)).days if last_activity_date else None
        ),
        "no_activity_in_window": last_activity_date is None,
        "gaps": gaps,
        "ongoing_gap": gaps[-1] if gaps and gaps[-1]["ongoing"] else None,
        "last_7_days": _week_stats(end),
        "previous_7_days": _week_stats(end - timedelta(days=7)),
        "daily": [
            {
                "date": d.isoformat(),
                "activities": [
                    {"sport": a.sport, "duration_min": a.duration_min}
                    for a in by_day.get(d.isoformat(), [])
                ],
                "planned_sessions": len(planned_by_day.get(d.isoformat(), [])),
            }
            for d in days
        ],
    }
