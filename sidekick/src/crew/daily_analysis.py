"""Daily LLM analysis crew for a single training day."""

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from crewai import LLM, Agent, Crew, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, ValidationError

from analysis.weekly_intensity import compute_weekly_philosophy_assessment
from config import settings
from crew.prompt_logging import capture_prompt_log, drain_prompt_log
from crew.usage import collect_run_usage
from models.athlete import Athlete
from models.crew_definition import AgentDoc, PhilosophyDoc, TaskDoc
from utils.datetime_utils import convert_datetimes_in_obj
from models.crew_outputs import (
    CoachingOutput,
    MemoryExtractionOutput,
    RestitutionAnalysisOutput,
    WorkoutAnalysisOutput,
)
from analysis.memory_relevance import (
    DayContext,
    select_recovery_memories,
    select_relevant_memories,
)
from models.memory import Memory
from models.daily_entry import DailyEntry
from models.plan import PlannedActivity
from models.week_category import WeekCategoryEntry
from utils.datetime_utils import monday_of

logger = logging.getLogger(__name__)

_RESTITUTION_WINDOW_DAYS = 14

# The deterministic weekly assessment is specific to this philosophy; other
# philosophies get no weekly classification.
_POLARIZED_SLUG = "polarized_80_20"

# Fields from a serialized WorkoutAnalysis passed through to workout_analysis_task
# unchanged. laps, zones and heart_rate_drift are added separately in compacted form
# (see _compact_workout_details) because the task asks for pacing, zone adherence and
# lap-level anomalies. power_histogram stays out: it's large, and the zones plus the
# derived intensity_distribution already cover the same information at prompt resolution.
_WORKOUT_PAYLOAD_KEYS = (
    "activity_id",
    "analysis_type",
    "session",
    "metrics",
    "erg_analysis",
    "has_power_data",
    "has_heart_rate_data",
    "has_cadence_data",
    "intervals_sync_status",
)

# start_time_sec is derivable from the preceding laps' durations, and description is a
# free-text duplicate of label/intensity_type, so neither earns its tokens per lap.
_LAP_EXCLUDED_KEYS = {"start_time_sec", "description"}


def _round_floats(obj: dict[str, Any], ndigits: int = 1) -> dict[str, Any]:
    return {k: round(v, ndigits) if isinstance(v, float) else v for k, v in obj.items()}


def _compact_lap(lap: dict[str, Any]) -> dict[str, Any]:
    kept = {
        k: v
        for k, v in lap.items()
        if k not in _LAP_EXCLUDED_KEYS and v is not None and not (k == "is_erg_mode" and not v)
    }
    return _round_floats(kept)


def _compact_zone_distribution(dist: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    zones = (dist or {}).get("zones")
    if not zones:
        return None
    return [
        {
            "name": z.get("name"),
            "lower": z.get("lower"),
            "upper": z.get("upper"),
            "seconds": round(z.get("seconds") or 0),
            "percent": round(z.get("percent") or 0, 1),
        }
        for z in zones
    ]


def _compact_workout_details(analysis: dict[str, Any]) -> dict[str, Any]:
    """Lap, zone and HR-drift data in a token-lean shape for the workout analyst."""
    details: dict[str, Any] = {}

    laps = analysis.get("laps") or []
    if laps:
        details["laps"] = [_compact_lap(lap) for lap in laps]

    zones_data = analysis.get("zones") or {}
    zones = {
        key: compact
        for key in ("power_zones", "heart_rate_zones")
        if (compact := _compact_zone_distribution(zones_data.get(key)))
    }
    if zones:
        details["zones"] = zones

    drift = analysis.get("heart_rate_drift")
    if drift:
        # hr_per_watt ratios sit well below 1, so one decimal would erase the drift signal.
        details["heart_rate_drift"] = _round_floats(drift, ndigits=3)

    return details


@dataclass
class DailyAnalysisInput:
    athlete: Athlete
    workout_analyses: list[dict[str, Any]]
    planned_activities: list[PlannedActivity]
    date: str
    daily_entries: list[DailyEntry] = field(default_factory=list)
    recent_workout_analyses: list[dict[str, Any]] = field(default_factory=list)
    active_memories: list[Memory] = field(default_factory=list)
    upcoming_races: list[PlannedActivity] = field(default_factory=list)
    week_categories: list[WeekCategoryEntry] = field(default_factory=list)
    agents: dict[str, AgentDoc] = field(default_factory=dict)
    tasks: dict[str, TaskDoc] = field(default_factory=dict)
    philosophy: PhilosophyDoc | None = None
    training_history: dict[str, Any] | None = None


def _philosophy_payload(philosophy: PhilosophyDoc | None) -> dict[str, str] | None:
    """Render a philosophy document as the dict shape embedded in LLM prompts."""
    if not philosophy or not philosophy.display_name:
        return None
    return {
        "name": philosophy.display_name,
        "intensity_targets": philosophy.intensity_targets,
        "coach_guidance": philosophy.coach_guidance,
        "analyst_guidance": philosophy.analyst_guidance,
    }


def _week_category_entry_payload(entry: WeekCategoryEntry) -> dict[str, Any]:
    return {
        "week_start": entry.week_start,
        "category": entry.category.value,
        "set_at": entry.created_at,
        "updated_at": entry.updated_at,
    }


def _week_category_payload(
    week_categories: list[WeekCategoryEntry], analysis_date: str
) -> dict[str, Any] | None:
    """Athlete/coach-declared category for the current and previous week.

    Datetimes are left as-is here; convert_datetimes_in_obj() applied to the
    surrounding payload dict handles the athlete-local-timezone conversion.
    """
    if not week_categories:
        return None
    this_monday = monday_of(analysis_date)
    prev_monday = monday_of((date.fromisoformat(this_monday) - timedelta(days=7)).isoformat())
    by_week = {e.week_start: e for e in week_categories}
    current = by_week.get(this_monday)
    previous = by_week.get(prev_monday)
    if current is None and previous is None:
        return None
    return {
        "current": _week_category_entry_payload(current) if current else None,
        "previous": _week_category_entry_payload(previous) if previous else None,
    }


def require_definition(mapping: dict[str, Any], name: str, kind: str) -> Any:
    """Fetch a seeded definition by name, failing fast with a helpful message."""
    try:
        return mapping[name]
    except KeyError:
        raise RuntimeError(
            f"No {kind} '{name}' found in crew_definitions. "
            "Run scripts/seed_crew_definitions.py to seed defaults."
        ) from None


def _compute_intensity_distribution(analysis: dict[str, Any]) -> dict[str, Any]:
    """Compute low/moderate/high % from zone list positions (philosophy-neutral).

    Zone position mapping (0-based):
      0-1 → low (Zone 1 Recovery + Zone 2 Endurance)
        2 → moderate (Zone 3 Tempo)
       3+ → high (Zone 4 Threshold and above)
    """
    zones_data = analysis.get("zones", {})

    def _extract(zone_list: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not zone_list:
            return None
        total_seconds = sum(z.get("seconds", 0) for z in zone_list)
        if not total_seconds:
            return None
        low = sum(z.get("seconds", 0) for z in zone_list[:2])
        moderate = zone_list[2].get("seconds", 0) if len(zone_list) > 2 else 0
        high = sum(z.get("seconds", 0) for z in zone_list[3:])
        return {
            "low_pct": round(low / total_seconds * 100, 1),
            "moderate_pct": round(moderate / total_seconds * 100, 1),
            "high_pct": round(high / total_seconds * 100, 1),
        }

    power_zones = (zones_data.get("power_zones") or {}).get("zones") if zones_data else None
    if power_zones:
        dist = _extract(power_zones)
        if dist:
            return {**dist, "basis": "power"}

    hr_zones = (zones_data.get("heart_rate_zones") or {}).get("zones") if zones_data else None
    if hr_zones:
        dist = _extract(hr_zones)
        if dist:
            return {**dist, "basis": "hr"}

    return {"low_pct": None, "moderate_pct": None, "high_pct": None, "basis": "unavailable"}


def _athlete_settings_summary(athlete: Athlete) -> dict[str, Any]:
    s = athlete.settings
    result: dict[str, Any] = {}
    if s.heart_rate:
        result["heart_rate"] = {
            "max_hr": s.heart_rate.max,
            "lactate_threshold_hr": s.heart_rate.lt,
            "zones": [{"name": z.name, "min": z.min, "max": z.max} for z in s.heart_rate.hr_zones],
        }
    if s.cycling:
        result["cycling"] = {
            "ftp_watts": s.cycling.ftp,
            "zones": [{"name": z.name, "min": z.min, "max": z.max} for z in s.cycling.power_zones],
        }
    if s.running:
        result["running"] = {
            "ftp_watts": s.running.ftp,
            "zones": [{"name": z.name, "min": z.min, "max": z.max} for z in s.running.power_zones],
        }
    result["timezone"] = s.timezone
    return result


def _build_timeline(
    start_date: str,
    end_date: str,
    daily_entries: list[DailyEntry],
    workout_analyses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge restitution entries and workout analyses into a per-day timeline."""
    assessment_by_activity_id = {
        a.activity_id: a for entry in daily_entries for a in entry.activity_assessments
    }

    def _workout_note_text(a: dict[str, Any]) -> str | None:
        # Manual day notes (added via the "Add day note" UI, e.g. "Day off") are stored as
        # their own synthetic WorkoutAnalysis with the text in session.name, not as feedback
        # on a real activity — see api/workout_routes.py:create_workout_note.
        if a.get("analysis_type") == "note":
            return a.get("session", {}).get("name") or None
        aid = a.get("activity_id")
        assessment = assessment_by_activity_id.get(aid) if aid is not None else None
        return assessment.notes if assessment else None

    restitution_by_date: dict[str, dict[str, Any]] = {}
    for entry in daily_entries:
        if entry.restitution:
            r = entry.restitution
            day = {
                "sleep_hours": r.sleep_hours,
                "sleep_quality": r.sleep_quality,
                "hrv": r.hrv,
                "resting_hr": r.resting_hr,
                "readiness": r.readiness,
            }
            # Surface today's free-text comment as a one-off readiness signal;
            # historical comments are intentionally omitted so they are not
            # folded into multi-day baselines/trends.
            if entry.date == end_date and r.comment:
                day["comment"] = r.comment
            restitution_by_date[entry.date] = day

    training_by_date: dict[str, list[dict[str, Any]]] = {}
    for analysis in workout_analyses:
        session = analysis.get("session", {})
        start_time = session.get("start_time")
        if not start_time:
            continue
        day_str = (
            start_time.date().isoformat() if hasattr(start_time, "date") else str(start_time)[:10]
        )
        training_by_date.setdefault(day_str, []).append(analysis)

    def _aggregate_training(analyses: list[dict[str, Any]]) -> dict[str, Any]:
        tss_values = [
            a.get("metrics", {}).get("training_stress_score")
            for a in analyses
            if a.get("metrics", {}).get("training_stress_score") is not None
        ]
        if_values = [
            a.get("metrics", {}).get("intensity_factor")
            for a in analyses
            if a.get("metrics", {}).get("intensity_factor") is not None
        ]
        total_minutes = sum((a.get("session", {}).get("duration_sec") or 0) / 60 for a in analyses)
        sports = list(
            {
                a.get("session", {}).get("category") or a.get("session", {}).get("sport")
                for a in analyses
                if a.get("session", {}).get("category") or a.get("session", {}).get("sport")
            }
        )

        low_min = moderate_min = high_min = 0.0
        for a in analyses:
            dist = _compute_intensity_distribution(a)
            if dist.get("basis") == "unavailable":
                continue
            duration_min = (a.get("session", {}).get("duration_sec") or 0) / 60
            low_min += duration_min * (dist.get("low_pct") or 0) / 100
            moderate_min += duration_min * (dist.get("moderate_pct") or 0) / 100
            high_min += duration_min * (dist.get("high_pct") or 0) / 100

        workout_notes = [text for a in analyses if (text := _workout_note_text(a))]

        result = {
            "activity_count": len(analyses),
            "total_tss": round(sum(tss_values), 1) if tss_values else None,
            "avg_if": round(sum(if_values) / len(if_values), 3) if if_values else None,
            "total_minutes": round(total_minutes),
            "sports": sports,
            "intensity_distribution_minutes": {
                "low": round(low_min, 1),
                "moderate": round(moderate_min, 1),
                "high": round(high_min, 1),
            },
        }
        if workout_notes:
            result["workout_notes"] = workout_notes
        return result

    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    timeline = []
    current = start
    while current <= end:
        day_str = current.isoformat()
        training_analyses = training_by_date.get(day_str)
        timeline.append(
            {
                "date": day_str,
                "restitution": restitution_by_date.get(day_str),
                "training": _aggregate_training(training_analyses) if training_analyses else None,
            }
        )
        current += timedelta(days=1)

    # Precompute trailing cumulative TSS so the LLM can quote a 2/3-day load
    # figure directly instead of summing per-day values itself (a frequent
    # source of arithmetic errors and fabricated totals). Rest/no-training
    # days contribute 0. Null if the window extends before the data range.
    daily_tss = [
        entry["training"]["total_tss"] if entry["training"] else None for entry in timeline
    ]
    for i, entry in enumerate(timeline):
        for window in (2, 3):
            if i - window + 1 < 0:
                entry[f"rolling_tss_{window}d"] = None
            else:
                window_values = daily_tss[i - window + 1 : i + 1]
                entry[f"rolling_tss_{window}d"] = round(sum(v or 0 for v in window_values), 1)

    return timeline


class _WorkoutDataTool(BaseTool):
    name: str = "get_workout_data"
    description: str = (
        "Retrieve workout analyses and athlete threshold/zone settings for today. "
        "Returns JSON with 'athlete_settings' and 'workouts' keys, plus "
        "'training_philosophy' and a precomputed 'weekly_philosophy_assessment' "
        "(status/description + weekly intensity distribution) when a philosophy is set, "
        "and 'week_category' (current/previous week's declared build/maintain/taper/race/"
        "restitution/recovering intent, each with set_at/updated_at) when the athlete or "
        "coach has set one. Call this first."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _PlansDataTool(BaseTool):
    name: str = "get_plans_data"
    description: str = (
        "Retrieve today's planned activities and athlete settings. "
        "Returns JSON with 'planned_activities' and 'athlete_settings' keys, plus "
        "'training_philosophy' and a precomputed 'weekly_philosophy_assessment' "
        "(status/description + weekly intensity distribution) when a philosophy is set, "
        "and 'week_category' (current/previous week's declared build/maintain/taper/race/"
        "restitution/recovering intent, each with set_at/updated_at) when the athlete or "
        "coach has set one."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _RacesDataTool(BaseTool):
    name: str = "get_upcoming_races"
    description: str = (
        "Retrieve the athlete's season goal race and other upcoming races from "
        "the day being analyzed onward. Returns JSON with 'season_goal' (the "
        "race tagged 'seasongoal', or null if none is planned) and "
        "'upcoming_races' (a list of races tagged 'race', sorted by date, each "
        "with 'date', 'name', 'sport', and 'days_until' — the number of days "
        "from the day being analyzed to the race). A/B races are prioritized: "
        "C races are omitted from 'upcoming_races' whenever an A or B race "
        "falls within the next 3 months."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _MemoryContextTool(BaseTool):
    name: str = "get_athlete_memories"
    description: str = (
        "Retrieve the memories most relevant to this athlete today — durable observations "
        "about patterns, habits, risks, and goals built up over previous sessions. "
        "Returns JSON with an 'active_memories' list, each entry containing scope, "
        "category, content, and confidence. The list is already prioritised for today's "
        "situation (most important and situationally relevant first); use it as context to "
        "personalise your coaching and avoid repeating what the athlete already knows. "
        "There are no filter arguments — the full prioritised set is returned."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _RecoveryMemoryTool(BaseTool):
    name: str = "get_recovery_memories"
    description: str = (
        "Retrieve durable recovery and risk observations about this athlete — recent "
        "illness, injury, life stress, and known recovery patterns built up over "
        "previous sessions. Returns JSON with an 'active_memories' list, each entry "
        "containing scope, category, content, and confidence. Use these to interpret "
        "anomalies in the recovery metrics (e.g. illness explaining elevated resting "
        "HR); they are context, not metrics to average into trends or baselines."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _RestitutionDataTool(BaseTool):
    name: str = "get_restitution_data"
    description: str = (
        "Retrieve the daily recovery/training-load timeline plus the declared week category "
        "for the analysis period. Returns a JSON object with 'timeline' (a JSON array with one "
        "entry per calendar day, each containing 'date', 'restitution' (HRV, resting HR, sleep, "
        "readiness — null if not recorded), and 'training' (TSS, IF, duration — null if no "
        "workouts that day). The most recent day's 'restitution' may also include a 'comment' "
        "field — the athlete's free-text note about today's readiness/recovery (present only "
        "for today). A day's 'training' may separately include 'workout_notes' — a list of "
        "free-text comments the athlete left on that day, whether attached to a specific workout "
        "(e.g. 'heavy legs', 'felt flat') or logged as a standalone day note with no workout "
        "attached (e.g. 'Day off', 'Travel'); present on any day in the window, not just today. "
        "Each entry also "
        "includes precomputed 'rolling_tss_2d' and 'rolling_tss_3d' "
        "— the summed total_tss for that day plus the preceding 1-2 days (null if the window "
        "extends before the data range). Use these directly when citing 2-3 day cumulative "
        "load; do not sum per-day TSS values yourself. 'week_category' (null if never set) has "
        "'current' and 'previous' — each with 'category' (build/maintain/taper/race/"
        "restitution/recovering), 'set_at', and 'updated_at' — the athlete/coach's declared "
        "intent for that week. Call this first."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _TrainingHistoryTool(BaseTool):
    name: str = "get_training_history"
    description: str = (
        "Look back over the athlete's completed training for the past four weeks, read "
        "directly from their activity source, to notice training gaps. Returns JSON with "
        "'source' (intervals_icu/strava, or 'unavailable' — then infer nothing), "
        "'trained_today', 'last_activity_date', 'days_since_last_activity', 'gaps' (runs of "
        "3+ completed days without any activity, each with 'days', 'ongoing', "
        "'planned_sessions_missed' and any 'athlete_day_notes' such as 'Sick' or 'Travel'), "
        "'ongoing_gap' (the gap running up to today, or null), 'last_7_days' and "
        "'previous_7_days' (training_days, sessions, total_minutes), and a per-day 'daily' "
        "list. Today is never counted as part of a gap. Quote these figures; do not count "
        "days yourself."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


class _MemoryDataTool(BaseTool):
    name: str = "get_memory_data"
    description: str = (
        "Retrieve the current active memories for the athlete and today's coaching output. "
        "Returns JSON with 'active_memories' and 'coaching_output' keys. Call this first."
    )
    _payload: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, payload: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_payload", payload)

    def _run(self, **kwargs: Any) -> str:
        return self._payload


_TAPER_WINDOW_DAYS = 10
_HARD_TSS_THRESHOLD = 80
# C races are only surfaced to the coach when no A/B race falls within this
# many days — otherwise they'd compete with the athlete's actual season
# goals for the coach's attention.
_RACE_PRIORITY_WINDOW_DAYS = 90


def _prioritize_races(races: list[PlannedActivity], from_date: date) -> list[PlannedActivity]:
    """Drop C races when an A/B race falls within the next 3 months.

    A and B races always take priority; a C race is only worth mentioning
    when it's the nearest thing on the calendar.
    """
    has_near_ab_race = any(
        race.race_priority in ("A", "B")
        and 0 <= (date.fromisoformat(race.date) - from_date).days <= _RACE_PRIORITY_WINDOW_DAYS
        for race in races
    )
    if not has_near_ab_race:
        return races
    return [race for race in races if race.race_priority != "C"]


def _build_day_context(
    timeline: list[dict[str, Any]],
    planned_activities: list[PlannedActivity],
    upcoming_races: list[PlannedActivity],
    analysis_date: str,
) -> DayContext:
    """Derive today's situation from data already computed for the crew.

    Buckets are intentionally coarse so the result is stable: the same inputs always
    produce the same context, and small fluctuations do not flip the surfaced memories.
    """
    today = next((d for d in timeline if d.get("date") == analysis_date), None)
    restitution = (today or {}).get("restitution") or {}
    readiness_val = restitution.get("readiness")
    if readiness_val is None:
        readiness = "normal"
    elif readiness_val < 40:
        readiness = "low"
    elif readiness_val > 70:
        readiness = "high"
    else:
        readiness = "normal"

    planned_today = [p for p in planned_activities if p.date == analysis_date]
    if not planned_today:
        demand = "rest"
    else:
        max_tss = max((p.estimated_tss or 0) for p in planned_today)
        labels = {label.lower() for p in planned_today for label in p.labels}
        hard_labels = {"interval", "intervals", "hard", "key", "race"}
        if max_tss >= _HARD_TSS_THRESHOLD or labels & hard_labels:
            demand = "hard"
        else:
            demand = "easy"

    target_day = date.fromisoformat(analysis_date)
    phase = "normal"
    for race in upcoming_races:
        if "race" not in race.labels and "seasongoal" not in race.labels:
            continue
        days_until = (date.fromisoformat(race.date) - target_day).days
        if 0 <= days_until <= _TAPER_WINDOW_DAYS:
            phase = "taper"
            break

    return DayContext(readiness=readiness, demand=demand, phase=phase)


def _format_memories_full(memories: list[Memory]) -> list[dict[str, Any]]:
    """Full active set with ids and importance — for the memory extractor, not the coach."""
    ranked = sorted(memories, key=lambda m: (m.confidence, m.updated_at), reverse=True)
    return [
        {
            "memory_id": m.memory_id,
            "scope": m.scope,
            "category": m.category,
            "content": m.content,
            "confidence": m.confidence,
            "importance": m.importance,
        }
        for m in ranked
    ]


_KNOWN_LLM_PREFIXES = ("anthropic/", "openai/", "azure/", "bedrock/", "vertex_ai/")


def _normalize_llm(model: str) -> str:
    """Add a provider prefix when the model string lacks one.

    CrewAI's router only recognises claude-* models that appear in its
    bundled registry. Newer models (e.g. claude-sonnet-4-6) are absent
    and fall through to the OpenAI provider, causing 404s. An explicit
    prefix bypasses the registry lookup entirely.
    """
    if any(model.startswith(p) for p in _KNOWN_LLM_PREFIXES):
        return model
    if model.startswith("claude-"):
        return f"anthropic/{model}"
    if model.startswith(("gpt-", "o1-", "o3-", "o4-")):
        return f"openai/{model}"
    return model


def _make_agent(agent_def: AgentDoc, tools: list, default_llm: str) -> Agent:
    model = _normalize_llm(agent_def.llm_model or default_llm)
    llm = LLM(model=model, max_tokens=settings.llm_max_tokens)
    return Agent(
        role=agent_def.role,
        goal=agent_def.goal,
        backstory=agent_def.backstory.strip(),
        verbose=True,
        allow_delegation=False,
        llm=llm,
        tools=tools,
        memory=False,
    )


_JSON_OUTPUT_INSTRUCTION = (
    "Output a single valid JSON object matching the schema exactly — no markdown code "
    "fences, no commentary before or after, all strings properly escaped."
)


def _make_task(
    task_def: dict[str, Any],
    agent: Agent,
    context: list[Task] | None = None,
    async_execution: bool = False,
    output_pydantic: type[BaseModel] | None = None,
    callback: Callable[[Any], None] | None = None,
) -> Task:
    expected_output = task_def["expected_output"].strip()
    if output_pydantic is not None:
        expected_output = f"{expected_output}\n\n{_JSON_OUTPUT_INSTRUCTION}"
    return Task(
        description=task_def["description"].strip(),
        expected_output=expected_output,
        agent=agent,
        context=context or [],
        async_execution=async_execution,
        output_pydantic=output_pydantic,
        callback=callback,
    )


def _parse_memory_extraction(raw: str) -> MemoryExtractionOutput | None:
    """Best-effort parse of the memory extractor's raw output.

    Returns None (logged) on any failure — memory extraction is non-essential and must
    never discard the completed daily analysis (issue #54).
    """
    try:
        return MemoryExtractionOutput.model_validate_json(raw)
    except ValidationError:
        start, end = raw.find("{"), raw.rfind("}")
        if 0 <= start < end:
            try:
                return MemoryExtractionOutput.model_validate_json(raw[start : end + 1])
            except ValidationError:
                pass
    logger.warning("memory_extraction_task output not parseable, raw=%r", raw[:200])
    return None


def run_daily_analysis_main(
    input: DailyAnalysisInput,
    on_step: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Build and run the workout/restitution/coaching crew (synchronous — use asyncio.to_thread).

    The workout performance analyst and restitution analyst run in parallel; their
    outputs are both passed as context to the daily coach. Memory extraction is a
    separate, later phase (see `run_memory_extraction`) so it doesn't delay the
    user-visible result.

    `on_step`, if given, is called as `on_step(step_key, status)` — where step_key is
    one of "workout_analysis", "restitution_analysis", "daily_coaching" and status is
    one of "in_progress"/"completed" — as each crew task starts or finishes, so the
    caller can surface granular progress. It's called synchronously from whatever
    thread the crew runs on.
    """
    if settings.anthropic_api_key:
        os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)
    if settings.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)

    from datetime import datetime

    weekday = datetime.fromisoformat(input.date).strftime("%A")
    athlete_name = (
        f"{input.athlete.firstname or ''} {input.athlete.lastname or ''}".strip() or "athlete"
    )

    athlete_settings = _athlete_settings_summary(input.athlete)

    # Build a lookup of athlete assessments per activity_id from the day's daily entry
    from models.daily_entry import ActivityAssessment as _ActivityAssessment

    assessment_by_id: dict[int, _ActivityAssessment] = {}
    for entry in input.daily_entries:
        if entry.date == input.date:
            for a in entry.activity_assessments:
                assessment_by_id[a.activity_id] = a

    def _enrich_workout(w: dict) -> dict:
        aid = w.get("activity_id")
        assessment = assessment_by_id.get(aid) if aid else None
        user_tags = assessment.tags if assessment else []
        session_tags = w.get("session", {}).get("tags", [])
        all_tags = list(dict.fromkeys(session_tags + user_tags))

        enriched = {k: w[k] for k in _WORKOUT_PAYLOAD_KEYS if k in w}
        enriched.update(_compact_workout_details(w))
        if all_tags:
            enriched["tags"] = all_tags
        if assessment and assessment.rpe is not None:
            enriched["athlete_rpe"] = assessment.rpe
        elif w.get("intervals_rpe") is not None:
            enriched["athlete_rpe"] = w["intervals_rpe"]
        if assessment and assessment.notes:
            enriched["athlete_notes"] = assessment.notes
        enriched["intensity_distribution"] = _compute_intensity_distribution(w)
        return enriched

    philosophy = _philosophy_payload(input.philosophy)

    # Deterministic weekly polarization verdict (polarized philosophy only), computed
    # from the 14-day recent analyses; the LLM presents it rather than recomputing it.
    weekly_assessment = None
    if input.philosophy and input.philosophy.name == _POLARIZED_SLUG:
        weekly_assessment = compute_weekly_philosophy_assessment(
            input.recent_workout_analyses, input.date
        )

    # Both the analyst and coach must judge polarization from the weekly verdict only,
    # never today's session in isolation, so the prompt-facing copy omits `today`.
    weekly_assessment_for_prompt = (
        {k: v for k, v in weekly_assessment.items() if k != "today"} if weekly_assessment else None
    )

    athlete_tz = input.athlete.settings.timezone
    week_category_payload = _week_category_payload(input.week_categories, input.date)
    # workout_payload_data is converted as a whole below; plans/restitution payloads are not,
    # so week_category needs its own local-tz conversion before being embedded in those.
    week_category_payload_local = (
        convert_datetimes_in_obj(week_category_payload, athlete_tz)
        if week_category_payload
        else None
    )

    workout_payload_data: dict[str, Any] = {
        "athlete_settings": athlete_settings,
        "workouts": [_enrich_workout(w) for w in input.workout_analyses],
    }
    if philosophy:
        workout_payload_data["training_philosophy"] = philosophy
    if weekly_assessment_for_prompt:
        workout_payload_data["weekly_philosophy_assessment"] = weekly_assessment_for_prompt
    if week_category_payload:
        workout_payload_data["week_category"] = week_category_payload
    workout_payload = json.dumps(
        convert_datetimes_in_obj(workout_payload_data, athlete_tz), default=str
    )

    plans_payload_data: dict[str, Any] = {
        "athlete_settings": athlete_settings,
        "planned_activities": [p.model_dump(mode="json") for p in input.planned_activities],
    }
    if philosophy:
        plans_payload_data["training_philosophy"] = philosophy
    if weekly_assessment_for_prompt:
        plans_payload_data["weekly_philosophy_assessment"] = weekly_assessment_for_prompt
    if week_category_payload_local:
        plans_payload_data["week_category"] = week_category_payload_local
    plans_payload = json.dumps(plans_payload_data, default=str)

    def _race_entry(activity: PlannedActivity) -> dict[str, Any]:
        # days_until is relative to the calendar day being analyzed (input.date),
        # not the date the analysis happens to run on.
        race_date = date.fromisoformat(activity.date)
        calendar_day = date.fromisoformat(input.date)
        days_until = (race_date - calendar_day).days
        return {
            "date": activity.date,
            "name": activity.name,
            "sport": activity.sport,
            "days_until": days_until,
        }

    season_goal = next((a for a in input.upcoming_races if "seasongoal" in a.labels), None)
    prioritized_races = _prioritize_races(input.upcoming_races, date.fromisoformat(input.date))
    races_payload = json.dumps(
        {
            "season_goal": _race_entry(season_goal) if season_goal else None,
            "upcoming_races": [_race_entry(a) for a in prioritized_races if "race" in a.labels],
        },
        default=str,
    )

    restitution_start = (
        date.fromisoformat(input.date) - timedelta(days=_RESTITUTION_WINDOW_DAYS - 1)
    ).isoformat()
    timeline = _build_timeline(
        restitution_start,
        input.date,
        input.daily_entries,
        input.recent_workout_analyses,
    )
    restitution_payload = json.dumps(
        {"timeline": timeline, "week_category": week_category_payload_local}, default=str
    )

    day_context = _build_day_context(
        timeline, input.planned_activities, input.upcoming_races, input.date
    )
    coach_memory_payload = json.dumps(
        {
            "active_memories": select_relevant_memories(
                input.active_memories, day_context, input.date
            )
        },
        default=str,
    )
    extractor_memory_payload = json.dumps(
        {"active_memories": _format_memories_full(input.active_memories)},
        default=str,
    )
    restitution_memory_payload = json.dumps(
        {
            "active_memories": select_recovery_memories(
                input.active_memories, input.date, day_context
            )
        },
        default=str,
    )

    workout_tool = _WorkoutDataTool(payload=workout_payload)
    plans_tool = _PlansDataTool(payload=plans_payload)
    races_tool = _RacesDataTool(payload=races_payload)
    restitution_tool = _RestitutionDataTool(payload=restitution_payload)
    recovery_memory_tool = _RecoveryMemoryTool(payload=restitution_memory_payload)
    memory_context_tool = _MemoryContextTool(payload=coach_memory_payload)
    coach_tools: list[BaseTool] = [plans_tool, races_tool, memory_context_tool]
    if input.training_history is not None:
        coach_tools.append(
            _TrainingHistoryTool(payload=json.dumps(input.training_history, default=str))
        )

    llm = settings.llm_model

    analyst = _make_agent(
        require_definition(input.agents, "workout_performance_analyst", "agent"),
        tools=[workout_tool],
        default_llm=llm,
    )
    restitution_analyst = _make_agent(
        require_definition(input.agents, "restitution_analyst", "agent"),
        tools=[restitution_tool, recovery_memory_tool],
        default_llm=llm,
    )
    coach = _make_agent(
        require_definition(input.agents, "daily_coach", "agent"),
        tools=coach_tools,
        default_llm=llm,
    )

    shared_inputs = {"date": input.date, "weekday": weekday, "athlete_name": athlete_name}
    restitution_inputs = {
        "athlete_name": athlete_name,
        "start_date": restitution_start,
        "end_date": input.date,
        "days": _RESTITUTION_WINDOW_DAYS,
    }

    workout_task_def = require_definition(input.tasks, "workout_analysis_task", "task")
    restitution_task_def = require_definition(input.tasks, "restitution_analysis_task", "task")
    coaching_task_def = require_definition(input.tasks, "daily_coaching_task", "task")

    # Both parallel tasks feed daily_coaching_task; report it "in_progress" only once
    # both have finished, since CrewAI has no "task started" hook to key off directly.
    _parallel_done = {"count": 0}

    def _parallel_task_done(step_key: str) -> Callable[[Any], None]:
        def _cb(_output: Any) -> None:
            if on_step:
                on_step(step_key, "completed")
            _parallel_done["count"] += 1
            if _parallel_done["count"] == 2 and on_step:
                on_step("daily_coaching", "in_progress")

        return _cb

    def _coaching_done(_output: Any) -> None:
        if on_step:
            on_step("daily_coaching", "completed")

    analysis_task = _make_task(
        {
            "description": workout_task_def.description.format(**shared_inputs),
            "expected_output": workout_task_def.expected_output.format(**shared_inputs),
        },
        agent=analyst,
        async_execution=True,
        output_pydantic=WorkoutAnalysisOutput,
        callback=_parallel_task_done("workout_analysis"),
    )
    restitution_task = _make_task(
        {
            "description": restitution_task_def.description.format(**restitution_inputs),
            "expected_output": restitution_task_def.expected_output.format(**restitution_inputs),
        },
        agent=restitution_analyst,
        async_execution=True,
        output_pydantic=RestitutionAnalysisOutput,
        callback=_parallel_task_done("restitution_analysis"),
    )
    coaching_task = _make_task(
        {
            "description": coaching_task_def.description.format(**shared_inputs),
            "expected_output": coaching_task_def.expected_output.format(**shared_inputs),
        },
        agent=coach,
        context=[analysis_task, restitution_task],
        output_pydantic=CoachingOutput,
        callback=_coaching_done,
    )

    crew = Crew(
        agents=[analyst, restitution_analyst, coach],
        tasks=[analysis_task, restitution_task, coaching_task],
        verbose=True,
    )

    logger.info("Starting daily analysis crew for %s on %s", athlete_name, input.date)
    with capture_prompt_log(input.athlete.athlete_id, "daily_analysis", crew) as prompt_log_run_id:
        result = crew.kickoff()
    prompt_log_entries = drain_prompt_log(prompt_log_run_id)
    run_usage = collect_run_usage(
        crew, input.athlete.athlete_id, "daily_analysis", prompt_log_run_id
    )

    workout_output: WorkoutAnalysisOutput | None = None
    restitution_output: RestitutionAnalysisOutput | None = None
    coaching_output: CoachingOutput | None = None

    if result.tasks_output and len(result.tasks_output) >= 3:
        t0, t1, t2 = result.tasks_output[:3]
        workout_output = t0.pydantic if isinstance(t0.pydantic, WorkoutAnalysisOutput) else None
        restitution_output = (
            t1.pydantic if isinstance(t1.pydantic, RestitutionAnalysisOutput) else None
        )
        coaching_output = t2.pydantic if isinstance(t2.pydantic, CoachingOutput) else None
        if workout_output is None:
            logger.warning("workout_analysis_task pydantic output missing, raw=%r", t0.raw[:200])
        if restitution_output is None:
            logger.warning(
                "restitution_analysis_task pydantic output missing, raw=%r", t1.raw[:200]
            )
        if coaching_output is None:
            logger.warning("daily_coaching_task pydantic output missing, raw=%r", t2.raw[:200])
    else:
        logger.warning("Unexpected tasks_output length: %d", len(result.tasks_output or []))

    return {
        "workout_analysis": workout_output,
        "restitution_analysis": restitution_output,
        "coaching_feedback": coaching_output,
        "weekly_philosophy_assessment": weekly_assessment,
        "prompt_log_entries": prompt_log_entries,
        "run_usage": run_usage,
        "coaching_task": coaching_task if coaching_output is not None else None,
        "extractor_memory_payload": extractor_memory_payload,
        "shared_inputs": shared_inputs,
    }


def run_memory_extraction(input: DailyAnalysisInput, main_result: dict[str, Any]) -> dict[str, Any]:
    """Build and run the memory-extraction crew (synchronous — use asyncio.to_thread).

    Runs after `run_daily_analysis_main` as a separate, later phase so it never delays
    the user-visible coaching result. `main_result` is the dict returned by
    `run_daily_analysis_main`; if its coaching task didn't produce usable output, memory
    extraction is skipped (there's nothing reliable to extract from).
    """
    coaching_task: Task | None = main_result.get("coaching_task")
    if coaching_task is None:
        logger.warning("Skipping memory extraction: no coaching_task output from main analysis")
        return {"memory_extraction": None, "prompt_log_entries": [], "run_usage": None}

    if settings.anthropic_api_key:
        os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)
    if settings.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)

    llm = settings.llm_model
    extraction_task_def = require_definition(input.tasks, "memory_extraction_task", "task")
    shared_inputs = main_result["shared_inputs"]

    memory_tool = _MemoryDataTool(payload=main_result["extractor_memory_payload"])
    memory_extractor = _make_agent(
        require_definition(input.agents, "memory_extractor", "agent"),
        tools=[memory_tool],
        default_llm=llm,
    )
    memory_task = _make_task(
        {
            "description": extraction_task_def.description.format(**shared_inputs),
            "expected_output": extraction_task_def.expected_output.format(**shared_inputs),
        },
        agent=memory_extractor,
        context=[coaching_task],
        output_pydantic=None,  # parsed tolerantly post-kickoff so truncation can't abort the crew
    )

    crew = Crew(agents=[memory_extractor], tasks=[memory_task], verbose=True)

    logger.info(
        "Starting memory extraction crew for %s on %s", input.athlete.athlete_id, input.date
    )
    with capture_prompt_log(
        input.athlete.athlete_id, "daily_analysis_memory", crew
    ) as prompt_log_run_id:
        result = crew.kickoff()
    prompt_log_entries = drain_prompt_log(prompt_log_run_id)
    run_usage = collect_run_usage(
        crew, input.athlete.athlete_id, "daily_analysis_memory", prompt_log_run_id
    )

    memory_extraction_output: MemoryExtractionOutput | None = None
    if result.tasks_output:
        memory_extraction_output = _parse_memory_extraction(result.tasks_output[0].raw)
    else:
        logger.warning("Memory extraction crew produced no tasks_output")

    return {
        "memory_extraction": memory_extraction_output,
        "prompt_log_entries": prompt_log_entries,
        "run_usage": run_usage,
    }
