import asyncio
import logging
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any

from crew.daily_analysis import DailyAnalysisInput, run_daily_analysis_main, run_memory_extraction
from database.athlete_repository import AthleteRepository
from database.crew_definition_repository import CrewDefinitionRepository
from database.daily_analysis_repository import DailyAnalysisRepository
from database.daily_entry_repository import DailyEntryRepository
from database.intervals_activity_repository import IntervalsActivityRepository
from database.memory_repository import MemoryRepository
from database.prompt_log_repository import PromptLogRepository
from database.task_repository import TaskRepository
from database.week_category_repository import WeekCategoryRepository
from database.workout_repository import WorkoutRepository
from models.daily_analysis import DailyAnalysisResult
from models.memory import Memory, MemoryScope, clamp_memory_content
from models.task import TaskStep, TaskStepStatus
from services import intervals_calendar, intervals_wellness, training_history
from services.handlers.base import TaskHandler
from services.plan_matching import attach_matches
from utils.datetime_utils import monday_of

logger = logging.getLogger(__name__)

_RESTITUTION_WINDOW_DAYS = 14


def _day_notes_by_date(analyses: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Standalone day notes (e.g. "Sick", "Travel") — stored as synthetic analyses
    with analysis_type "note"; see api/workout_routes.py:create_workout_note."""
    notes: dict[str, list[str]] = {}
    for a in analyses:
        session = a.get("session", {})
        text = session.get("name")
        start_time = session.get("start_time")
        if a.get("analysis_type") != "note" or not text or not start_time:
            continue
        day = start_time.date().isoformat() if hasattr(start_time, "date") else str(start_time)[:10]
        notes.setdefault(day, []).append(text)
    return notes


class DailyAnalysisHandler(TaskHandler):
    """Handler for daily LLM multi-agent analysis tasks."""

    def __init__(
        self,
        task_repo: TaskRepository,
        athlete_repo: AthleteRepository,
        workout_repo: WorkoutRepository,
        daily_analysis_repo: DailyAnalysisRepository,
        daily_entry_repo: DailyEntryRepository,
        memory_repo: MemoryRepository,
        crew_def_repo: CrewDefinitionRepository,
        week_category_repo: WeekCategoryRepository,
        prompt_log_repo: PromptLogRepository | None = None,
        intervals_activity_repo: IntervalsActivityRepository | None = None,
    ):
        self.task_repo = task_repo
        self.athlete_repo = athlete_repo
        self.workout_repo = workout_repo
        self.daily_analysis_repo = daily_analysis_repo
        self.daily_entry_repo = daily_entry_repo
        self.memory_repo = memory_repo
        self.crew_def_repo = crew_def_repo
        self.week_category_repo = week_category_repo
        self.prompt_log_repo = prompt_log_repo
        self.intervals_activity_repo = intervals_activity_repo

    async def execute(
        self,
        task_id: str,
        athlete_id: int,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        date_str = parameters.get("date")
        if not date_str:
            raise ValueError("Parameter 'date' is required (YYYY-MM-DD)")

        logger.info("Starting daily LLM analysis for task %s, athlete %s, date %s", task_id, athlete_id, date_str)

        athlete = await self.athlete_repo.get_athlete(athlete_id)
        if not athlete:
            raise ValueError(f"Athlete {athlete_id} not found")
        await self.task_repo.update_task_progress(task_id, 0.1)

        activity_date = datetime.fromisoformat(date_str)
        restitution_start = (
            date.fromisoformat(date_str) - timedelta(days=_RESTITUTION_WINDOW_DAYS - 1)
        ).isoformat()

        agents = {a.name: a for a in await self.crew_def_repo.get_by_type("agent")}
        tasks = {t.name: t for t in await self.crew_def_repo.get_by_type("task")}
        philosophy = None
        if athlete.settings.training_philosophy:
            philosophy = await self.crew_def_repo.get_philosophy(athlete.settings.training_philosophy)

        history_start = date.fromisoformat(date_str) - timedelta(
            days=training_history.LOOKBACK_DAYS - 1
        )

        this_monday = monday_of(date_str)
        prev_monday = monday_of((date.fromisoformat(this_monday) - timedelta(days=7)).isoformat())

        (
            workout_analyses,
            planned_activities,
            daily_entries,
            recent_workout_analyses,
            active_memories,
            upcoming_races,
            restitution_sync_series,
            week_categories,
            (history_source, history_activities),
            history_plans,
            history_analyses,
        ) = await asyncio.gather(
            self.workout_repo.get_analyses_for_date(athlete_id, activity_date),
            intervals_calendar.get_for_date(athlete_id, athlete.settings, date_str),
            self.daily_entry_repo.get_range(athlete_id, restitution_start, date_str),
            self.workout_repo.get_analyses_for_range(
                athlete_id,
                datetime.fromisoformat(restitution_start),
                activity_date,
            ),
            self.memory_repo.get_active(athlete_id),
            intervals_calendar.get_races_from(athlete_id, athlete.settings, date_str),
            intervals_wellness.get_restitution_sync_series(athlete.settings, restitution_start, date_str),
            self.week_category_repo.get_range(athlete_id, prev_monday, this_monday),
            training_history.fetch_completed_activities(
                athlete_id,
                athlete.settings,
                self.athlete_repo,
                history_start,
                date.fromisoformat(date_str),
            ),
            intervals_calendar.get_for_range(
                athlete_id, athlete.settings, history_start.isoformat(), date_str
            ),
            self.workout_repo.get_analyses_for_range(
                athlete_id, datetime.combine(history_start, datetime.min.time()), activity_date
            ),
        )
        logger.info(
            "Retrieved %d workout analyses, %d plans, %d daily entries, "
            "%d recent analyses, %d memories, %d upcoming races for %s",
            len(workout_analyses),
            len(planned_activities),
            len(daily_entries),
            len(recent_workout_analyses),
            len(active_memories),
            len(upcoming_races),
            date_str,
        )
        await self.task_repo.update_task_progress(task_id, 0.3)

        sync_by_date = {s.date: s for s in restitution_sync_series}
        entries_by_date = {e.date: e for e in daily_entries}
        for d in sorted(set(entries_by_date) | set(sync_by_date)):
            merged = intervals_wellness.merge_restitution(
                entries_by_date.get(d), athlete_id, d, sync_by_date.get(d)
            )
            if merged is not None:
                entries_by_date[d] = merged
        daily_entries = [entries_by_date[d] for d in sorted(entries_by_date)]

        if self.intervals_activity_repo:
            planned_today = [p for p in planned_activities if p.date == date_str]
            await attach_matches(
                athlete_id, planned_today, workout_analyses, self.intervals_activity_repo
            )

        history_summary = training_history.summarize_training_history(
            date_str,
            history_source,
            history_activities,
            history_plans,
            _day_notes_by_date(history_analyses),
        )

        analysis_input = DailyAnalysisInput(
            athlete=athlete,
            workout_analyses=workout_analyses,
            planned_activities=planned_activities,
            date=date_str,
            daily_entries=daily_entries,
            recent_workout_analyses=recent_workout_analyses,
            active_memories=active_memories,
            upcoming_races=upcoming_races,
            week_categories=week_categories,
            agents=agents,
            tasks=tasks,
            philosophy=philosophy,
            training_history=history_summary,
        )

        await self.task_repo.init_task_steps(
            task_id,
            [
                TaskStep(
                    key="workout_analysis",
                    label="Performance analysis",
                    status=TaskStepStatus.IN_PROGRESS,
                ),
                TaskStep(
                    key="restitution_analysis",
                    label="Recovery analysis",
                    status=TaskStepStatus.IN_PROGRESS,
                ),
                TaskStep(key="daily_coaching", label="Coaching", status=TaskStepStatus.PENDING),
            ],
        )

        loop = asyncio.get_running_loop()

        def on_step(step_key: str, status_str: str) -> None:
            # Called synchronously from the crew's worker thread (asyncio.to_thread), so the
            # DB write is scheduled onto the main loop rather than awaited directly here.
            future = asyncio.run_coroutine_threadsafe(
                self.task_repo.update_task_step_status(task_id, step_key, TaskStepStatus(status_str)),
                loop,
            )
            future.add_done_callback(
                lambda f: f.exception()
                and logger.warning(
                    "Failed to update step %s for task %s: %s", step_key, task_id, f.exception()
                )
            )

        try:
            main_result = await asyncio.to_thread(run_daily_analysis_main, analysis_input, on_step)
        except Exception:
            await self._mark_incomplete_steps_failed(task_id)
            raise

        await self.task_repo.update_task_progress(task_id, 0.9)

        if self.prompt_log_repo:
            try:
                await self.prompt_log_repo.insert_many(main_result.get("prompt_log_entries", []))
            except Exception:
                logger.exception("Failed to persist prompt log entries for task %s", task_id)
            run_usage = main_result.get("run_usage")
            if run_usage is None:
                logger.warning("No run_usage in main analysis result for task %s", task_id)
            else:
                try:
                    await self.prompt_log_repo.insert_usage(run_usage)
                    logger.info(
                        "Persisted LLM usage for task %s: %s tokens, est $%s",
                        task_id, run_usage.total_tokens, run_usage.cost_usd,
                    )
                except Exception:
                    logger.exception("Failed to persist LLM usage for task %s", task_id)

        stored = DailyAnalysisResult(
            athlete_id=athlete_id,
            date=date_str,
            workout_analysis=main_result["workout_analysis"],
            restitution_analysis=main_result["restitution_analysis"],
            coaching_feedback=main_result["coaching_feedback"],
            weekly_philosophy_assessment=main_result.get("weekly_philosophy_assessment"),
        )
        await self.daily_analysis_repo.upsert(stored)
        logger.info("Stored daily analysis result for athlete %s on %s", athlete_id, date_str)

        # Memory extraction runs after the user-visible result is ready, so it never delays
        # showing the coaching feedback — it's tracked for graceful shutdown but not awaited here.
        self._start_memory_extraction_background(
            task_id, athlete_id, date_str, analysis_input, main_result, active_memories
        )

        return {
            "analysis_type": "daily_llm_analysis",
            "date": date_str,
            "workout_analysis": stored.workout_analysis.model_dump(mode="json") if stored.workout_analysis else None,
            "restitution_analysis": stored.restitution_analysis.model_dump(mode="json") if stored.restitution_analysis else None,
            "coaching_feedback": stored.coaching_feedback.model_dump(mode="json") if stored.coaching_feedback else None,
            "weekly_philosophy_assessment": stored.weekly_philosophy_assessment,
            "completed_at": stored.analyzed_at.isoformat(),
        }

    async def _mark_incomplete_steps_failed(self, task_id: str) -> None:
        task = await self.task_repo.get_task(task_id)
        if not task or not task.steps:
            return
        for step in task.steps:
            if step.status in (TaskStepStatus.PENDING, TaskStepStatus.IN_PROGRESS):
                await self.task_repo.update_task_step_status(task_id, step.key, TaskStepStatus.FAILED)

    def _start_memory_extraction_background(
        self,
        task_id: str,
        athlete_id: int,
        date_str: str,
        analysis_input: DailyAnalysisInput,
        main_result: dict[str, Any],
        active_memories: list[Memory],
    ) -> None:
        from services.task_processor import TaskProcessor

        bg_task = asyncio.create_task(
            self._run_memory_extraction_background(
                task_id, athlete_id, date_str, analysis_input, main_result, active_memories
            )
        )
        TaskProcessor.track_background_task(f"{task_id}:memory", bg_task)

    async def _run_memory_extraction_background(
        self,
        task_id: str,
        athlete_id: int,
        date_str: str,
        analysis_input: DailyAnalysisInput,
        main_result: dict[str, Any],
        active_memories: list[Memory],
    ) -> None:
        try:
            extraction_result = await asyncio.to_thread(
                run_memory_extraction, analysis_input, main_result
            )

            if self.prompt_log_repo:
                try:
                    await self.prompt_log_repo.insert_many(
                        extraction_result.get("prompt_log_entries", [])
                    )
                except Exception:
                    logger.exception(
                        "Failed to persist memory-extraction prompt log for task %s", task_id
                    )
                run_usage = extraction_result.get("run_usage")
                if run_usage is not None:
                    try:
                        await self.prompt_log_repo.insert_usage(run_usage)
                    except Exception:
                        logger.exception(
                            "Failed to persist memory-extraction LLM usage for task %s", task_id
                        )

            await self._apply_memory_extraction(
                athlete_id, date_str, extraction_result.get("memory_extraction"), active_memories
            )
        except Exception:
            # Memory extraction is non-essential and must never affect the already-completed
            # daily analysis result (issue #54) — log and move on.
            logger.exception("Background memory extraction failed for task %s", task_id)

    async def _apply_memory_extraction(
        self,
        athlete_id: int,
        date_str: str,
        extraction,
        existing_memories: list[Memory],
    ) -> None:
        from models.crew_outputs import MemoryExtractionOutput
        if not isinstance(extraction, MemoryExtractionOutput):
            logger.warning("Memory extraction output missing or invalid for athlete %s on %s", athlete_id, date_str)
            return

        existing_by_id = {m.memory_id: m for m in existing_memories}
        now = datetime.now(timezone.utc)

        for draft in extraction.new_memories:
            memory = Memory(
                memory_id=str(uuid.uuid4()),
                athlete_id=athlete_id,
                scope=MemoryScope(draft.scope),
                category=draft.category,
                content=clamp_memory_content(draft.content),
                confidence=draft.confidence,
                importance=draft.importance,
                evidence_dates=draft.evidence_dates,
                created_at=now,
                updated_at=now,
                expires_at=None,  # computed by model_validator
            )
            await self.memory_repo.upsert(memory)

        for update in extraction.updated_memories:
            existing = existing_by_id.get(update.memory_id)
            if not existing:
                logger.warning("Memory update targets unknown memory_id=%s", update.memory_id)
                continue
            updated = existing.model_copy(update={
                "content": clamp_memory_content(update.content),
                "confidence": update.confidence,
                "importance": update.importance,
                "evidence_dates": update.evidence_dates,
                "updated_at": now,
            }).refresh_expiry()
            await self.memory_repo.upsert(updated)

        for memory_id in extraction.deactivated_memory_ids:
            await self.memory_repo.deactivate(memory_id)

        logger.info(
            "Memory extraction applied for athlete %s: +%d new, %d updated, %d deactivated",
            athlete_id, len(extraction.new_memories), len(extraction.updated_memories), len(extraction.deactivated_memory_ids),
        )
