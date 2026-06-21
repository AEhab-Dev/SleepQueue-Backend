#main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import math
from datetime import datetime, timedelta
import uuid

app = FastAPI(title="SleepQueue API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Input schema ────────────────────────────────────────────────────────────
class SmartWatchInput(BaseModel):
    heart_rate_avg: float
    hrv_ms: float
    spo2_percent: float
    steps_today: int
    active_calories: float
    stress_score: float
    sleep_debt_hours: float
    age: int
    weight_kg: float
    bedtime_hour: float


# ── Output schemas ───────────────────────────────────────────────────────────
class SleepStage(BaseModel):
    stage: str
    duration_minutes: int
    start_minute: int


class CycleServer(BaseModel):
    cycle_number: int
    stages: List[SleepStage]
    total_minutes: int


class AlarmWindow(BaseModel):
    start_time: str
    end_time: str
    cycle_after: int
    stage: str
    quality_score: float


class SleepTask(BaseModel):
    id: str
    name: str
    type: str
    duration_minutes: int
    priority: int
    completed: bool
    cycle: int


class SleepMetrics(BaseModel):
    freshness_score: float
    throughput_percent: float
    tasks_completed: int
    tasks_total: int
    deep_sleep_minutes: int
    rem_sleep_minutes: int
    total_sleep_hours: float
    light_sleep_minutes: int
    sleep_efficiency: float
    cycle_utilization: float


class SimulationResult(BaseModel):
    required_sleep_hours: float
    cycles_needed: int
    bedtime_recommendation: str
    wake_time_recommendation: str
    cycle_servers: List[CycleServer]
    task_queue: List[SleepTask]
    optimal_alarm_windows: List[AlarmWindow]
    metrics: SleepMetrics


# ── Core sleep engine ────────────────────────────────────────────────────────

def compute_sleep_pressure(data: SmartWatchInput) -> float:
    """Borbély Process S — adenosine buildup proxy."""
    activity_load = (data.steps_today / 10000) * 0.3 + (data.active_calories / 500) * 0.2
    stress_load   = (data.stress_score / 100) * 0.25
    debt_load     = min(data.sleep_debt_hours / 4, 1.0) * 0.25
    return min(activity_load + stress_load + debt_load, 1.0)


def compute_circadian_phase(bedtime_hour: float) -> float:
    """Process C — circadian alerting signal (0=worst, 1=best timing)."""
    ideal = 23.0
    diff  = abs(bedtime_hour - ideal)
    if diff > 12:
        diff = 24 - diff
    return max(0.0, 1.0 - diff / 6.0)


def compute_recovery_efficiency(data: SmartWatchInput) -> float:
    """HRV + SpO2 + HR combined recovery score (0–1)."""
    hrv_score  = min(data.hrv_ms / 80.0, 1.0)
    spo2_score = max(0.0, (data.spo2_percent - 90) / 10.0)
    hr_score   = max(0.0, 1.0 - abs(data.heart_rate_avg - 60) / 40.0)
    return (hrv_score * 0.5 + spo2_score * 0.3 + hr_score * 0.2)


def required_cycles(pressure: float, efficiency: float, debt: float) -> int:
    """How many 90-min sleep cycles are needed."""
    base    = 5
    extra   = round(pressure * 1.5 + debt / 1.5)
    penalty = round((1 - efficiency) * 1.5)
    return max(4, min(7, base + extra - penalty))


def build_cycle(cycle_num: int, pressure: float, efficiency: float) -> CycleServer:
    """
    Build one 90-min sleep cycle with realistic stage distribution.
    Early cycles = more N3, later cycles = more REM.
    """
    rem_bias  = cycle_num / 6
    n3_bias   = 1 - rem_bias
    pressure_factor = 0.8 + pressure * 0.4

    n1  = max(5,  int(8  * pressure_factor))
    n2  = max(20, int(35 * pressure_factor))
    n3  = max(0,  int(30 * n3_bias * efficiency * pressure_factor))
    rem = max(5,  int(25 * rem_bias * efficiency))

    # Pad to 90 min
    total = n1 + n2 + n3 + rem
    if total < 90:
        n2 += 90 - total

    stages: List[SleepStage] = []
    cursor = 0

    def add(name, dur):
        nonlocal cursor
        if dur > 0:
            stages.append(SleepStage(stage=name, duration_minutes=dur, start_minute=cursor))
            cursor += dur

    add("N1",  n1)
    add("N2",  n2)
    add("N3",  n3)
    add("REM", rem)

    return CycleServer(cycle_number=cycle_num, stages=stages, total_minutes=cursor)


def build_task_queue(cycles: List[CycleServer]) -> List[SleepTask]:
    tasks = []
    task_templates = {
        "N1":  [("Sleep Onset Transition", 1)],
        "N2":  [("Memory Consolidation", 2), ("Motor Learning", 3)],
        "N3":  [("Physical Repair", 1), ("Immune Boost", 2), ("Hormone Release", 2)],
        "REM": [("Emotional Processing", 1), ("Creative Integration", 2), ("Dream Consolidation", 3)],
    }
    priority_counter = 1
    for cycle in cycles:
        for stage in cycle.stages:
            if stage.stage in task_templates:
                for name, pri in task_templates[stage.stage]:
                    tasks.append(SleepTask(
                        id=str(uuid.uuid4())[:8],
                        name=name,
                        type={"N1": "NREM1", "N2": "NREM2", "N3": "NREM3", "REM": "REM"}[stage.stage],
                        duration_minutes=stage.duration_minutes // len(task_templates[stage.stage]),
                        priority=pri,
                        completed=True,
                        cycle=cycle.cycle_number,
                    ))
                    priority_counter += 1
    return tasks


def build_alarm_windows(bedtime_hour: float, cycles: List[CycleServer]) -> List[AlarmWindow]:
    windows = []
    hour_24 = int(bedtime_hour) % 24
    bed_dt = datetime.now().replace(hour=hour_24, minute=int((bedtime_hour % 1) * 60), second=0, microsecond=0)
    cursor_min = 0

    for cycle in cycles:
        cursor_min += cycle.total_minutes
        wake_dt = bed_dt + timedelta(minutes=cursor_min)

        last_stage = cycle.stages[-1].stage
        quality = 0.9 if last_stage == "REM" else 0.7

        windows.append(AlarmWindow(
            start_time=(wake_dt - timedelta(minutes=10)).strftime("%H:%M"),
            end_time=wake_dt.strftime("%H:%M"),
            cycle_after=cycle.cycle_number,
            stage="N1",
            quality_score=round(quality, 2),
        ))

    return windows


def compute_metrics(cycles: List[CycleServer], tasks: List[SleepTask],
                    pressure: float, efficiency: float, circadian: float) -> SleepMetrics:
    deep_min  = sum(s.duration_minutes for c in cycles for s in c.stages if s.stage == "N3")
    rem_min   = sum(s.duration_minutes for c in cycles for s in c.stages if s.stage == "REM")
    light_min = sum(s.duration_minutes for c in cycles for s in c.stages if s.stage in ("N1", "N2"))
    total_min = sum(c.total_minutes for c in cycles)

    freshness = round(
        (efficiency * 0.35 + circadian * 0.25 + (1 - pressure) * 0.25 + min(deep_min / 90, 1) * 0.15) * 100
    )
    throughput = round(len([t for t in tasks if t.completed]) / max(len(tasks), 1) * 100)

    return SleepMetrics(
        freshness_score=min(freshness, 99),
        throughput_percent=throughput,
        tasks_completed=len([t for t in tasks if t.completed]),
        tasks_total=len(tasks),
        deep_sleep_minutes=deep_min,
        rem_sleep_minutes=rem_min,
        total_sleep_hours=round(total_min / 60, 1),
        light_sleep_minutes=light_min,
        sleep_efficiency=round(efficiency * 100, 1),
        cycle_utilization=round(min(len(cycles) / 6, 1) * 100, 1),
    )


# ── Route ────────────────────────────────────────────────────────────────────
@app.post("/simulate", response_model=SimulationResult)
def simulate(data: SmartWatchInput):
    pressure   = compute_sleep_pressure(data)
    circadian  = compute_circadian_phase(data.bedtime_hour)
    efficiency = compute_recovery_efficiency(data)

    n_cycles = required_cycles(pressure, efficiency, data.sleep_debt_hours)
    cycles   = [build_cycle(i + 1, pressure, efficiency) for i in range(n_cycles)]

    total_hours = sum(c.total_minutes for c in cycles) / 60
    bed_hour    = data.bedtime_hour
    wake_hour   = (bed_hour + total_hours) % 24

    def fmt(h: float) -> str:
        hh = int(h) % 24
        mm = int((h % 1) * 60)
        return f"{hh:02d}:{mm:02d}"

    tasks   = build_task_queue(cycles)
    alarms  = build_alarm_windows(data.bedtime_hour, cycles)
    metrics = compute_metrics(cycles, tasks, pressure, efficiency, circadian)

    return SimulationResult(
        required_sleep_hours=round(total_hours, 1),
        cycles_needed=n_cycles,
        bedtime_recommendation=fmt(bed_hour),
        wake_time_recommendation=fmt(wake_hour),
        cycle_servers=cycles,
        task_queue=tasks,
        optimal_alarm_windows=alarms,
        metrics=metrics,
    )


@app.get("/health")
def health():
    return {"status": "ok"}