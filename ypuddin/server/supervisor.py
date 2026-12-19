"""Job supervisor: queue scheduling, subprocess launch, event-file tailing, control commands."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from ypuddin.config import TrainConfig, write_config
from ypuddin.config.export import EXECUTION_CONFIG_VERSION, project_config_for_execution
from ypuddin.config.io import absolute_paths
from ypuddin.runtime_profiles import current_profile

from .bus import EventBus
from .cpu_threads import training_worker_environment
from .db import Database, new_id, now
from .environment import maintenance_blocked, maintenance_reason
from .gpu_selection import selection_error
from .hardware import gpu_info
from .job_logs import SUPERVISOR_SOURCE, append_failure_record, entry_levels, read_log
from .job_paths import deleting_jobs, event_file, log_file, state_directory
from .memory_fit import (
    capacity_shortfall,
    device_label,
    external_vram_wait,
    fits_now,
    gb,
    host_memory_error,
    idle_training_device,
    physical_total,
    shortfall_reason,
)
from .process_output import ProcessOutput
from .sample_events import sample_event_loss
from .xyz import RESIDENT_IDLE_SECONDS, resident_key, resident_label

log = logging.getLogger(__name__)

ACTIVE = ("queued", "scheduled", "running", "pausing", "cancelling")
TERMINAL = ("completed", "failed", "cancelled", "paused", "interrupted")
RESTART_ERROR = "service restarted while the job was running"
INTERRUPTED_ERROR = "服务或训练进程意外中断。"
EVENT_BATCH_SIZE = 128
EVENT_BATCH_BYTES = 256 * 1024
RELEASE_WAIT_SECONDS = 30
# How long an exited worker's last output may keep arriving, from a descendant
# still holding the pipe, before its exit is reconciled without it.
OUTPUT_DRAIN_SECONDS = 2.0


# Writes start failing well before a volume reports exactly zero free bytes.
LOW_DISK_BYTES = 64 * 2**20
EXIT_LABELS = {"train": "训练", "cache": "缓存", "xyz": "模型测试", "tts_train": "语音训练", "tts_sample": "语音试听"}
TTS_JOBS = frozenset({"tts_train", "tts_sample"})
# torchrun's summary of a failed rank names the rank, not the cause.
_LAUNCHER = re.compile(r"torch[/\\.]distributed[/\\.]elastic")


def _launcher_line(line: dict[str, Any]) -> bool:
    return "ChildFailedError" in line["msg"] or bool(_LAUNCHER.search(line["source"] or ""))


def tts_device_error(inventory: list[dict[str, Any]]) -> str | None:
    if current_profile().endswith("-cpu") or current_profile() == "linux-dtk":
        return "语音任务需要在 NVIDIA CUDA 环境运行，请检查服务运行环境。"
    if not any(str(gpu.get("device", "")).startswith("cuda:") for gpu in inventory):
        return "当前服务没有可分配的 NVIDIA CUDA 显卡。"
    return None


def _exit_error(job: dict[str, Any], code: int | None, *, completed: bool = False) -> str:
    label = EXIT_LABELS.get(job["type"], "任务")
    exit_code = "" if code is None else f"（退出码 {code}）"
    return f"{label}已完成，但进程异常退出{exit_code}" if completed else f"{label}进程异常退出{exit_code}"


def _exit_diagnostics(log_path: Path, start: int = 0) -> list[str]:
    """The last error this launch wrote from offset ``start``, then the space left on the log volume."""
    details = []
    try:
        lines = read_log(log_path, tail=True, limit=1000)["lines"]
    except OSError:
        lines = []
    # The exception line of a traceback logged with a warning (an optional package that is
    # missing, for example) belongs to that warning and does not explain the exit.
    errors = [
        line["msg"]
        for line, entry in zip(lines, entry_levels(lines), strict=True)
        if line["offset"] >= start
        and line["level"] == "error"
        and entry == "error"
        and line["kind"] != "traceback"
        and line["source"] != SUPERVISOR_SOURCE
        and not _launcher_line(line)
        and line["msg"].strip()
    ]
    if errors:
        details.append(errors[-1][:500])
    try:
        if shutil.disk_usage(log_path.parent).free < LOW_DISK_BYTES:
            details.append(f"磁盘空间不足（{log_path.parent}）")
    except OSError:
        pass
    return details


def training_device_error(
    count: int, inventory: list[dict[str, Any]], *, strategy: str = "ddp"
) -> str | None:
    """Validate requested parallelism against the running service, never a CPU fallback."""
    if count <= 1:
        return None
    import torch

    if current_profile().endswith("-cpu") or sys.platform not in {"linux", "win32"}:
        return "多卡训练需要 Linux CUDA/DTK 或 Windows CUDA DDP 环境；当前环境请使用 1 张显卡。"
    if sys.platform == "win32" and strategy != "ddp":
        return (
            "原生 Windows 暂不支持显存分片（FSDP）；可改用 DDP，或在 Linux 环境运行分片训练。"
        )
    devices = [g for g in inventory if str(g.get("device", "")).startswith("cuda:")]
    if len(devices) < count:
        return f"请求使用 {count} 张显卡，当前环境仅有 {len(devices)} 张可用显卡。"
    if sys.platform == "win32":
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return "Windows 多卡 DDP 需要可用的 CUDA PyTorch 环境。"
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            return "当前 PyTorch 未提供 Gloo，无法启动 Windows 多卡 DDP。"
        # CUDA collectives are verified on the selected cards in each worker,
        # before constructing Trainer or loading/writing any training assets.
        return None
    if not torch.distributed.is_available() or not torch.distributed.is_nccl_available():
        return "当前 PyTorch 未提供 GPU 集体通信后端（NCCL 兼容接口），无法启动多卡训练。"
    return None


def worker_device_environment(devices: tuple[str, ...], env: dict[str, str]) -> dict[str, str]:
    """Translate service-local indices through inherited visibility masks.

    HIP visibility is applied after ROCR visibility. Keep the inherited ROCR mask
    intact, then narrow HIP's indices within it; resetting both masks to the
    service's logical indices could select somebody else's physical devices.
    """
    import torch

    indices = [int(device.split(":", 1)[1]) for device in devices]
    hip = bool(getattr(torch.version, "hip", None)) or current_profile() == "linux-dtk"
    key = "HIP_VISIBLE_DEVICES" if hip and "HIP_VISIBLE_DEVICES" in env else "CUDA_VISIBLE_DEVICES"
    inherited = env.get(key)
    visible = [part.strip() for part in inherited.split(",")] if inherited is not None else None
    if visible is not None and any(index >= len(visible) or not visible[index] for index in indices):
        raise ValueError(
            "GPU visibility changed since device discovery; refresh the environment before retrying"
        )
    selected = ",".join(visible[index] if visible is not None else str(index) for index in indices)
    result = dict(env, CUDA_VISIBLE_DEVICES=selected)
    if hip:
        result["HIP_VISIBLE_DEVICES"] = selected
    return result


@dataclass
class _Resident:
    """A model-test worker that keeps its base model for the next comparison on the same device."""

    proc: subprocess.Popen
    devices: tuple[str, ...]
    key: str
    control: Path
    label: str
    job_id: str | None
    idle_since: float = 0.0


class JobSupervisor:
    """One scheduler loop; jobs run as ``ypuddin train`` subprocesses writing ``events.jsonl``.

    Console output is collected into the job log. Structured events drive progress and terminal
    status; the process exit code supplies the outcome if no terminal ``run.*`` event arrived.
    """

    def __init__(
        self,
        db: Database,
        bus: EventBus,
        data_root: Path,
        *,
        poll_interval: float = 0.5,
        max_concurrent: int | None = None,
        python: str | None = None,
    ):
        self.db = db
        self.bus = bus
        self.data_root = data_root
        self.poll = poll_interval
        self.max_concurrent = max_concurrent
        self.python = python or sys.executable
        self._procs: dict[str, subprocess.Popen] = {}
        self._orphaned: dict[str, dict[str, Any]] = {}
        self._output_captures: dict[int, ProcessOutput] = {}
        # When each exited job was first seen with its output still arriving.
        self._draining_since: dict[str, float] = {}
        self._devices: dict[str, str | tuple[str, ...]] = {}
        self._offsets: dict[str, int] = {}
        # Where each running job's log stood when its current process started.
        self._log_starts: dict[str, int] = {}
        # jobs whose current process already reported its outcome through the event stream; the
        # later process-exit notification must not touch their status (the user may have resumed)
        self._outcome_seen: set[str] = set()
        # The reason last written on waiting jobs while maintenance blocked the queue.
        self._blocked_reason: str | None = None
        # Model-test workers keeping a base model, by device; a busy one is also in _procs.
        self._residents: dict[tuple[str, ...], _Resident] = {}
        # Jobs whose worker reported that it stays for the next comparison.
        self._staying: set[str] = set()
        # Released workers still exiting, and when they were released; queued work waits for their memory.
        self._releasing: list[tuple[subprocess.Popen, float]] = []
        self._task: asyncio.Task | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._stopping = False
        self._pending_events: ContextVar[list[tuple[str, dict[str, Any]]] | None] = ContextVar(
            "supervisor_pending_events", default=None
        )

    # ----------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        self._event_loop = asyncio.get_running_loop()
        from .job_processes import remaining_workers

        for job in self.db.fetchall(
            "SELECT * FROM jobs WHERE archived_at IS NULL AND ("
            "status IN ('running','pausing','cancelling','interrupted','paused') OR "
            "(status='failed' AND (error=? OR (type IN ('train','cache') AND pid IS NOT NULL AND exit_code IS NULL))))",
            (RESTART_ERROR,),
        ):
            alive = remaining_workers(job)
            if alive:
                self._orphaned[job["id"]] = job
            if job["status"] == "paused" or (job["status"] == "failed" and job["error"] != RESTART_ERROR):
                continue
            cancelling = job["status"] == "cancelling" or (
                job["error"] == RESTART_ERROR and (Path(job["run_dir"]) / "control" / "stop").is_file()
            )
            if not alive and (outcome := self._restart_outcome(job)):
                event_type = "run.stopped" if cancelling and outcome["type"] == "run.paused" else outcome["type"]
                self._set_terminal(job["id"], event_type, outcome)
                continue
            self._set_status(
                job["id"], "cancelling" if cancelling and alive else "cancelled" if cancelling else "interrupted",
                error=None if cancelling else INTERRUPTED_ERROR,
                finished_at=None if alive else job.get("finished_at") or now(),
                forced_at=None,
            )
        self._task = asyncio.create_task(self._loop())

    def _restart_outcome(self, job: dict[str, Any]) -> dict[str, Any] | None:
        """Restore preparation and the terminal outcome from this launch's durable events."""
        offset = job.get("launch_event_offset")
        started = job.get("started_at")
        if offset is None and not isinstance(started, (int, float)):
            return None
        outcome = None
        prepared = None
        try:
            with event_file(job).open("rb") as stream:
                if offset is not None:
                    stream.seek(offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        continue
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if not isinstance(event, dict):
                        continue
                    if offset is None and (not isinstance(event.get("ts"), (int, float)) or event["ts"] < started):
                        continue
                    if event.get("type") == "run.prepared":
                        prepared = event
                    if event.get("type") in {"run.finished", "run.failed", "run.paused", "run.stopped"}:
                        outcome = event
        except OSError:
            pass
        if prepared is not None:
            # This launch consumed its explicit starting point; subsequent recovery
            # uses the latest published state, just as when the event was read live.
            self._handle_event(job["id"], prepared)
        return outcome

    def _reap_orphans(self) -> bool:
        from .job_processes import remaining_workers

        with self.db.lock:
            for jid, original in list(self._orphaned.items()):
                if remaining_workers(original):
                    continue
                del self._orphaned[jid]
                job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (jid,))
                if job and job["status"] == "failed":
                    # The failure remains, but resume/retry may now be available to subscribers.
                    self._set_status(jid, "failed")
                    continue
                if not job or job["status"] not in {"interrupted", "cancelling"}:
                    continue
                if outcome := self._restart_outcome(job):
                    event_type = ("run.stopped" if job["status"] == "cancelling" and outcome["type"] == "run.paused"
                                  else outcome["type"])
                    self._set_terminal(jid, event_type, outcome)
                else:
                    self._set_status(jid, "cancelled" if job["status"] == "cancelling" else "interrupted",
                                     finished_at=now(), error=None if job["status"] == "cancelling" else INTERRUPTED_ERROR)
            return bool(self._orphaned)

    async def stop(self) -> None:
        self._stopping = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        with self.db.lock:
            for resident in list(self._residents.values()):
                if resident.job_id is None:
                    self._release(resident)
                else:
                    (resident.control / "exit").touch()
        # Request a recoverable pause before closing SQLite. Preparation/cache pauses
        # retain their cache and can restart without a training checkpoint.
        for job_id, proc in list(self._procs.items()):
            if proc.poll() is None:
                self._pump_events(job_id)
                job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
                if job and job["status"] in ("running", "pausing") and job_id not in self._outcome_seen:
                    cancellable = job["type"] in TTS_JOBS
                    self._control_file(job, "stop" if cancellable else "pause")
                    self._set_status(job_id, "cancelling" if cancellable else "pausing")
        deadline = asyncio.get_running_loop().time() + 20
        while self._procs and asyncio.get_running_loop().time() < deadline:
            for job_id, proc in list(self._procs.items()):
                drained = self._pump_events(job_id)
                if proc.poll() is not None and drained and self._pump_events(job_id):
                    await self._drain_output(proc)
                    self._on_exit(job_id, proc.returncode)
                    del self._procs[job_id]
                    self._devices.pop(job_id, None)
            if self._procs:
                await asyncio.sleep(0.1)
        for job_id, proc in list(self._procs.items()):
            self._kill_process_tree(proc)
            await asyncio.to_thread(proc.wait, 5)
            while not self._pump_events(job_id):
                await asyncio.sleep(0)
            await self._drain_output(proc)
            self._on_exit(job_id, proc.returncode)
        self._procs.clear()
        self._devices.clear()

    async def _loop(self) -> None:
        while not self._stopping:
            backlog = False
            try:
                backlog = self._tick()
            except Exception:  # noqa: BLE001
                log.exception("supervisor tick failed")
            # Drain bursts promptly without starving HTTP or limiting ingestion
            # to one small batch per polling interval.
            await asyncio.sleep(0 if backlog else self.poll)

    # ----------------------------------------------------------------- scheduling
    def _tick(self) -> bool:
        backlog = False
        for job_id in list(self._procs):
            drained = self._pump_events(job_id)
            backlog |= not drained
            proc = self._procs[job_id]
            if proc.poll() is not None:
                # An exited worker may leave several batches behind. Its terminal
                # event and artifacts must arrive before exit-code reconciliation.
                if not drained:
                    continue
                if not self._pump_events(job_id):
                    backlog = True
                    continue
                # Exit diagnostics read the log: wait, without blocking the loop, for its last lines.
                if not self._output_drained(job_id, proc):
                    continue
                self._on_exit(job_id, proc.returncode)
                del self._procs[job_id]
                self._devices.pop(job_id, None)
                self._staying.discard(job_id)
                self._forget_resident(proc)
            elif job_id in self._staying and drained:
                self._detach(job_id)
        self._reap_residents()
        if self._reap_orphans():
            self._mark_blocked("等待原任务进程退出。")
            return backlog
        settings = self.db.get_kv("queue.settings", {"held": False, "max_concurrent": self.max_concurrent})
        blocked = maintenance_reason(self.db)
        if blocked or self._blocked_reason:
            self._mark_blocked(blocked)
        if blocked:
            # Environment work and AI regularization need the memory a kept model holds.
            self.release_models()
            return backlog
        if self._releasing:
            return backlog  # memory readings would still count the released workers
        # Holding the queue stops ordinary starts; a job the user forced to start still starts.
        held = bool(settings.get("held"))
        if not held:
            self.db.execute(
                "UPDATE jobs SET status='queued' WHERE status='scheduled' AND scheduled_at IS NOT NULL AND scheduled_at <= ?",
                (now(),),
            )
        limit = settings.get("max_concurrent", self.max_concurrent)
        slots = max(1, min(64, int(limit))) if limit is not None else max(1, len(gpu_info()))
        for nxt in self.db.fetchall(
            "SELECT * FROM jobs WHERE status='queued'"
            + (" AND forced_at IS NOT NULL" if held else "")
            + " ORDER BY forced_at IS NULL, forced_at ASC, priority DESC, created_at ASC"
        ):
            if nxt["id"] in self._procs:
                continue
            resident = self._reusable(nxt)
            if resident is None and any(item.job_id is None for item in list(self._residents.values())):
                # Other work gets the memory a kept model holds; it starts once the worker has exited.
                self.release_models()
                break
            if nxt.get("forced_at") is not None:
                device = self._force_device(nxt, slots)
            elif len(self._procs) >= slots:
                break
            elif resident is not None:
                device = resident.devices[0]
            else:
                device = self._choose_device(nxt, check_memory=settings.get("memory_admission", True))
            if device is None:
                continue
            try:
                # Environment Apply takes this same lock before checking running jobs and
                # setting maintenance. A queued worker cannot slip through that boundary.
                with self.db.lock:
                    if maintenance_blocked(self.db):
                        break
                    current = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (nxt["id"],))
                    if not current or current["status"] != "queued":
                        continue  # It may have been paused/deleted while hardware was inspected.
                    if (current.get("gpu_devices_json") or "[]") != (nxt.get("gpu_devices_json") or "[]"):
                        continue  # A changed request must be allocated from a fresh snapshot.
                    if current.get("version_id"):
                        version = self.db.fetchone(
                            "SELECT * FROM project_versions WHERE id=?", (current["version_id"],)
                        )
                        if version and version["busy"]:
                            continue
                        self._check_job_version(current)
                    self._launch(current, device=device)
            except Exception as exc:
                log.exception("could not launch job %s", nxt["id"])
                self._set_status(nxt["id"], "failed", error=str(exc), finished_at=now())
        return backlog

    @staticmethod
    def _by_free_memory(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(devices, key=lambda gpu: gpu.get("mem_free_mb") or 0, reverse=True)

    def _device_owners(self) -> dict[str, str]:
        return {
            device: job_id
            for job_id, allocation in self._devices.copy().items()
            for device in self._allocation(allocation)
        }

    def planned_training_devices(
        self, inventory: list[dict[str, Any]], count: int, requested: list[str],
    ) -> list[dict[str, Any]]:
        owners = self._device_owners()
        if requested:
            devices = [
                idle_training_device(gpu) if gpu["device"] in owners else gpu
                for gpu in inventory if gpu["device"] in requested
            ]
        else:
            idle = [
                gpu for gpu in inventory
                if gpu["device"] not in owners and (count == 1 or gpu["device"].startswith("cuda:"))
            ]
            devices = self._by_free_memory(idle)[:count]
        return devices if len(devices) == count else []

    def _choose_device(
        self, job: dict[str, Any], *, check_memory: bool = True
    ) -> str | tuple[str, ...] | None:
        count = self._gpu_count(job)
        requested = json.loads(job.get("gpu_devices_json") or "[]")
        inventory = [] if current_profile().endswith("-cpu") else gpu_info()
        if job["type"] in TTS_JOBS and (error := tts_device_error(inventory)):
            self._publish_admission(job, error=error)
            return None
        if job["type"] in TTS_JOBS:
            inventory = [gpu for gpu in inventory if str(gpu.get("device", "")).startswith("cuda:")]
            from .tts_gpu import eligible_inventory

            try:
                inventory = eligible_inventory(job, inventory)
            except (OSError, ValueError, KeyError) as exc:
                self._publish_admission(job, error=str(exc))
                return None
        if error := selection_error(requested, count, inventory):
            self._publish_admission(job, error=error)
            return None
        estimates = json.loads(job.get("progress_json") or "{}")
        if check_memory and (
            issue := host_memory_error(estimates.get("estimated_host_mb"), psutil.virtual_memory().available / 2**20)
        ):
            self._publish_admission(job, progress={"phase": "waiting_for_memory", "wait_reason": issue["msg"]})
            return None
        if current_profile().endswith("-cpu"):
            if count > 1:
                self._publish_admission(job, error="CPU 环境不能启动多卡训练")
                return None
            return "cpu"
        strategy = (
            json.loads(job.get("config_json") or "{}").get("loop", {}).get("distributed_strategy", "ddp")
        )
        if count > 1 and (error := training_device_error(count, inventory, strategy=strategy)):
            self._publish_admission(job, error=error)
            return None
        if not inventory:
            return "cpu"
        owners = self._device_owners()
        estimate = estimates.get("estimated_peak_mb") or 0
        candidates = [
            gpu
            for gpu in inventory
            if (not requested or gpu["device"] in requested)
            and (count == 1 or gpu["device"].startswith("cuda:"))
        ]
        check_vram = check_memory and job["type"] != "train"
        if check_vram and (shortfall := capacity_shortfall(estimate, candidates, count)):
            # Waiting cannot help: even an idle device is too small for this run.
            self._publish_admission(job, error=shortfall_reason(shortfall))
            return None
        external = {}
        if check_memory and job["type"] == "train":
            external = {
                gpu["device"]: reason for gpu in candidates
                if gpu["device"] not in owners and (reason := external_vram_wait(estimate, gpu))
            }
            if external and not requested:
                # Don't divert a run to an undersized card when releasing VRAM would allow a full set.
                adequate = [gpu for gpu in candidates if gpu["device"] not in owners and physical_total(gpu) >= estimate]
                if len(adequate) >= count and any(gpu["device"] in external for gpu in adequate):
                    candidates = adequate
        selected, busy, short = [], [], []
        external_wait = None
        for gpu in self._by_free_memory(candidates):
            device = gpu["device"]
            if device in owners:
                busy.append(device)
                continue  # exclusive accelerator ownership; max_concurrent is an upper bound
            if device in external:
                external_wait = external_wait or external[device]
                continue
            if check_vram and not fits_now(estimate, gpu):
                short.append(device)
                continue
            selected.append(device)
            if len(selected) == count:
                allocation = requested or selected
                return allocation[0] if count == 1 else tuple(allocation)
        self._publish_admission(
            job,
            progress={
                "phase": "waiting_for_external_vram" if external_wait else "waiting_for_device",
                "wait_reason": external_wait or self._wait_reason(requested, count, busy, short, owners, estimate),
            },
        )
        return None

    def _wait_reason(
        self,
        requested: list[str],
        count: int,
        busy: list[str],
        short: list[str],
        owners: dict[str, str],
        estimate: float,
    ) -> str:
        """Name what the run is waiting for: a device held by another job, or memory used elsewhere."""
        if short and not busy:
            devices = "、".join(device_label(device) for device in short)
            return f"等待显存：预计峰值 {gb(estimate)}，{devices} 当前可用显存不足"
        if busy:
            row = self.db.fetchone("SELECT name FROM jobs WHERE id=?", (owners[busy[0]],))
            holder = f"「{row['name']}」" if row else "其他任务"
            devices = device_label(busy[0]) + (f" 等 {len(busy)} 张显卡" if len(busy) > 1 else "")
            return f"等待显卡：{devices} 正在运行{holder}"
        return (
            f"等待所选显卡 {', '.join(requested)} 空闲且显存充足"
            if requested
            else f"等待 {count} 张空闲且显存充足的显卡"
        )

    def _mark_blocked(self, reason: str | None) -> None:
        """Name the maintenance that keeps waiting jobs from starting; clear it once it ends."""
        previous, self._blocked_reason = self._blocked_reason, reason
        with self.db.lock:
            for job in self.db.fetchall("SELECT id, progress_json FROM jobs WHERE status='queued'"):
                current = json.loads(job["progress_json"] or "{}").get("wait_reason")
                if current == reason or reason is None and current != previous:
                    continue  # already named, or the scheduler has named another reason since
                self._merge_progress(job["id"], {"wait_reason": reason or ""})
                self._publish("job.phase", {"job_id": job["id"], "wait_reason": reason or ""})

    def _force_device(self, job: dict[str, Any], slots: int) -> str | tuple[str, ...] | None:
        """Place a run the user forced to start: the memory estimate is skipped, and when no device
        or slot is free the running jobs that started earliest pause, saving their full state."""
        count = self._gpu_count(job)
        requested = json.loads(job.get("gpu_devices_json") or "[]")
        cpu = current_profile().endswith("-cpu")
        inventory = [] if cpu else gpu_info()
        if job["type"] in TTS_JOBS and (error := tts_device_error(inventory)):
            self._publish_admission(job, error=error)
            return None
        if job["type"] in TTS_JOBS:
            inventory = [gpu for gpu in inventory if str(gpu.get("device", "")).startswith("cuda:")]
            from .tts_gpu import eligible_inventory

            try:
                inventory = eligible_inventory(job, inventory)
            except (OSError, ValueError, KeyError) as exc:
                self._publish_admission(job, error=str(exc))
                return None
        if error := selection_error(requested, count, inventory):
            self._publish_admission(job, error=error)
            return None
        if cpu and count > 1:
            self._publish_admission(job, error="CPU 环境不能启动多卡训练")
            return None
        strategy = (
            json.loads(job.get("config_json") or "{}").get("loop", {}).get("distributed_strategy", "ddp")
        )
        if count > 1 and (error := training_device_error(count, inventory, strategy=strategy)):
            self._publish_admission(job, error=error)
            return None
        slot_free = len(self._procs) < slots
        if cpu or not inventory:
            if slot_free:
                return "cpu"
            self._make_room(job, set(), 0, True)  # CPU runs share the processor; only the slot limit binds
            return None
        owners = {
            device: owner
            for owner, allocation in self._devices.items()
            for device in self._allocation(allocation)
        }
        candidates = [
            gpu["device"]
            for gpu in sorted(inventory, key=lambda g: g.get("mem_free_mb") or 0, reverse=True)
            if (not requested or gpu["device"] in requested)
            and (count == 1 or gpu["device"].startswith("cuda:"))
        ]
        free = [device for device in candidates if device not in owners]
        if slot_free and (all(d not in owners for d in requested) if requested else len(free) >= count):
            allocation = requested or free[:count]
            return allocation[0] if count == 1 else tuple(allocation)
        # Explicit cards must all be released; otherwise enough candidate cards for the run.
        if job["type"] in TTS_JOBS:
            from .errors import ApiError
            from .tts_job_actions import dependency_issue, owner_issue

            with self.db.lock:
                current = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job["id"],))
                if (not current or current["status"] != "queued" or job["id"] in self._procs
                        or job["id"] in deleting_jobs or current.get("archived_at") is not None
                        or any(current.get(key) != job.get(key) for key in ("gpu_devices_json", "config_json", "forced_at", "archived_at"))):
                    return None
                try:
                    self._check_job_version(current)
                    if context := getattr(self, "context", None):
                        problem = owner_issue(context, current) or dependency_issue(context, current)
                        if problem:
                            raise ValueError(problem.message)
                except (ApiError, ValueError) as exc:
                    self._publish_admission(current, error=str(exc))
                    return None
                self._make_room(current, set(requested or candidates), len(requested) or count - len(free), not slot_free)
            return None
        self._make_room(job, set(requested or candidates), len(requested) or count - len(free), not slot_free)
        return None

    def _make_room(self, job: dict[str, Any], devices: set[str], missing: int, need_slot: bool) -> None:
        """Pause the earliest-started holders of ``devices`` until ``missing`` more are free, or every
        holder of the run's explicit cards; with no device to free, one job gives up its slot."""
        holders: dict[str, dict[str, Any]] = {}
        if self._devices:
            marks = ",".join("?" * len(self._devices))
            holders = {
                row["id"]: row
                for row in self.db.fetchall(
                    f"SELECT id, name, type, status, started_at FROM jobs WHERE id IN ({marks})",
                    tuple(self._devices),
                )
            }
        order = sorted(self._devices, key=lambda jid: holders.get(jid, {}).get("started_at") or 0)
        # A job already pausing, cancelling or past its outcome frees its devices without another
        # request. Model tests cannot pause; they keep their device until they finish.
        stopping = {
            jid
            for jid in order
            if jid in self._outcome_seen or holders.get(jid, {}).get("status") != "running"
        }
        pausable = {jid for jid in order if holders.get(jid, {}).get("type") in ("train", "cache")}
        explicit = bool(json.loads(job.get("gpu_devices_json") or "[]"))
        chosen: list[str] = []
        for jid in order:
            held = [device for device in self._allocation(self._devices[jid]) if device in devices]
            if not held or not explicit and (missing <= 0 or jid not in stopping | pausable):
                continue
            chosen.append(jid)
            missing -= len(held)
        if not explicit and missing > 0:
            chosen = []  # pausing now would not free enough cards; wait for the rest instead
        if not chosen and need_slot:
            chosen = [jid for jid in order if jid in stopping | pausable][:1]
        for jid in chosen:
            if jid in pausable - stopping:
                self._preempt(jid, job["name"])
        names = "、".join(f"「{holders[jid]['name']}」" for jid in chosen if jid in holders)
        waiting_tts = any(row.get("type") in TTS_JOBS for row in holders.values())
        if any(jid not in stopping | pausable for jid in chosen):
            label = "任务" if waiting_tts else "模型测试"
            reason = f"强制开始：等待{label}{names}结束"
        elif names:
            reason = f"强制开始：等待{names}{'让出显卡' if devices else '暂停'}"
        else:
            reason = "强制开始：等待正在运行的语音任务结束" if waiting_tts else "强制开始：等待正在运行的模型测试结束"
        self._publish_admission(job, progress={"phase": "waiting_for_device", "wait_reason": reason})

    def _preempt(self, job_id: str, forced_by: str) -> None:
        with self.db.lock:
            current = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
            if not current or current["status"] != "running" or job_id in self._outcome_seen:
                return
            self._control_file(current, "pause")
            self._merge_progress(job_id, {"preempted_by": forced_by})
            self._set_status(job_id, "pausing")

    def _publish_admission(
        self, job: dict[str, Any], *, error: str | None = None, progress: dict[str, Any] | None = None
    ) -> None:
        # Hardware inspection is outside this lock. Its result may only update
        # the same pending request, never a changed selection or a paused task.
        with self.db.lock:
            current = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job["id"],))
            if (
                not current
                or current["status"] != "queued"
                or job["id"] in self._procs
                or (current.get("gpu_devices_json") or "[]") != (job.get("gpu_devices_json") or "[]")
            ):
                return
            if error:
                self._set_status(job["id"], "failed", error=error, finished_at=now())
            elif progress:
                latest = json.loads(current.get("progress_json") or "{}")
                if any(latest.get(key) != value for key, value in progress.items()):
                    self._merge_progress(job["id"], progress)
                    self._publish("job.phase", {"job_id": job["id"], **progress})

    @staticmethod
    def _gpu_count(job: dict[str, Any]) -> int:
        if job.get("type") != "train":
            return 1
        return int(json.loads(job.get("config_json") or "{}").get("loop", {}).get("gpu_count", 1))

    @staticmethod
    def _allocation(device: str | tuple[str, ...]) -> tuple[str, ...]:
        return (device,) if isinstance(device, str) else device

    @staticmethod
    def _image_config(job: dict[str, Any], preview_state: dict[str, Any]) -> dict[str, Any]:
        from ypuddin.training_seeds import PREVIEW_SEED_VERSION

        payload = json.loads(job["config_json"])
        legacy_config = not json.loads(job.get("progress_json") or "{}").get("execution_config_version")
        if preview_state["preview_seed_version"] < PREVIEW_SEED_VERSION:
            if legacy_config:
                payload.setdefault("loop", {}).setdefault("seed", 42)
                payload.setdefault("validation", {}).setdefault("seed", 1234)
            sampling = payload.setdefault("sampling", {})
            sampling.setdefault("seed", 0 if preview_state["preview_seed_version"] == 1 else -1)
            for prompt in sampling.get("prompts", []):
                prompt.setdefault("seed", None)
        if legacy_config:
            # Historical omissions used the old defaults. New compact snapshots
            # omit current defaults and must not receive these legacy overrides.
            payload.setdefault("loop", {}).setdefault("deterministic", False)
            payload.setdefault("adapter", {}).setdefault("dora_axis", "output")
            payload.setdefault("dataset", {}).setdefault("native_batching_version", 1)
            if payload["dataset"].get("resolution_mode") == "native":
                payload["dataset"].setdefault(
                    "native_batch_mode", "area" if payload["dataset"]["native_batching_version"] in {1, 3} else "physical",
                )
        return payload

    def _launch(self, job: dict[str, Any], *, device: str | tuple[str, ...] | None = None) -> None:
        from .job_processes import capture_created

        job_id = job["id"]
        devices = self._allocation(device or "cpu")
        count = self._gpu_count(job)
        requested = json.loads(job.get("gpu_devices_json") or "[]")
        if requested and tuple(requested) != devices:
            raise ValueError("所选显卡已改变，请重新调度此任务。")
        if len(devices) != count or (count > 1 and any(not d.startswith("cuda:") for d in devices)):
            raise ValueError("所需显卡尚未全部分配，训练未启动。")
        # Every CUDA/HIP worker sees only its assigned cards. Single-card jobs
        # address their own card as cuda:0 even when the service assigned cuda:1.
        # This also isolates libraries that allocate on the default device.
        masked = all(d.startswith("cuda:") for d in devices)
        worker_device = "cuda:0" if masked else devices[0]
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env.pop("YPUDDIN_JOB_PREVIEW_SEEDS", None)
        env.pop("YPUDDIN_LEGACY_CUDA_RNG_INDEX", None)
        if masked:
            env = worker_device_environment(devices, env)
        run_dir = Path(job["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        for command in ("pause", "stop", "save"):
            (run_dir / "control" / command).unlink(missing_ok=True)
        # Control requests live with the job's records, apart from the products the trainer writes.
        env["YPUDDIN_CONTROL_DIR"] = str(run_dir / "control")
        resume_from = None
        reuse: _Resident | None = None
        resident_control: Path | None = None
        if job["type"] == "xyz":
            import psutil

            payload = json.loads(job["config_json"])
            source = self.db.fetchone(
                "SELECT config_json FROM jobs WHERE id=?", (payload["xyz"]["source_job_id"],)
            )
            if (
                source
                and json.loads(source["config_json"]).get("training", {}).get("mode") == "full"
                and payload.get("training", {}).get("mode") != "full"
            ):
                raise ValueError("这个旧的模型测试未固定完整模型权重，请选择已导出的检查点重新创建测试。")
            payload.update(
                device=worker_device,
                fingerprint_cache=str(self.data_root / "cache" / "xyz-fingerprints"),
                parent_pid=os.getpid(),
                parent_created=psutil.Process().create_time(),
            )
            cfg_path = run_dir / "xyz-request.json"
            cfg_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            cmd = [self.python, "-m", "ypuddin.server.xyz_worker", str(cfg_path)]
            key = resident_key(job)
            held = self._residents.get(devices)
            if held is not None and held.job_id is None and held.key == key and held.proc.poll() is None:
                reuse = held
            else:
                if held is not None and held.job_id is None:
                    self._release(held)  # another base model: that worker ends first
                if key is not None:
                    resident_control = self.data_root / "runtime" / f"model-test-{job_id}"
                    shutil.rmtree(resident_control, ignore_errors=True)
                    resident_control.mkdir(parents=True)
                    cmd += ["--resident", str(resident_control)]
        elif job["type"] in TTS_JOBS:
            from .routes_tts import launch_payload

            env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            payload = launch_payload(job, worker_device)
            cfg_path = run_dir / "tts-request.json"
            cfg_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            mode = "train" if job["type"] == "tts_train" else "sample"
            cmd = [self.python, "-m", "ypuddin.tts.worker", "--config", str(cfg_path), "--mode", mode]
            # The service may be running from an isolated worktree while its interpreter is shared.
            source = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
        else:
            preview_state = self._job_preview_seeds(job)
            payload = self._image_config(job, preview_state)
            env["YPUDDIN_JOB_PREVIEW_SEEDS"] = json.dumps(preview_state)
            if job["type"] == "cache":
                payload.setdefault("loop", {}).update(gpu_count=1, distributed_strategy="ddp")
            cfg = absolute_paths(TrainConfig.model_validate(payload))
            if job.get("resume_from"):
                cfg = cfg.model_copy(
                    update={"checkpoint": cfg.checkpoint.model_copy(update={"resume": job["resume_from"]})}
                )
            cfg.logging.events_path = str(event_file(job))
            cfg_path = run_dir / "job-config.toml"
            write_config(cfg, cfg_path, for_execution=True)
            sub = {"train": "train", "cache": "cache"}[job["type"]]
            cmd = [self.python, "-m", "ypuddin.cli", sub, str(cfg_path)]
            if count > 1:
                env = training_worker_environment(env, count)
                if sys.platform == "win32":
                    env.setdefault("YPUDDIN_DISTRIBUTED_BACKEND", "gloo")
                    env.setdefault("USE_LIBUV", "0")
                cmd = [
                    self.python,
                    "-m",
                    "ypuddin.distributed_run",
                    "--standalone",
                    f"--nproc_per_node={count}",
                    "-m",
                    "ypuddin.cli",
                    sub,
                    str(cfg_path),
                    "--device",
                    "cuda",
                ]
            elif device:
                cmd += ["--device", worker_device]
            resume_from = cfg.checkpoint.resume
        legacy_binding = None
        if masked and count == 1 and resume_from:
            progress = json.loads(job.get("progress_json") or "{}")
            checkpoint = str(Path(resume_from).expanduser().resolve())
            saved = progress.get("legacy_cuda_rng_source") or {}
            if saved.get("checkpoint") == checkpoint:
                legacy_binding = saved
            else:
                previous = progress.get("devices") or [progress.get("device", "")]
                if len(previous) == 1 and str(previous[0]).startswith("cuda:"):
                    index = previous[0].split(":", 1)[1]
                    if index.isdecimal():
                        legacy_binding = {"checkpoint": checkpoint, "device_index": int(index)}
            if legacy_binding is not None:
                env["YPUDDIN_LEGACY_CUDA_RNG_INDEX"] = str(legacy_binding["device_index"])
        events_path = event_file(job)
        events_path.parent.mkdir(parents=True, exist_ok=True)
        self._offsets[job_id] = events_path.stat().st_size if events_path.exists() else 0
        log_path = log_file(job)
        # Resumed runs append to the same log; exit diagnostics read only this launch's output.
        self._log_starts[job_id] = log_path.stat().st_size if log_path.exists() else 0
        kwargs: dict[str, Any] = {}
        if os.name == "nt":  # pragma: no cover
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        if reuse is not None:
            # The worker already holds this base model: hand it the comparison.
            handoff = reuse.control / "next.json"
            temporary = handoff.with_suffix(".tmp")
            handoff_data = {"request": str(cfg_path), "log": str(log_path)}
            capture = self._output_captures.get(id(reuse.proc))
            if capture is not None:
                handoff_data["log_capture"] = capture.switch_marker(log_path)
            temporary.write_text(json.dumps(handoff_data), encoding="utf-8")
            temporary.replace(handoff)
            proc = reuse.proc
            reuse.job_id = job_id
        else:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(run_dir), env=env, **kwargs
            )
            if isinstance(proc.stdout, io.IOBase):
                self._output_captures[id(proc)] = ProcessOutput(proc.stdout, log_path)
            if resident_control is not None:
                self._residents[devices] = _Resident(
                    proc, devices, key, resident_control, resident_label(job), job_id
                )
        self._procs[job_id] = proc
        self._devices[job_id] = device or "cpu"
        phase = "checking_communication" if count > 1 and sys.platform == "win32" else "starting"
        self._merge_progress(
            job_id,
            {
                "device": ", ".join(devices),
                "devices": list(devices),
                "gpu_count": count,
                "phase": phase,
                "wait_reason": "",
                "preempted_by": "",
                **({"legacy_cuda_rng_source": legacy_binding} if legacy_binding is not None else {}),
            },
        )
        self._outcome_seen.discard(job_id)
        self._set_status(
            job_id,
            "running",
            started_at=now(),
            pid=proc.pid,
            pid_created=capture_created(proc.pid),
            launch_event_offset=self._offsets[job_id],
            exit_code=None,
            resume_from=resume_from,
            forced_at=None,
        )
        self._publish("job.phase", {"job_id": job_id, "phase": phase})
        if job["type"] == "xyz":
            self._publish_models()

    # ----------------------------------------------------------------- kept models
    def loaded_models(self) -> list[dict[str, Any]]:
        """Base models that model-test workers keep; a busy one is drawing a comparison."""
        with self.db.lock:
            return [
                {"devices": list(r.devices), "label": r.label, "busy": r.job_id is not None, "job_id": r.job_id}
                for r in self._residents.values()
                if r.proc.poll() is None
            ]

    def release_models(self, *, wait: float = 0) -> int:
        """End the idle workers that keep a base model; a busy one keeps drawing. Returns how many ended."""
        with self.db.lock:
            idle = [r for r in self._residents.values() if r.job_id is None]
            for resident in idle:
                self._release(resident)
        deadline = time.monotonic() + wait
        for resident in idle:
            try:
                resident.proc.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                break
        return len(idle)

    def _publish_models(self) -> None:
        self._publish("xyz.models", {"models": self.loaded_models()})

    def _reusable(self, job: dict[str, Any]) -> _Resident | None:
        """An idle worker that already holds the base model ``job`` compares with, on a card it may use."""
        key = resident_key(job)
        if key is None:
            return None
        requested = tuple(json.loads(job.get("gpu_devices_json") or "[]"))
        owned = {device for allocation in self._devices.values() for device in self._allocation(allocation)}
        for devices, resident in list(self._residents.items()):
            if (
                resident.job_id is None
                and resident.key == key
                and (not requested or requested == devices)
                and not owned & set(devices)
                and resident.proc.poll() is None
            ):
                return resident
        return None

    def _detach(self, job_id: str) -> None:
        """The worker finished this comparison and waits for the next one with its model loaded."""
        with self.db.lock:
            proc = self._procs.pop(job_id)
            self._devices.pop(job_id, None)
            self._log_starts.pop(job_id, None)
            self._outcome_seen.discard(job_id)
            self._staying.discard(job_id)
            # The code a worker ending with this comparison would have exited with.
            row = self.db.fetchone("SELECT status FROM jobs WHERE id=?", (job_id,))
            self.db.update("jobs", job_id, {"exit_code": 0 if row and row["status"] == "completed" else 130})
            for resident in self._residents.values():
                if resident.proc is proc:
                    resident.job_id = None
                    resident.idle_since = time.monotonic()
            self._publish_models()

    def _release(self, resident: _Resident) -> None:
        self._residents.pop(resident.devices, None)
        self._kill_process_tree(resident.proc)
        self._releasing.append((resident.proc, time.monotonic()))
        shutil.rmtree(resident.control, ignore_errors=True)
        self._publish_models()

    def _forget_resident(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            self._detach_output(proc)
        for resident in list(self._residents.values()):
            if resident.proc is proc:
                self._residents.pop(resident.devices, None)
                shutil.rmtree(resident.control, ignore_errors=True)
                self._publish_models()

    def _reap_residents(self) -> None:
        with self.db.lock:
            for proc, _since in self._releasing:
                if proc.poll() is not None:
                    self._detach_output(proc)
            # A worker that outlives its kill for long must not hold the queue forever.
            self._releasing = [
                (proc, since)
                for proc, since in self._releasing
                if proc.poll() is None and time.monotonic() - since < RELEASE_WAIT_SECONDS
            ]
            for resident in list(self._residents.values()):
                if resident.job_id is not None:
                    continue
                if resident.proc.poll() is not None:
                    self._forget_resident(resident.proc)
                elif time.monotonic() - resident.idle_since >= RESIDENT_IDLE_SECONDS:
                    self._release(resident)

    # ----------------------------------------------------------------- events
    def _publish(self, type_: str, data: dict[str, Any]) -> None:
        if type_ in {"job.state", "job.phase", "job.checkpoint", "job.tts_sample"} and data.get("job_id"):
            row = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (data["job_id"],))
            if row and row["type"] in TTS_JOBS:
                payload = json.loads(row["config_json"] or "{}")
                data = {**data, "project_id": row.get("project_id"), "version_id": row.get("version_id"),
                        "source_job_id": (payload.get("tts_sample") or {}).get("source_job_id")}
        pending = self._pending_events.get()
        if pending is None:
            self.bus.publish(type_, data)
        else:
            pending.append((type_, data))

    def _pump_events(self, job_id: str) -> bool:
        """Consume one bounded batch; return whether no complete backlog remains.

        Workers can emit much faster than a network-backed SQLite file commits.
        One transaction per batch avoids a durable write per progress event, and
        a bounded batch gives HTTP requests and other jobs a turn between polls.
        """
        job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not job:
            return True
        path = event_file(job)
        if not path.exists():
            return True
        offset = self._offsets.get(job_id, 0)
        end = offset
        events = []
        with open(path, "rb") as f:
            f.seek(offset)
            drained = True
            for _ in range(EVENT_BATCH_SIZE):
                line = f.readline()
                if not line.endswith(b"\n"):
                    break  # Leave a partially written line for the next poll.
                end = f.tell()
                events.append(line)
                if end - offset >= EVENT_BATCH_BYTES:
                    drained = not f.read(1)
                    break
            else:
                drained = not f.read(1)
        if not events:
            return drained
        # Neither SSE nor the read cursor can get ahead of committed state. A
        # ContextVar isolates HTTP-control publications from this synchronous batch.
        pending: list[tuple[str, dict[str, Any]]] = []
        with self.db.lock:
            outcome_seen = job_id in self._outcome_seen
            token = self._pending_events.set(pending)
            try:
                with self.db.transaction():
                    for line in events:
                        try:
                            ev = json.loads(line)
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        if isinstance(ev, dict):
                            self._handle_event(job_id, ev)
            except BaseException:
                if not outcome_seen:
                    self._outcome_seen.discard(job_id)
                raise
            finally:
                self._pending_events.reset(token)
            self._offsets[job_id] = end
            for type_, data in pending:
                self.bus.publish(type_, data)
        return drained

    def _handle_event(self, job_id: str, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        data = {k: v for k, v in ev.items() if k not in ("seq", "ts", "type")}
        data["job_id"] = job_id
        if t == "step":
            data["timestep_sampling"] = ev.get("timestep_sampling")
            progress = json.loads(
                self.db.fetchone("SELECT progress_json FROM jobs WHERE id=?", (job_id,))["progress_json"]
                or "{}"
            )
            progress.update(
                {
                    "phase": "training",
                    "preparing": False,
                    "step": ev["step"],
                    "epoch": ev["epoch"],
                    "eta_s": ev.get("eta_s"),
                    "it_s": ev.get("it_s"),
                    "mean_step_s": ev.get("mean_step_s"),
                    "mean_step_scope": ev.get("mean_step_scope"),
                    "vram_peak_mb": ev.get("vram_mb"),
                    "vram_metric": ev.get("vram_metric"),
                }
            )
            latest = {
                key: ev.get(key)
                for key in (
                    "loss", "loss_ema", "lr", "loss_mean", "loss_count", "loss_mean_scope", "timestep_sampling",
                )
            }
            self.db.update(
                "jobs", job_id, {"progress_json": json.dumps(progress), "latest_json": json.dumps(latest)}
            )
            self._publish("job.step", data)
        elif t == "run.prepared":
            self._merge_timestep_status(job_id, ev, data)
            self.db.update("jobs", job_id, {"resume_from": None})
            self._merge_progress(
                job_id,
                {
                    "total_steps": ev.get("total_steps"),
                    "steps_per_epoch": ev.get("steps_per_epoch"),
                    "preparing": False,
                    **({"preview_seeds": ev["preview_seeds"]} if isinstance(ev.get("preview_seeds"), dict) else {}),
                },
            )
            self._publish(
                "job.phase",
                {"job_id": job_id, "phase": "prepared", **{k: v for k, v in data.items() if k != "job_id"}},
            )
        elif t == "run.resumed":
            self._merge_timestep_status(job_id, ev, data)
            resumed = {"resumed_at": now(), "resumed_step": ev.get("step")}
            self._merge_progress(job_id, resumed)
            self._publish("job.phase", {**data, "progress": resumed})
        elif t == "phase.changed":
            self._merge_progress(job_id, {"phase": ev.get("phase")})
            self._publish("job.phase", data)
        elif t == "tts.stage.completed":
            job = self.db.fetchone("SELECT type FROM jobs WHERE id=?", (job_id,))
            if job and job["type"] in TTS_JOBS:
                progress = {"step": ev["step"], "epoch": ev["epoch"]}
                self._merge_progress(job_id, progress)
                self._publish("job.phase", {"job_id": job_id, "stage": ev.get("stage"), "progress": progress})
        elif t == "cache.progress":
            self._merge_progress(
                job_id,
                {"cache_done": ev.get("done"), "cache_total": ev.get("total"), "cache_kind": ev.get("kind")},
            )
            self._publish("job.cache_progress", data)
        elif t == "sample.progress":
            self._publish("job.sample_progress", data)
        elif t == "xyz.progress":
            self._merge_progress(
                job_id, {k: v for k, v in data.items() if k != "job_id"},
                nullable=("sample_steps_per_second", "eta_seconds"),
            )
            self._publish("job.xyz_progress", data)
        elif t == "validation":
            self._publish("job.validation", data)
        elif t == "sample.saved":
            row = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
            events_path = event_file(row) if row and row["run_dir"] else None
            self._publish(
                "job.sample",
                {
                    **data,
                    "url": f"/api/jobs/{job_id}/files?path={Path(ev['path']).name}&kind=sample",
                    "created_at": ev.get("ts"),
                    "loss": sample_event_loss(ev, events_path),
                },
            )
        elif t == "checkpoint.saved":
            job = self.db.fetchone("SELECT type FROM jobs WHERE id=?", (job_id,))
            if ev.get("kind") in {"weights", "model"} and job and job["type"] not in TTS_JOBS:
                self._register_artifact(job_id, ev)
            self._publish("job.checkpoint", data)
        elif t == "tts.sample.saved":
            self._publish("job.tts_sample", data)
        elif t == "warning":
            self._publish("job.warning", data)
        elif t in ("run.finished", "run.paused", "run.stopped", "run.failed"):
            if ev.get("resident") and t in ("run.finished", "run.stopped"):
                self._staying.add(job_id)
            self._set_terminal(job_id, t, ev)
        else:
            self._publish("job.event", data)

    def _merge_timestep_status(self, job_id: str, ev: dict[str, Any], data: dict[str, Any]) -> None:
        if "timestep_sampling" not in ev:
            return
        row = self.db.fetchone("SELECT latest_json FROM jobs WHERE id=?", (job_id,))
        latest = json.loads(row["latest_json"] or "{}")
        latest["timestep_sampling"] = ev["timestep_sampling"]
        self.db.update("jobs", job_id, {"latest_json": json.dumps(latest)})
        data["latest"] = {"timestep_sampling": ev["timestep_sampling"]}
        if isinstance(ev["timestep_sampling"], dict):
            data["step"] = ev["timestep_sampling"]["step"]

    def _merge_progress(self, job_id: str, patch: dict[str, Any], *, nullable: tuple[str, ...] = ()) -> None:
        row = self.db.fetchone("SELECT progress_json FROM jobs WHERE id=?", (job_id,))
        progress = json.loads(row["progress_json"] or "{}") if row else {}
        progress.update({k: v for k, v in patch.items() if v is not None or k in nullable})
        self.db.update("jobs", job_id, {"progress_json": json.dumps(progress)})

    def _register_artifact(self, job_id: str, ev: dict[str, Any]) -> None:
        job = self.db.fetchone("SELECT project_id, version_id, name FROM jobs WHERE id=?", (job_id,))
        path = Path(ev["path"])
        if not path.exists():
            return
        aid = new_id("a")
        self.db.insert(
            "artifacts",
            {
                "id": aid,
                "project_id": job["project_id"] if job else None,
                "version_id": job["version_id"] if job else None,
                "job_id": job_id,
                "name": path.name,
                "path": str(path),
                "size": sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())
                if path.is_dir()
                else path.stat().st_size,
                "kind": ev.get("kind", "weights"),
                "step": ev.get("step"),
                "created_at": now(),
                "meta_json": "{}",
            },
        )
        self._publish("artifact.created", {"job_id": job_id, "artifact_id": aid, "path": str(path)})

    def _set_terminal(self, job_id: str, event_type: str, event: dict[str, Any] | None = None) -> None:
        status = {
            "run.finished": "completed",
            "run.paused": "paused",
            "run.stopped": "cancelled",
            "run.failed": "failed",
        }[event_type]
        fields: dict[str, Any] = {"finished_at": now(), "error": None}
        event = event or {}
        if status == "failed":
            fields["error"] = str(
                event.get("error") or event.get("message") or "training failed; see run.log"
            )
        self._outcome_seen.add(job_id)
        if status == "paused":
            job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
            # Newer trainers name the pause point by its save time; older ones reuse state-paused.
            reported = event.get("state_path")
            state = (
                Path(reported)
                if isinstance(reported, str) and reported
                else state_directory(job) / "state-paused"
            )
            fields["resume_from"] = (
                job["resume_from"]
                if event.get("preparing")
                else (str(state) if (state / "state.json").exists() else None)
            )
            previous = json.loads(job["progress_json"] or "{}") if job else {}
            # The job page shows that a run was paused and where, once it resumes.
            pause = {"preparing": bool(event.get("preparing"))}
            if not event.get("preparing"):
                pause.update(
                    pause_count=int(previous.get("pause_count") or 0) + 1,
                    paused_at=now(),
                    paused_step=event.get("step"),
                )
            self._merge_progress(job_id, pause)
        self._set_status(job_id, status, **fields)

    def _on_exit(self, job_id: str, code: int | None) -> None:
        if proc := self._procs.get(job_id):
            self._finish_output(proc)
        log_start = self._log_starts.pop(job_id, 0)
        # A resume or cancel request must not land between reading the status and writing it back.
        with self.db.lock:
            job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
            if not job:
                return
            failed_after_completion = job["status"] == "completed" and code is not None and code != 0
            if (job["status"] in TERMINAL or job_id in self._outcome_seen) and not failed_after_completion:
                self._outcome_seen.discard(job_id)
                self._set_status(job_id, job["status"], exit_code=code)
                return
            self._outcome_seen.discard(job_id)
            status = ("cancelled" if job["status"] == "cancelling" else
                      "interrupted" if code in {-9, -15} and not failed_after_completion else "failed")
            error = None
            if status == "interrupted":
                from .job_processes import remaining_workers

                if remaining_workers(job):
                    self._orphaned[job_id] = job
                error = INTERRUPTED_ERROR
            if status == "failed":
                error = _exit_error(job, code, completed=failed_after_completion)
                details = _exit_diagnostics(log_file(job), log_start)
                if details:
                    error += "：" + "；".join(details)
            self._set_status(job_id, status, finished_at=now(), exit_code=code, error=error)

    def _finish_output(self, proc: subprocess.Popen) -> None:
        """Stop tracking a worker's output, waiting briefly for its last lines off the event loop.

        The loop never waits here: its callers drain first (``_output_drained``,
        ``_drain_output``), so a descendant holding the pipe cannot stall the API.
        """
        capture = self._output_captures.pop(id(proc), None)
        if capture is None or capture.finished:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            capture.join()

    def _detach_output(self, proc: subprocess.Popen) -> None:
        """Forget a released worker's capture; its thread still drains what is left into the log."""
        self._output_captures.pop(id(proc), None)

    def _output_drained(self, job_id: str, proc: subprocess.Popen) -> bool:
        """Whether an exited job's output reached its log, or a holder of the pipe had its time."""
        capture = self._output_captures.get(id(proc))
        if capture is not None and not capture.finished:
            since = self._draining_since.setdefault(job_id, time.monotonic())
            if time.monotonic() - since < OUTPUT_DRAIN_SECONDS:
                return False
        self._draining_since.pop(job_id, None)
        return True

    async def _drain_output(self, proc: subprocess.Popen) -> None:
        capture = self._output_captures.get(id(proc))
        if capture is not None and not capture.finished:
            await asyncio.to_thread(capture.join, OUTPUT_DRAIN_SECONDS)

    def _set_status(self, job_id: str, status: str, **fields: Any) -> None:
        with self.db.lock:
            self.db.update("jobs", job_id, {"status": status, **fields})
            row = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
            if row and status == "failed" and "exit_code" in fields:
                try:
                    append_failure_record(log_file(row), row)
                except OSError:
                    # The saved outcome remains available through the log API when the disk cannot accept it.
                    log.exception("could not append the exit record for job %s", job_id)
        self._publish(
            "job.state",
            {
                "job_id": job_id,
                "status": status,
                "progress": json.loads(row["progress_json"] or "{}") if row else {},
                "error": row["error"] if row else None,
                "exit_code": row["exit_code"] if row else None,
            },
        )
        self._publish("queue.changed", {})

    # ----------------------------------------------------------------- control
    def request(self, job_id: str, command: str) -> dict[str, Any]:
        with self.db.lock:
            return self._request(job_id, command)

    def _request(self, job_id: str, command: str) -> dict[str, Any]:
        job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not job:
            raise KeyError(job_id)
        if job["type"] in TTS_JOBS and getattr(self, "context", None) is not None:
            from .tts_job_actions import assert_action

            assert_action(self.context, job, command)
            if command == "retry":
                raise ValueError("语音重试需要通过带请求标识的任务接口创建。")
        if job["type"] == "xyz" and command not in {"cancel", "retry", "force"}:
            raise ValueError("模型测试支持取消、重试和强制开始，不能执行训练任务的暂停、恢复或保存操作。")
        if job["type"] in TTS_JOBS and command not in {"cancel", "retry", "force"}:
            raise ValueError("语音任务支持取消、重试和强制开始，不支持暂停、恢复或手动保存。")
        if command in {"resume", "retry", "force"}:
            # The delete routes add the job under the same lock and remove its folders outside it.
            if job_id in deleting_jobs:
                raise ValueError("这个任务的文件正在删除，不能再开始。")
            self._check_job_version(job)
            if job.get("archived_at") is not None:
                raise ValueError("请先恢复已归档的任务。")
            if job_id in self._orphaned:
                if self._reap_orphans() and job_id in self._orphaned:
                    raise ValueError("原任务进程尚未退出，不能再次启动。")
                job = self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        status = job["status"]
        if status == "failed" and command in {"resume", "retry"} and self.is_running(job_id):
            raise ValueError("原任务进程尚未退出，不能再次启动。")
        if command == "pause":
            if status in ("queued", "scheduled"):
                self._set_status(job_id, "paused", forced_at=None)
            elif status == "running":
                self._control_file(job, "pause")
                self._merge_progress(job_id, {"preempted_by": ""})
                self._set_status(job_id, "pausing")
            else:
                raise ValueError(f"cannot pause a job in status {status}")
        elif command in ("resume", "force"):
            # Force starts the job ahead of the queue without the memory estimate; see _force_device.
            forced_at = now() if command == "force" else None
            if command == "force" and status in ("queued", "scheduled"):
                self._check_job_references(job, resume_from=job.get("resume_from"))
                self._set_status(job_id, "queued", forced_at=forced_at)
                return self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
            allowed = ("paused",) if command == "force" else ("paused", "failed", "cancelled", "interrupted")
            if status not in allowed:
                raise ValueError(f"cannot {command} a job in status {status}")
            progress = json.loads(job.get("progress_json") or "{}")
            resume_from = job.get("resume_from")
            if status in {"interrupted", "failed"}:
                from .job_recovery import recovery

                available = recovery(job, worker_alive=False)
                if not available["can_resume"]:
                    raise ValueError(available["reason"])
                resume_from = available["checkpoint_path"]
            elif not progress.get("preparing"):
                resume_from = resume_from or self._latest_state(state_directory(job))
            if status != "paused" and job["type"] != "cache" and not resume_from:
                raise ValueError("no checkpoint to resume from")
            self._check_job_references(job, resume_from=resume_from)
            # The last run's phase ("saving", ...) would read as what the waiting job is doing.
            self._merge_progress(job_id, {"phase": "", "wait_reason": self._blocked_reason or ""})
            self._set_status(
                job_id, "queued", resume_from=resume_from, error=None, finished_at=None, forced_at=forced_at
            )
        elif command == "cancel":
            if status in {"interrupted", "paused"} and job_id in self._orphaned:
                self._control_file(job, "stop")
                self._set_status(job_id, "cancelling")
            elif status in ("queued", "scheduled", "paused", "interrupted"):
                self._set_status(job_id, "cancelled", finished_at=now(), forced_at=None)
            elif status in ("running", "pausing"):
                self._control_file(job, "stop")
                self._set_status(job_id, "cancelling")
                proc = self._procs.get(job_id)
                if proc is not None and self._event_loop is not None:
                    self._event_loop.call_soon_threadsafe(
                        self._event_loop.call_later, 30, self._force_kill, job_id, proc
                    )
            else:
                raise ValueError(f"cannot cancel a job in status {status}")
        elif command == "save":
            if status != "running":
                raise ValueError("job is not running")
            self._control_file(job, "save")
        elif command == "retry":
            return self.clone(job)
        else:
            raise ValueError(f"unknown command {command}")
        return self.db.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    def _latest_state(self, run_dir: Path) -> str | None:
        states = sorted(
            (p for p in run_dir.glob("state-*") if (p / "state.json").is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        return str(states[-1]) if states else None

    def _job_preview_seeds(self, job: dict[str, Any]) -> dict[str, Any]:
        """Keep explicit runtime records; old queue snapshots used zero as random."""
        keys = {"preview_seed_version", "preview_seed", "preview_prompt_seed_nonce", "preview_prompt_seeds"}
        state: dict[str, Any] = {"preview_seed_version": 1}
        recorded = json.loads(job.get("progress_json") or "{}").get("preview_seeds")
        if isinstance(recorded, dict):
            state.update({key: value for key, value in recorded.items() if key in keys})
        config = json.loads(job.get("config_json") or "{}")
        checkpoint = (job.get("resume_from") or config.get("checkpoint", {}).get("resume")
                      or self._latest_state(state_directory(job)))
        if checkpoint:
            try:
                metadata = json.loads((Path(checkpoint) / "state.json").read_text(encoding="utf-8"))
                extra = metadata["progress"]["extra"]
                if any(key in extra for key in keys):
                    state["preview_seed_version"] = extra.get("preview_seed_version", 1)
                    state.update({key: value for key, value in extra.items() if key in keys})
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
        return state

    def _control_file(self, job: dict[str, Any], name: str) -> None:
        ctl = Path(job["run_dir"]) / "control"
        ctl.mkdir(parents=True, exist_ok=True)
        (ctl / name).touch()
        # File control works on Windows and cannot SIGINT a child before its
        # handlers are installed. The trainer polls it during preparation too.

    def _force_kill(self, job_id: str, expected: subprocess.Popen | None = None) -> None:
        proc = self._procs.get(job_id)
        if proc is not None and (expected is None or proc is expected) and proc.poll() is None:
            self._kill_process_tree(proc)

    @staticmethod
    def _kill_process_tree(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        if os.name == "nt":  # pragma: no cover
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=10, check=False
            )
        else:
            import psutil

            # torchrun gives every rank its own session/process group. Killing
            # only the launcher's group leaves those ranks and DataLoader
            # workers alive. Freeze each owned parent before discovering its
            # children so elastic cannot restart a rank while we tear it down.
            # psutil retains each process identity and rejects reused PIDs.
            owned = []
            try:
                pending = [psutil.Process(proc.pid)]
                while pending:
                    process = pending.pop()
                    try:
                        process.suspend()
                        owned.append(process)
                        pending.extend(process.children())
                    except psutil.NoSuchProcess:
                        continue
            except psutil.NoSuchProcess:
                pass
            finally:
                for process in reversed(owned):
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass

    def clone(self, job: dict[str, Any]) -> dict[str, Any]:
        with self.db.lock:
            return self._clone(job)

    def _clone(self, job: dict[str, Any]) -> dict[str, Any]:
        from .job_layout import makes_products, renamed_for_job

        self._check_job_version(job)
        if job["type"] in TTS_JOBS and getattr(self, "context", None) is not None:
            raise ValueError("语音重试需要通过带请求标识的任务接口创建。")
        if job["type"] in TTS_JOBS:
            from .routes_tts import launch_payload

            launch_payload(job)
        if job["type"] == "xyz":
            payload = json.loads(job["config_json"])
            source_id = payload["xyz"]["source_job_id"]
            if not self.db.fetchone("SELECT id FROM jobs WHERE id=? AND type='train'", (source_id,)):
                raise ValueError("来源训练任务已删除，请选择其他训练任务生成模型测试。")
            for checkpoint in payload["xyz"].get("checkpoints", {}).values():
                if not Path(checkpoint["path"]).exists():
                    raise ValueError("模型测试使用的训练权重已删除，请重新选择权重。")
        new = new_id("j")

        def sibling(path: Path, fallback: Path) -> Path:
            # The new job's files go where the original's did, in folders named after the new job.
            return renamed_for_job(path, job["id"], new) or fallback

        run_dir = sibling(Path(job["run_dir"]), Path(job["run_dir"]).parent / new)
        samples_dir = (
            sibling(Path(job["samples_dir"]), run_dir / "samples")
            if job.get("samples_dir")
            else run_dir / "samples"
        )
        image_job = job["type"] in {"train", "cache"}
        preview_state = self._job_preview_seeds(job) if image_job else None
        cfg = self._image_config(job, preview_state) if image_job else json.loads(job["config_json"])
        objective = cfg.get("objective", {})
        if (
            job["type"] in {"train", "cache"}
            and objective.get("timestep_sampling") == "resolution_sqrt"
            and objective.get("resolution_reference_mode") == "auto"
        ):
            from ypuddin.config.timestep_reference import supports_resolution_reference

            reference = objective.get("resolution_reference_tokens_resolved")
            if supports_resolution_reference(cfg.get("model", {}).get("family", "anima")) and (
                type(reference) is not int or reference <= 0
            ):
                raise ValueError("原任务缺少有效的自动参考 token，无法重试；请重新创建训练任务。")
        checkpoint = cfg.setdefault("checkpoint", {})
        products = Path(checkpoint.get("output_dir") or job["run_dir"])
        checkpoint["output_dir"] = str(sibling(products, run_dir) if makes_products(job["type"]) else run_dir)
        checkpoint["resume"] = None
        checkpoint["state_dir"] = str(sibling(state_directory(job), run_dir))
        events = event_file(job)
        cfg.setdefault("logging", {})["events_path"] = str(sibling(events, run_dir / "events.jsonl"))
        cfg["logging"]["output_dir"] = str(Path(cfg["logging"]["events_path"]).parent)
        if job["type"] in {"train", "cache"}:
            cfg["logging"]["level"] = "debug"
        if image_job:
            execution = TrainConfig.model_validate(cfg)
            if execution.sampling.enabled or execution.sampling.output_dir is not None:
                execution.sampling.output_dir = str(samples_dir)
            cfg = project_config_for_execution(execution)
        else:
            cfg.setdefault("sampling", {})["output_dir"] = str(samples_dir)
        manifests = nullcontext()
        if job["type"] == "xyz":
            from .xyz import clone_reference_inputs

            self._check_job_references({**job, "run_dir": str(run_dir), "samples_dir": str(samples_dir)}, cfg)
            manifests = clone_reference_inputs(cfg, run_dir)
        if job["type"] == "tts_train":
            from .routes_tts import cloned_manifests

            manifests = cloned_manifests(cfg, run_dir)
        with manifests:
            self._check_job_references({**job, "run_dir": str(run_dir), "samples_dir": str(samples_dir)}, cfg)
            self.db.insert(
                "jobs",
                {
                    "id": new,
                    "type": job["type"],
                    "name": job["name"] + " (retry)",
                    "project_id": job["project_id"],
                    "version_id": job.get("version_id"),
                    "status": "queued",
                    "priority": job["priority"],
                    "gpu_devices_json": job.get("gpu_devices_json") or "[]",
                    "created_at": now(),
                    "run_dir": str(run_dir),
                    "samples_dir": str(samples_dir),
                    "config_json": json.dumps(cfg),
                    "progress_json": json.dumps(
                        {
                            "estimated_peak_mb": json.loads(job.get("progress_json") or "{}").get(
                                "estimated_peak_mb"
                            ),
                            "estimated_host_mb": json.loads(job.get("progress_json") or "{}").get("estimated_host_mb"),
                            **({"preview_seeds": preview_state, "execution_config_version": EXECUTION_CONFIG_VERSION}
                               if image_job else {}),
                        }
                    ),
                    "latest_json": "{}",
                },
            )
        self._publish("queue.changed", {})
        return self.db.fetchone("SELECT * FROM jobs WHERE id=?", (new,))

    def is_running(self, job_id: str) -> bool:
        return job_id in self._procs or job_id in self._orphaned

    def _check_job_references(
        self, job: dict[str, Any], config: dict | None = None, *, resume_from: str | None = None
    ) -> None:
        context = getattr(self, "context", None)
        if context is None or job["type"] in TTS_JOBS:
            return
        from .versions import reject_deleting_references

        if config is None:
            config = json.loads(job["config_json"])
        if resume_from:
            config = {**config, "checkpoint": {**config.get("checkpoint", {}), "resume": resume_from}}
        if job["type"] == "xyz":
            from .xyz import file_reference_config

            config = file_reference_config(config)
        reject_deleting_references(context, [config, job.get("run_dir"), job.get("samples_dir")])

    def _check_job_version(self, job: dict[str, Any]) -> None:
        from .errors import ApiError

        if job.get("project_id"):
            if getattr(self, "context", None) is not None:
                from .versions import assert_not_deleting

                assert_not_deleting(self.context, job["project_id"], job.get("version_id"))
            project = self.db.fetchone("SELECT archived FROM projects WHERE id=?", (job["project_id"],))
            if not project or project["archived"]:
                raise ApiError(
                    "项目已归档或不可用，请先恢复项目再创建或恢复任务。", code="project.archived", status=409
                )
        if job.get("version_id"):
            version = self.db.fetchone("SELECT * FROM project_versions WHERE id=?", (job["version_id"],))
            if not version or version["status"] != "ready" or version["busy"] or version["archived"]:
                raise ApiError(
                    "任务所属版本不可用、已归档或正在处理，请检查版本状态。", code="version.busy", status=409
                )
