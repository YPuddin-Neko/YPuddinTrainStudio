"""Image training VRAM advisories and device memory admission checks."""

from __future__ import annotations

import math
from typing import Any

from ypuddin.train.memory_budget import (
    HEADROOM,
    IDLE_SHARE,
    NEAR_CAPACITY_SHARE,
    available_memory_budget,
    device_capacity,
)
from ypuddin.train.memory_budget import host_memory_error as host_memory_error


def admission_estimate(memory: dict[str, Any], *, cache_only: bool = False) -> float | None:
    """Use the planner's capacity estimate, or a legacy payload's original peak.

    An explicit unknown stays unknown. Cache workers only run encoding phases,
    so their admission value must not inherit the training or preview peak.
    """
    if cache_only:
        key = (
            "cache_phase_capacity_mb_estimates"
            if "cache_phase_capacity_mb_estimates" in memory
            else "cache_phase_peak_mb_estimates"
        )
        phases = memory.get(key)
        values = list(phases.values()) if isinstance(phases, dict) else []
        return max(values) if values and all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in values
        ) else None
    value = memory.get(
        "capacity_peak_mb_estimate",
        memory.get("peak_mb_estimate"),
    )
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB"


def device_label(device: str) -> str:
    return f"GPU {device.split(':', 1)[1]}" if device.startswith("cuda:") else device.upper()


def physical_total(gpu: dict[str, Any]) -> float:
    total = gpu.get("mem_total_mb")
    # An unknown physical total could fit, even if a working-set limit is known.
    return total if type(total) in (int, float) and math.isfinite(total) and total > 0 else math.inf


def idle_training_device(gpu: dict[str, Any]) -> dict[str, Any]:
    """A queued training plan compares physical capacity after the Studio owner exits."""
    return {"device": gpu["device"], "mem_total_mb": gpu.get("mem_total_mb")}


def external_vram_wait(estimate_mb: float | None, gpu: dict[str, Any]) -> str | None:
    """Only consider measured allocations on a dedicated GPU with no Studio owner."""
    if not gpu["device"].startswith("cuda:") or not estimate_mb:
        return None
    total, used, free = (gpu.get(key) for key in ("mem_total_mb", "mem_used_mb", "mem_free_mb"))
    # Free memory alone includes driver reservations. MPS reports system RAM.
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (total, used, free)):
        return None
    if not (0 <= free < total * IDLE_SHARE and total * (1 - IDLE_SHARE) < used <= total and free < estimate_mb):
        return None
    return f"等待外部应用释放显存：{device_label(gpu['device'])} 当前可用 {gb(free)}，预计峰值 {gb(estimate_mb)}"


def training_vram_warning(estimate: float | None, devices: list[dict[str, Any]]) -> dict[str, Any] | None:
    budgets = [(budget, gpu) for gpu in devices if (budget := available_memory_budget(gpu)) is not None]
    if estimate is None or not budgets:
        return None
    budget, gpu = min(budgets, key=lambda pair: pair[0])
    capacity = device_capacity(gpu)
    if estimate <= budget and (capacity is None or estimate <= capacity * NEAR_CAPACITY_SHARE):
        return None
    return {
        "code": "vram.tight",
        "msg": f"estimated peak {estimate:.0f} MB, {device_label(gpu['device'])} budget {budget:.0f} MB",
        "device": gpu["device"], "estimate_mb": estimate, "budget_mb": budget, "capacity_mb": capacity,
    }


def waiting_training_vram_warning(
    estimate: float | None, inventory: list[dict[str, Any]], count: int,
) -> dict[str, Any] | None:
    """Apply the idle threshold to the limiting card of the largest eligible set."""
    candidates = [gpu for gpu in inventory if count == 1 or gpu["device"].startswith("cuda:")]
    if estimate is None or len(candidates) < count:
        return None

    candidates.sort(key=physical_total, reverse=True)
    limiting = candidates[count - 1]
    capacity = physical_total(limiting)
    if estimate <= capacity:
        return training_vram_warning(estimate, [idle_training_device(limiting)])
    label = device_label(limiting["device"])
    return {
        "code": "vram.tight",
        "msg": f"estimated peak {estimate:.0f} MB exceeds {label} capacity {capacity:.0f} MB",
        "device": limiting["device"], "estimate_mb": estimate, "capacity_mb": capacity, "budget_mb": None,
    }


def capacity_shortfall(
    estimate_mb: float | None, devices: list[dict[str, Any]], count: int = 1
) -> dict[str, Any] | None:
    """The device that limits a run whose estimate cannot fit; None when it fits or is unknown."""
    if not estimate_mb:
        return None
    sized = sorted(
        (
            device
            for device in devices
            if device_capacity(device) is not None
        ),
        key=device_capacity,
        reverse=True,
    )
    if len(sized) < max(1, count):
        return None  # Missing devices are reported by the device-selection checks.
    limit = sized[max(1, count) - 1]
    capacity = device_capacity(limit)
    if estimate_mb <= capacity * HEADROOM:
        return None
    return {"estimate_mb": estimate_mb, "capacity_mb": capacity, "device": limit["device"]}


def shortfall_error(shortfall: dict[str, Any]) -> dict[str, str]:
    """A plan error; the interface words it for the reader's language."""
    return {
        "loc": "memory",
        "msg": (
            f"estimated peak memory {gb(shortfall['estimate_mb'])} exceeds "
            f"{device_label(shortfall['device'])} capacity {gb(shortfall['capacity_mb'])}"
        ),
    }


def shortfall_reason(shortfall: dict[str, Any]) -> str:
    """Why a queued run cannot start on this machine."""
    return (
        f"预计显存峰值 {gb(shortfall['estimate_mb'])}，超过 {device_label(shortfall['device'])} 的 "
        f"{gb(shortfall['capacity_mb'])} 容量，显卡空闲时也无法启动。"
        "开启梯度检查点、减小批大小或降低训练尺寸后可重新训练。"
    )


def fits_now(estimate_mb: float | None, device: dict[str, Any]) -> bool:
    """Whether the run can start on this device at the moment."""
    budget = available_memory_budget(device)
    return not estimate_mb or budget is None or estimate_mb <= budget
