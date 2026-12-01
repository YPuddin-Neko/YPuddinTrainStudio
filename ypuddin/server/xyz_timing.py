"""Wall-clock sampling progress for a single XYZ request."""

import math
import time
from collections.abc import Callable


class XyzTiming:
    def __init__(self, cell_steps: list[int], synchronize: Callable[[], None] | None = None):
        self.synchronize = synchronize
        self.future_steps = sum(cell_steps)
        self.cell_count = len(cell_steps)
        self.saved_cells = 0
        self.steps_done = 0
        self.sampling_seconds = 0.0
        self.output_seconds = 0.0
        self.setup_seconds = 0.0
        self.observed_setups = 0

    def _progress(self, rate: float | None, remaining_steps: int) -> dict[str, float | None]:
        eta = None
        remaining_cells = self.cell_count - self.saved_cells
        if remaining_cells and self.steps_done and self.sampling_seconds > 0:
            estimate = remaining_steps * self.sampling_seconds / self.steps_done
            if self.saved_cells:
                estimate += remaining_cells * self.output_seconds / self.saved_cells
            if self.observed_setups:
                future_setups = self.cell_count - 1 - self.observed_setups
                estimate += future_setups * self.setup_seconds / self.observed_setups
            # The first decode has no observed cost yet, even when sampling is over.
            if estimate > 0:
                eta = estimate
        return {"sample_steps_per_second": rate, "eta_seconds": eta}

    def start_cell(self, planned_steps: int) -> dict[str, float | None]:
        self.future_steps -= planned_steps
        self.cell_step = 0
        self.rate = None
        self.next_probe = 1
        self.started = self.last_step_at = time.monotonic()
        if self.saved_cells:
            self.setup_seconds += self.started - self.saved_at
            self.observed_setups += 1
        return self._progress(None, self.future_steps + planned_steps)

    def _observe(self, done: int) -> None:
        now = time.monotonic()
        self.steps_done += done - self.cell_step
        self.sampling_seconds += now - self.last_step_at
        self.cell_step, self.last_step_at = done, now
        elapsed = now - self.started
        self.rate = done / elapsed if done and elapsed > 0 else None

    def step(self, done: int, total: int) -> dict[str, float | None]:
        if self.synchronize is None or done == total:
            self._observe(done)
        elif self.next_probe <= done:
            self.synchronize()
            self._observe(done)
            # Probe roughly once per second of observed work, leaving intervening steps asynchronous.
            self.next_probe = done + max(2, math.ceil(self.rate or 0))
        return self._progress(self.rate, self.future_steps + total - self.cell_step)

    def decoding(self) -> dict[str, float | None]:
        return self._progress(None, self.future_steps)

    def saved(self) -> dict[str, float | None]:
        self.saved_at = time.monotonic()
        self.output_seconds += self.saved_at - self.last_step_at
        self.saved_cells += 1
        return self._progress(None, self.future_steps)
