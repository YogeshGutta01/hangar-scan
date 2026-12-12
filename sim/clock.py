"""Simulated clock, battery model and run log."""
import json
from pathlib import Path


class RunLog:
    """Append-only JSON-lines log: poses, captures, collisions, charging."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a")

    def event(self, kind: str, **fields):
        self._f.write(json.dumps({"event": kind, **fields}) + "\n")
        self._f.flush()


class Battery:
    """Linear drain at a fixed runtime; charging takes the datasheet charge time (10-90%)."""

    def __init__(self, runtime_h: float, charge_time_h: float, low: float = 0.15):
        self.runtime_s, self.charge_s, self.low = runtime_h * 3600, charge_time_h * 3600, low
        self.level = 1.0

    def drain(self, seconds: float):
        self.level = max(0.0, self.level - seconds / self.runtime_s)

    @property
    def needs_charge(self):
        return self.level <= self.low

    def charge(self) -> float:
        """Charge to 90%; returns seconds spent."""
        needed = max(0.0, 0.9 - self.level)
        self.level = max(self.level, 0.9)
        return needed / 0.8 * self.charge_s


class Agent:
    """Anything that moves on the shared clock: keeps its own busy-until time."""

    def __init__(self, name: str, battery: Battery | None = None, log: RunLog | None = None):
        self.name, self.battery, self.log, self.t = name, battery, log, 0.0

    def spend(self, seconds: float, what: str, **fields):
        if self.battery is not None:
            if self.battery.needs_charge:
                dt = self.battery.charge()
                self._log("charge", dt=round(dt, 1))
                self.t += dt
            self.battery.drain(seconds)
        self.t += seconds
        self._log(what, dt=round(seconds, 3), **fields)

    def _log(self, what, **fields):
        if self.log is not None:
            self.log.event(what, agent=self.name, t=round(self.t, 3), **fields)


def move_time(distance_m: float, vmax: float, accel: float) -> float:
    """Trapezoidal (or triangular) velocity profile."""
    d_acc = vmax * vmax / accel
    if distance_m <= d_acc:
        return 2.0 * (distance_m / accel) ** 0.5
    return 2.0 * vmax / accel + (distance_m - d_acc) / vmax
