from __future__ import annotations

import csv
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

import jsbsim
import numpy as np


# =========================
# Data models
# =========================

@dataclass
class AircraftState:
    aircraft_name: str
    trajectory_id: str
    trajectory_type: str = "composite"

    time: float = 0.0
    alt: float = 0.0
    speed: float = 0.0
    gamma: float = 0.0
    psi: float = 0.0
    phi: float = 0.0
    theta: float = 0.0
    lat: float = 0.0
    lon: float = 0.0


@dataclass
class TrimTable:
    x: np.ndarray
    throttle: np.ndarray
    elevator: np.ndarray


# =========================
# CSV
# =========================

CSV_FIELDS = [
    "time",
    "trajectory_id",
    "aircraft_name",
    "trajectory_type",
    "segment_name",
    "lat_deg",
    "lon_deg",
    "alt_ft",
    "phi_deg",
    "theta_deg",
    "psi_deg",
    "gamma_deg",
    "vc_kts",
    "vt_kts",
]


class CsvLogger:
    def __init__(self, path: str, fieldnames: List[str]):
        self.path = path
        self.fieldnames = fieldnames
        self._ensure_header()

    def _ensure_header(self) -> None:
        file_exists = os.path.exists(self.path)
        if file_exists and os.path.getsize(self.path) > 0:
            return

        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def write_row(self, row: dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


# =========================
# Context
# =========================

class TrajectoryContext:
    def __init__(
        self,
        aircraft_name: str,
        csv_path: str = "trajectories.csv",
        realtime: bool = False,
        debug: bool = True,
    ):
        self.aircraft_name = aircraft_name
        self.realtime = realtime
        self.debug = debug

        self.trajectory_id = str(uuid.uuid4())
        self.csv = CsvLogger(csv_path, CSV_FIELDS)

        jsbsim.FGJSBBase().debug_lvl = 0
        self.fdm = self._create_fdm()

        self.initial_wall_time: Optional[float] = None
        self.current_segment_name: str = "unknown"

    def _create_fdm(self) -> jsbsim.FGFDMExec:
        fdm = jsbsim.FGFDMExec(None)
        if not fdm.load_model(self.aircraft_name):
            raise RuntimeError(f"Failed to load aircraft model: {self.aircraft_name}")

        fdm["propulsion/set-running"] = -1
        fdm["aero/alpha-max-rad"] = math.radians(12)
        fdm["aero/alpha-min-rad"] = math.radians(-4.0)

        if self.realtime:
            fdm.set_output_directive("data_output/flightgear.xml")
            fdm["aero/blue"] = 1

        return fdm

    def set_segment(self, name: str) -> None:
        self.current_segment_name = name
        if self.debug:
            print(f"\n=== segment: {name} ===")

    def start_clock(self) -> None:
        if self.initial_wall_time is None:
            self.initial_wall_time = time.time()

    def sync_realtime(self) -> None:
        if not self.realtime:
            return

        self.start_clock()
        while self.fdm.get_sim_time() > (time.time() - self.initial_wall_time):
            time.sleep(0.001)

    def run_step(self) -> bool:
        self.sync_realtime()
        return self.fdm.run()

    def update_state_from_fdm(self, state: AircraftState) -> AircraftState:
        state.time = self.fdm.get_sim_time()
        state.alt = self.fdm["position/h-sl-ft"]
        state.speed = self.fdm["velocities/vc-kts"]
        state.gamma = self.fdm["flight-path/gamma-deg"]
        state.psi = self.fdm["attitude/psi-deg"]
        state.phi = self.fdm["attitude/phi-deg"]
        state.theta = self.fdm["attitude/theta-deg"]
        state.lat = self.fdm["position/lat-gc-deg"]
        state.lon = self.fdm["position/long-gc-deg"]
        return state

    def record(self, state: AircraftState) -> None:
        row = {
            "time": self.fdm.get_sim_time(),
            "trajectory_id": state.trajectory_id,
            "aircraft_name": state.aircraft_name,
            "trajectory_type": state.trajectory_type,
            "segment_name": self.current_segment_name,
            "lat_deg": self.fdm["position/lat-gc-deg"],
            "lon_deg": self.fdm["position/long-gc-deg"],
            "alt_ft": self.fdm["position/h-sl-ft"],
            "phi_deg": self.fdm["attitude/phi-deg"],
            "theta_deg": self.fdm["attitude/theta-deg"],
            "psi_deg": self.fdm["attitude/psi-deg"],
            "gamma_deg": self.fdm["flight-path/gamma-deg"],
            "vc_kts": self.fdm["velocities/vc-kts"],
            "vt_kts": self.fdm["velocities/vtrue-kts"],
        }
        self.csv.write_row(row)

    def print(self, message: str) -> None:
        if self.debug:
            print(message)


# =========================
# Base segment
# =========================

class TrajectorySegment:
    name = "base"

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        raise NotImplementedError

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        raise NotImplementedError

    def fly_interpolated_trim(
        self,
        ctx: TrajectoryContext,
        state: AircraftState,
        trim_table: TrimTable,
    ) -> AircraftState:
        raise NotImplementedError


# =========================
# Segments
# =========================

@dataclass
class ClimbSegment(TrajectorySegment):
    start_alt: float
    end_alt: float
    alt_step: float
    gamma: float
    speed: float
    name: str = "climb"

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        results = []
        fdm = ctx.fdm

        ctx.print(f"[{self.name}] build trim table")

        for alt in range(int(self.start_alt), int(self.end_alt) + 1, int(self.alt_step)):
            fdm["ic/h-sl-ft"] = alt
            fdm["ic/vc-kts"] = self.speed
            fdm["ic/gamma-deg"] = self.gamma
            fdm.run_ic()

            try:
                fdm["simulation/do_simple_trim"] = 1
                results.append((
                    alt,
                    fdm["fcs/throttle-cmd-norm[0]"],
                    fdm["fcs/pitch-trim-cmd-norm"],
                ))
                ctx.print(
                    f"  trim alt={alt} throttle={fdm['fcs/throttle-cmd-norm[0]']:.4f} "
                    f"elevator={fdm['fcs/pitch-trim-cmd-norm']:.4f}"
                )
            except jsbsim.TrimFailureError as e:
                ctx.print(f"  trim failed at alt={alt}: {e}")

        if not results:
            raise RuntimeError(f"[{self.name}] no trim results")

        x, throttle, elevator = zip(*results)
        return TrimTable(
            x=np.array(x),
            throttle=np.array(throttle),
            elevator=np.array(elevator),
        )

    def fly_interpolated_trim(
        self,
        ctx: TrajectoryContext,
        state: AircraftState,
        trim_table: TrimTable,
    ) -> AircraftState:
        fdm = ctx.fdm
        ctx.print(f"[{self.name}] fly interpolated trim")

        # Для первого сегмента используем IC, дальше можно также задавать IC,
        # а потом позже ты сам решишь, где оставить непрерывность полностью.
        fdm["ic/h-sl-ft"] = self.start_alt
        fdm["ic/vc-kts"] = self.speed
        fdm["ic/gamma-deg"] = self.gamma
        fdm["ic/psi-true-deg"] = state.psi
        fdm.run_ic()

        fdm["simulation/do_simple_trim"] = 1

        result = ctx.run_step()
        while result and fdm["position/h-sl-ft"] < self.end_alt:
            result = ctx.run_step()
            if not result:
                break

            current_alt = fdm["position/h-sl-ft"]
            throttle_cmd = np.interp(current_alt, trim_table.x, trim_table.throttle)
            elevator_cmd = np.interp(current_alt, trim_table.x, trim_table.elevator)

            fdm["fcs/throttle-cmd-norm"] = throttle_cmd
            fdm["fcs/pitch-trim-cmd-norm"] = elevator_cmd

            ctx.record(state)
            ctx.print(
                f"  alt={current_alt:.1f} speed={fdm['velocities/vc-kts']:.1f} "
                f"gamma={fdm['flight-path/gamma-deg']:.2f}"
            )

        return ctx.update_state_from_fdm(state)

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        ctx.set_segment(self.name)
        trim_table = self.build_trim_table(ctx, state)
        return self.fly_interpolated_trim(ctx, state, trim_table)


@dataclass
class DescentSegment(TrajectorySegment):
    start_alt: float
    end_alt: float
    alt_step: float
    gamma: float
    speed: float
    name: str = "descent"

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        results = []
        fdm = ctx.fdm

        low = min(self.start_alt, self.end_alt)
        high = max(self.start_alt, self.end_alt)

        ctx.print(f"[{self.name}] build trim table")

        for alt in range(int(low), int(high) + 1, int(self.alt_step)):
            fdm["ic/h-sl-ft"] = alt
            fdm["ic/vc-kts"] = self.speed
            fdm["ic/gamma-deg"] = self.gamma
            fdm.run_ic()

            try:
                fdm["simulation/do_simple_trim"] = 1
                results.append((
                    alt,
                    fdm["fcs/throttle-cmd-norm[0]"],
                    fdm["fcs/pitch-trim-cmd-norm"],
                ))
                ctx.print(
                    f"  trim alt={alt} throttle={fdm['fcs/throttle-cmd-norm[0]']:.4f} "
                    f"elevator={fdm['fcs/pitch-trim-cmd-norm']:.4f}"
                )
            except jsbsim.TrimFailureError as e:
                ctx.print(f"  trim failed at alt={alt}: {e}")

        if not results:
            raise RuntimeError(f"[{self.name}] no trim results")

        x, throttle, elevator = zip(*results)
        return TrimTable(
            x=np.array(x),
            throttle=np.array(throttle),
            elevator=np.array(elevator),
        )

    def fly_interpolated_trim(
        self,
        ctx: TrajectoryContext,
        state: AircraftState,
        trim_table: TrimTable,
    ) -> AircraftState:
        fdm = ctx.fdm
        ctx.print(f"[{self.name}] fly interpolated trim")

        fdm["ic/h-sl-ft"] = self.start_alt
        fdm["ic/vc-kts"] = self.speed
        fdm["ic/gamma-deg"] = self.gamma
        fdm["ic/psi-true-deg"] = state.psi
        fdm.run_ic()

        fdm["simulation/do_simple_trim"] = 1

        result = ctx.run_step()
        while result and fdm["position/h-sl-ft"] > self.end_alt:
            result = ctx.run_step()
            if not result:
                break

            current_alt = fdm["position/h-sl-ft"]
            throttle_cmd = np.interp(current_alt, trim_table.x, trim_table.throttle)
            elevator_cmd = np.interp(current_alt, trim_table.x, trim_table.elevator)

            fdm["fcs/throttle-cmd-norm"] = throttle_cmd
            fdm["fcs/pitch-trim-cmd-norm"] = elevator_cmd

            ctx.record(state)
            ctx.print(
                f"  alt={current_alt:.1f} speed={fdm['velocities/vc-kts']:.1f} "
                f"gamma={fdm['flight-path/gamma-deg']:.2f}"
            )

        return ctx.update_state_from_fdm(state)

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        ctx.set_segment(self.name)
        trim_table = self.build_trim_table(ctx, state)
        return self.fly_interpolated_trim(ctx, state, trim_table)


@dataclass
class LevelFlightSegment(TrajectorySegment):
    duration: float
    speed: float
    gamma: float = 0.0
    name: str = "level_flight"

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        fdm = ctx.fdm

        trim_alt = state.alt if state.alt > 0 else 1000.0

        fdm["ic/h-sl-ft"] = trim_alt
        fdm["ic/vc-kts"] = self.speed
        fdm["ic/gamma-deg"] = self.gamma
        fdm.run_ic()

        fdm["simulation/do_simple_trim"] = 1

        throttle = fdm["fcs/throttle-cmd-norm[0]"]
        elevator = fdm["fcs/pitch-trim-cmd-norm"]

        ctx.print(
            f"[{self.name}] trim alt={trim_alt:.1f} "
            f"throttle={throttle:.4f} elevator={elevator:.4f}"
        )

        return TrimTable(
            x=np.array([trim_alt, trim_alt + 1.0]),
            throttle=np.array([throttle, throttle]),
            elevator=np.array([elevator, elevator]),
        )

    def fly_interpolated_trim(
        self,
        ctx: TrajectoryContext,
        state: AircraftState,
        trim_table: TrimTable,
    ) -> AircraftState:
        fdm = ctx.fdm

        fdm["ic/h-sl-ft"] = state.alt if state.alt > 0 else 1000.0
        fdm["ic/vc-kts"] = self.speed
        fdm["ic/gamma-deg"] = self.gamma
        fdm["ic/psi-true-deg"] = state.psi
        fdm.run_ic()

        fdm["simulation/do_simple_trim"] = 1

        start_time = fdm.get_sim_time()
        result = ctx.run_step()

        while result and (fdm.get_sim_time() - start_time) < self.duration:
            result = ctx.run_step()
            if not result:
                break

            current_alt = fdm["position/h-sl-ft"]
            throttle_cmd = np.interp(current_alt, trim_table.x, trim_table.throttle)
            elevator_cmd = np.interp(current_alt, trim_table.x, trim_table.elevator)

            fdm["fcs/throttle-cmd-norm"] = throttle_cmd
            fdm["fcs/pitch-trim-cmd-norm"] = elevator_cmd

            ctx.record(state)
            ctx.print(
                f"  t={fdm.get_sim_time():.2f} alt={current_alt:.1f} "
                f"speed={fdm['velocities/vc-kts']:.1f} gamma={fdm['flight-path/gamma-deg']:.2f}"
            )

        return ctx.update_state_from_fdm(state)

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        ctx.set_segment(self.name)
        trim_table = self.build_trim_table(ctx, state)
        return self.fly_interpolated_trim(ctx, state, trim_table)


# =========================
# Pipeline
# =========================

@dataclass
class TrajectoryPipeline:
    ctx: TrajectoryContext
    segments: List[TrajectorySegment] = field(default_factory=list)

    def add(self, segment: TrajectorySegment) -> "TrajectoryPipeline":
        self.segments.append(segment)
        return self

    def climb(self, start_alt: float, end_alt: float, alt_step: float, gamma: float, speed: float):
        return self.add(ClimbSegment(start_alt, end_alt, alt_step, gamma, speed))

    def descent(self, start_alt: float, end_alt: float, alt_step: float, gamma: float, speed: float):
        return self.add(DescentSegment(start_alt, end_alt, alt_step, gamma, speed))

    def level(self, duration: float, speed: float, gamma: float = 0.0):
        return self.add(LevelFlightSegment(duration, speed, gamma))

    def run(self, initial_state: Optional[AircraftState] = None) -> AircraftState:
        state = initial_state or AircraftState(
            aircraft_name=self.ctx.aircraft_name,
            trajectory_id=self.ctx.trajectory_id,
        )

        self.ctx.print(f"=== pipeline start: aircraft={state.aircraft_name} ===")
        self.ctx.print(f"trajectory_id={state.trajectory_id}")

        for i, segment in enumerate(self.segments, start=1):
            self.ctx.print(f"\n--- segment {i}/{len(self.segments)}: {segment.name} ---")
            state = segment.run(self.ctx, state)
            self.ctx.print(f"state_after={state}")

        self.ctx.print("\n=== pipeline end ===")
        return state


# =========================
# Example
# =========================

if __name__ == "__main__":
    ctx = TrajectoryContext(
        aircraft_name="A4",
        csv_path="trajectories.csv",
        realtime=True,
        debug=False,
    )

    pipeline = (
        TrajectoryPipeline(ctx)
        .climb(start_alt=1000, end_alt=4000, alt_step=500, gamma=5, speed=250)
        .level(duration=10, speed=260, gamma=0.0)
        .descent(start_alt=4000, end_alt=2000, alt_step=500, gamma=-3, speed=240)
    )

    initial_state = AircraftState(
        aircraft_name="A4",
        trajectory_id=ctx.trajectory_id,
        trajectory_type="climb_level_descent",
        alt=1000,
        speed=250,
        psi=0.0,
    )

    final_state = pipeline.run(initial_state)
    print("\nfinal_state =", final_state)