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
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            return
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def write_row(self, row: dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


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
        self.initialized = False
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

    def create_trim_fdm(self) -> jsbsim.FGFDMExec:
        return self._create_fdm()

    def print(self, message: str) -> None:
        if self.debug:
            print(message)

    def set_segment(self, name: str) -> None:
        self.current_segment_name = name
        self.print(f"\n=== segment: {name} ===")

    def initialize(self, state: AircraftState) -> None:
        if self.initialized:
            return

        self.fdm["ic/h-sl-ft"] = state.alt
        self.fdm["ic/vc-kts"] = state.speed
        self.fdm["ic/gamma-deg"] = state.gamma
        self.fdm["ic/psi-true-deg"] = state.psi
        self.fdm["ic/phi-deg"] = state.phi

        self.fdm.run_ic()
        self.fdm["simulation/do_simple_trim"] = 1

        self.initialized = True
        self.initial_wall_time = time.time()

        self.print(
            f"initialized: alt={state.alt}, speed={state.speed}, "
            f"gamma={state.gamma}, psi={state.psi}"
        )

    def sync_realtime(self) -> None:
        if not self.realtime or self.initial_wall_time is None:
            return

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


class TrajectorySegment:
    name = "base"

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        raise NotImplementedError

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        raise NotImplementedError


@dataclass
class ClimbSegment(TrajectorySegment):
    end_alt: float
    alt_step: float
    gamma: float
    speed: float
    name: str = "climb"

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        fdm = ctx.create_trim_fdm()
        start_alt = int(state.alt)
        end_alt = int(self.end_alt)

        results = []
        ctx.print(f"[{self.name}] build trim table from {start_alt} to {end_alt}")

        for alt in range(start_alt, end_alt + 1, int(self.alt_step)):
            fdm["ic/h-sl-ft"] = alt
            fdm["ic/vc-kts"] = self.speed
            fdm["ic/gamma-deg"] = self.gamma
            fdm["ic/psi-true-deg"] = state.psi
            fdm.run_ic()

            try:
                fdm["simulation/do_simple_trim"] = 1
                results.append((
                    alt,
                    fdm["fcs/throttle-cmd-norm[0]"],
                    fdm["fcs/pitch-trim-cmd-norm"],
                ))
            except jsbsim.TrimFailureError as e:
                ctx.print(f"trim failed at alt={alt}: {e}")

        if not results:
            raise RuntimeError(f"[{self.name}] no trim results")

        x, throttle, elevator = zip(*results)
        return TrimTable(np.array(x), np.array(throttle), np.array(elevator))

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        ctx.set_segment(self.name)
        trim = self.build_trim_table(ctx, state)
        fdm = ctx.fdm

        while True:
            result = ctx.run_step()
            if not result:
                break

            current_alt = fdm["position/h-sl-ft"]
            if current_alt >= self.end_alt:
                break

            throttle_cmd = np.interp(current_alt, trim.x, trim.throttle)
            elevator_cmd = np.interp(current_alt, trim.x, trim.elevator)

            fdm["fcs/throttle-cmd-norm"] = throttle_cmd
            fdm["fcs/pitch-trim-cmd-norm"] = elevator_cmd

            ctx.record(state)

        return ctx.update_state_from_fdm(state)


@dataclass
class DescentSegment(TrajectorySegment):
    end_alt: float
    alt_step: float
    gamma: float
    speed: float
    name: str = "descent"

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        fdm = ctx.create_trim_fdm()
        low = int(min(state.alt, self.end_alt))
        high = int(max(state.alt, self.end_alt))

        results = []
        ctx.print(f"[{self.name}] build trim table from {high} to {low}")

        for alt in range(low, high + 1, int(self.alt_step)):
            fdm["ic/h-sl-ft"] = alt
            fdm["ic/vc-kts"] = self.speed
            fdm["ic/gamma-deg"] = self.gamma
            fdm["ic/psi-true-deg"] = state.psi
            fdm.run_ic()

            try:
                fdm["simulation/do_simple_trim"] = 1
                results.append((
                    alt,
                    fdm["fcs/throttle-cmd-norm[0]"],
                    fdm["fcs/pitch-trim-cmd-norm"],
                ))
            except jsbsim.TrimFailureError as e:
                ctx.print(f"trim failed at alt={alt}: {e}")

        if not results:
            raise RuntimeError(f"[{self.name}] no trim results")

        x, throttle, elevator = zip(*results)
        return TrimTable(np.array(x), np.array(throttle), np.array(elevator))

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        ctx.set_segment(self.name)
        trim = self.build_trim_table(ctx, state)
        fdm = ctx.fdm

        while True:
            result = ctx.run_step()
            if not result:
                break

            current_alt = fdm["position/h-sl-ft"]
            if current_alt <= self.end_alt:
                break

            throttle_cmd = np.interp(current_alt, trim.x, trim.throttle)
            elevator_cmd = np.interp(current_alt, trim.x, trim.elevator)

            fdm["fcs/throttle-cmd-norm"] = throttle_cmd
            fdm["fcs/pitch-trim-cmd-norm"] = elevator_cmd

            ctx.record(state)

        return ctx.update_state_from_fdm(state)


@dataclass
class LevelFlightSegment(TrajectorySegment):
    duration: float
    speed: float
    gamma: float = 0.0
    name: str = "level_flight"

    def build_trim_table(self, ctx: TrajectoryContext, state: AircraftState) -> TrimTable:
        fdm = ctx.create_trim_fdm()
        trim_alt = float(state.alt)

        fdm["ic/h-sl-ft"] = trim_alt
        fdm["ic/vc-kts"] = self.speed
        fdm["ic/gamma-deg"] = self.gamma
        fdm["ic/psi-true-deg"] = state.psi
        fdm.run_ic()

        fdm["simulation/do_simple_trim"] = 1

        throttle = fdm["fcs/throttle-cmd-norm[0]"]
        elevator = fdm["fcs/pitch-trim-cmd-norm"]

        return TrimTable(
            np.array([trim_alt, trim_alt + 1.0]),
            np.array([throttle, throttle]),
            np.array([elevator, elevator]),
        )

    def run(self, ctx: TrajectoryContext, state: AircraftState) -> AircraftState:
        ctx.set_segment(self.name)
        trim = self.build_trim_table(ctx, state)
        fdm = ctx.fdm

        start_time = fdm.get_sim_time()

        while True:
            result = ctx.run_step()
            if not result:
                break

            if (fdm.get_sim_time() - start_time) >= self.duration:
                break

            current_alt = fdm["position/h-sl-ft"]
            throttle_cmd = np.interp(current_alt, trim.x, trim.throttle)
            elevator_cmd = np.interp(current_alt, trim.x, trim.elevator)

            fdm["fcs/throttle-cmd-norm"] = throttle_cmd
            fdm["fcs/pitch-trim-cmd-norm"] = elevator_cmd

            ctx.record(state)

        return ctx.update_state_from_fdm(state)


@dataclass
class TrajectoryPipeline:
    ctx: TrajectoryContext
    segments: List[TrajectorySegment] = field(default_factory=list)

    def add(self, segment: TrajectorySegment) -> "TrajectoryPipeline":
        self.segments.append(segment)
        return self

    def climb(self, end_alt: float, alt_step: float, gamma: float, speed: float):
        return self.add(ClimbSegment(end_alt, alt_step, gamma, speed))

    def descent(self, end_alt: float, alt_step: float, gamma: float, speed: float):
        return self.add(DescentSegment(end_alt, alt_step, gamma, speed))

    def level(self, duration: float, speed: float, gamma: float = 0.0):
        return self.add(LevelFlightSegment(duration, speed, gamma))

    def run(self, initial_state: AircraftState) -> AircraftState:
        self.ctx.initialize(initial_state)

        state = initial_state
        self.ctx.print(f"=== pipeline start: {state.trajectory_id} ===")

        for segment in self.segments:
            state = segment.run(self.ctx, state)
            self.ctx.print(
                f"after {segment.name}: alt={state.alt:.1f}, speed={state.speed:.1f}, "
                f"gamma={state.gamma:.2f}, psi={state.psi:.2f}"
            )

        self.ctx.print("=== pipeline end ===")
        return state


if __name__ == "__main__":
    ctx = TrajectoryContext(
        aircraft_name="A4",
        csv_path="trajectories.csv",
        realtime=False,
        debug=True,
    )

    pipeline = (
        TrajectoryPipeline(ctx)
        .climb(end_alt=4000, alt_step=500, gamma=5, speed=300)
        .level(duration=10, speed=260, gamma=0.0)
        .descent(end_alt=2000, alt_step=500, gamma=-3, speed=240)
    )

    initial_state = AircraftState(
        aircraft_name="A4",
        trajectory_id=ctx.trajectory_id,
        trajectory_type="climb_level_descent",
        alt=1000,
        speed=240,
        gamma=5.0,
        psi=0.0,
        phi=0.0,
    )

    final_state = pipeline.run(initial_state)
    print(final_state)