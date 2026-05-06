import jsbsim
import matplotlib.pyplot as plt
import numpy as np
import math
import time
import random
import argparse
from icgen import *

parser = argparse.ArgumentParser()
parser.add_argument("--realtime", default=False, action="store_true",
                    help="specifies to run in real world time")
parser.add_argument("--end", type=float, default=1E99, metavar="<time (double)>",
                    help="specifies the sim end time")
parser.add_argument("--count", type=int, default=3,
                    help="specifies the count of trajectories")
parser.add_argument("--plot", type=bool, default=False,
                    help="turn on plots")

args = parser.parse_args()

AIRCRAFT_NAME = "A4"


def create_fdm():
    fdm = jsbsim.FGFDMExec(None)
    if not fdm.load_model(AIRCRAFT_NAME):
        raise RuntimeError(f"Failed to load aircraft model: {AIRCRAFT_NAME}")

    fdm['propulsion/set-running'] = -1
    fdm['aero/alpha-max-rad'] = math.radians(12)
    fdm['aero/alpha-min-rad'] = math.radians(-4.0)

    if args.realtime:
        fdm.set_output_directive("data_output/flightgear.xml")
        fdm['aero/blue'] = 1

    return fdm


jsbsim.FGJSBBase().debug_lvl = 0


def interpolate_trim(speed: float, min_alt: float, max_alt: float,
                     alt_step: float, gamma: float, fdm):
    results = []

    for alt in range(int(min_alt), int(max_alt) + 1, int(alt_step)):
        fdm['ic/h-sl-ft'] = alt
        fdm['ic/vc-kts'] = speed
        fdm['ic/gamma-deg'] = gamma

        fdm.run_ic()

        try:
            fdm['simulation/do_simple_trim'] = 1
            results.append((
                alt,
                fdm['fcs/throttle-cmd-norm[0]'],
                fdm['fcs/pitch-trim-cmd-norm']
            ))
        except jsbsim.TrimFailureError as e:
            print(f"Trim failed at alt={alt}, gamma={gamma}: {e}")

    if not results:
        raise RuntimeError(
            f"No trim results collected for speed={speed}, gamma={gamma}, "
            f"alt range=[{min_alt}, {max_alt}]"
        )

    alt, throttle, elevator = zip(*results)
    return np.array(alt), np.array(throttle), np.array(elevator)


def latlon_to_local_meters(lat_deg, lon_deg):
    lat_deg = np.asarray(lat_deg)
    lon_deg = np.asarray(lon_deg)

    lat0 = lat_deg[0]
    lon0 = lon_deg[0]

    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    lat0_rad = math.radians(lat0)
    lon0_rad = math.radians(lon0)

    earth_radius = 6371000.0
    x = (lon_rad - lon0_rad) * math.cos(lat0_rad) * earth_radius
    y = (lat_rad - lat0_rad) * earth_radius
    return x, y


def record_state(fdm, out):
    out.append((
        fdm['position/h-sl-ft'],
        fdm['velocities/vc-kts'],
        fdm['flight-path/gamma-deg'],
        fdm['attitude/psi-deg'],
        fdm['position/lat-gc-deg'],
        fdm['position/long-gc-deg'],
        fdm.get_sim_time(),
    ))


def advance_sim(fdm, realtime, frame_duration, initial_seconds):
    if not realtime:
        return 1

    while True:
        wall_elapsed = time.time() - initial_seconds
        sim_time = fdm.get_sim_time()
        lag = wall_elapsed - sim_time

        # симуляция отстает или почти синхронна -> можно делать шаг
        if lag >= 0.0:
            steps = max(1, int(lag / frame_duration) + 1)
            return steps

        # симуляция убежала вперед -> подождать
        time.sleep(min(-lag, frame_duration))


def fly_dive_with_recovery(
    speed,
    gamma_dive,
    start_alt,
    recovery_alt,
    level_time,
    dive_alt,
    dive_throttle,
    dive_elevator,
    level_alt,
    level_throttle,
    level_elevator,
    fdm,
):
    fdm['ic/h-sl-ft'] = start_alt
    fdm['ic/vc-kts'] = speed
    fdm['ic/gamma-deg'] = gamma_dive

    fdm.run_ic()
    fdm['simulation/do_simple_trim'] = 1

    results = []

    frame_duration = fdm.get_delta_t()
    initial_seconds = time.time()
    result = fdm.run()

    print(f"Initial altitude: {fdm['ic/h-sl-ft']}")
    print(f"Recovery altitude: {recovery_alt}")

    # Фаза 1: пикирование до recovery_alt
    while result and fdm['position/h-sl-ft'] > recovery_alt and fdm.get_sim_time() <= args.end:
        steps = advance_sim(fdm, args.realtime, frame_duration, initial_seconds)

        for _ in range(steps):
            result = fdm.run()
            if not result or fdm.get_sim_time() > args.end:
                break

            current_alt = fdm['position/h-sl-ft']

            throttle_cmd = np.interp(current_alt, dive_alt, dive_throttle)
            elevator_cmd = np.interp(current_alt, dive_alt, dive_elevator)

            fdm['fcs/throttle-cmd-norm'] = throttle_cmd
            fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

            record_state(fdm, results)

            if current_alt <= recovery_alt:
                break

    if not results:
        raise RuntimeError(
            f"No dive samples collected: "
            f"result={result}, pos_h={fdm['position/h-sl-ft']}, "
            f"recovery_alt={recovery_alt}, sim_time={fdm.get_sim_time()}"
        )

    # Фаза 2: переход в горизонт и горизонтальный полет
    level_start_time = fdm.get_sim_time()

    while result and (fdm.get_sim_time() - level_start_time) < level_time and fdm.get_sim_time() <= args.end:
        steps = advance_sim(fdm, args.realtime, frame_duration, initial_seconds)

        for _ in range(steps):
            result = fdm.run()
            if not result or fdm.get_sim_time() > args.end:
                break

            current_alt = fdm['position/h-sl-ft']

            throttle_cmd = np.interp(current_alt, level_alt, level_throttle)
            elevator_cmd = np.interp(current_alt, level_alt, level_elevator)

            fdm['fcs/throttle-cmd-norm'] = throttle_cmd
            fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

            record_state(fdm, results)

    alt_out, speeds, gammas, psis, lats, longs, sim_times = zip(*results)
    return (
        np.array(alt_out),
        np.array(speeds),
        np.array(gammas),
        np.array(psis),
        np.array(lats),
        np.array(longs),
        np.array(sim_times),
    )


def random_dive_init(cruise_v):
    speed_delta = 30
    speed = random.randint(cruise_v - speed_delta, cruise_v + speed_delta)

    start_alt = random.randint(8000, 20000)
    recovery_alt = random.randint(1500, start_alt - 2500)

    alt_step = 500
    gamma_dive = -random.randint(5, 15)
    level_time = random.uniform(3.0, 8.0)

    return speed, start_alt, recovery_alt, alt_step, gamma_dive, level_time


def generate_trajectory(speed, start_alt, recovery_alt, alt_step, gamma_dive, level_time):
    fdm = create_fdm()
    load_ic_from_json(fdm, "ic.json")

    trim_min_alt = recovery_alt
    trim_max_alt = start_alt

    # Trim для пикирования
    dive_alt, dive_throttle, dive_elevator = interpolate_trim(
        speed=speed,
        min_alt=trim_min_alt,
        max_alt=trim_max_alt,
        alt_step=alt_step,
        gamma=gamma_dive,
        fdm=fdm,
    )

    # Trim для горизонтального полета
    level_alt, level_throttle, level_elevator = interpolate_trim(
        speed=speed,
        min_alt=trim_min_alt,
        max_alt=trim_max_alt,
        alt_step=alt_step,
        gamma=0,
        fdm=fdm,
    )

    return fly_dive_with_recovery(
        speed=speed,
        gamma_dive=gamma_dive,
        start_alt=start_alt,
        recovery_alt=recovery_alt,
        level_time=level_time,
        dive_alt=dive_alt,
        dive_throttle=dive_throttle,
        dive_elevator=dive_elevator,
        level_alt=level_alt,
        level_throttle=level_throttle,
        level_elevator=level_elevator,
        fdm=fdm,
    )


def plot_trajectory(index, speed, start_alt, recovery_alt, gamma_dive, level_time,
                    alts, speeds, gammas, psis, lats, longs, sim_times):
    x, y = latlon_to_local_meters(lats, longs)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Dive trajectory {index} | speed={speed} kt | start_alt={start_alt} ft | "
        f"recovery_alt={recovery_alt} ft | gamma_dive={gamma_dive} deg | "
        f"level_time={level_time:.1f} s"
    )

    ax1 = axes[0, 0]
    ax1.plot(alts, speeds)
    ax1.set_ylabel('KCAS (kt)')
    ax1.set_xlabel('Altitude (ft)')
    ax1.set_title('Speed vs Altitude')

    ax2 = axes[0, 1]
    ax2.plot(alts, gammas)
    ax2.set_ylabel('Gamma (deg)')
    ax2.set_xlabel('Altitude (ft)')
    ax2.set_title('Flight Path Angle vs Altitude')

    ax3 = axes[1, 0]
    ax3.plot(sim_times, alts)
    ax3.set_ylabel('Altitude (ft)')
    ax3.set_xlabel('Sim time (s)')
    ax3.set_title('Altitude vs Time')

    ax4 = axes[1, 1]
    ax4.plot(sim_times, psis)
    ax4.set_ylabel('Psi (deg)')
    ax4.set_xlabel('Sim time (s)')
    ax4.set_title('Heading vs Time')

    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(x, y, '-', linewidth=2, label='Trajectory')
    ax.scatter(x[0], y[0], marker='o', s=60, label='Start')
    ax.scatter(x[-1], y[-1], marker='x', s=60, label='End')
    ax.set_title(f"Ground Track {index}")
    ax.set_xlabel("X east (m)")
    ax.set_ylabel("Y north (m)")
    ax.axis("equal")
    ax.legend()
    plt.show()


def generate_trajectories(count: int):
    if count <= 0:
        return

    cruise_speed = 300
    bad_trajectories = 0

    for i in range(count):
        speed, start_alt, recovery_alt, alt_step, gamma_dive, level_time = random_dive_init(cruise_speed)

        try:
            alts, speeds, gammas, psis, lats, longs, sim_times = generate_trajectory(
                speed=speed,
                start_alt=start_alt,
                recovery_alt=recovery_alt,
                alt_step=alt_step,
                gamma_dive=gamma_dive,
                level_time=level_time,
            )
            
            if args.plot:
                plot_trajectory(
                    index=i,
                    speed=speed,
                    start_alt=start_alt,
                    recovery_alt=recovery_alt,
                    gamma_dive=gamma_dive,
                    level_time=level_time,
                    alts=alts,
                    speeds=speeds,
                    gammas=gammas,
                    psis=psis,
                    lats=lats,
                    longs=longs,
                    sim_times=sim_times,
                )

        except Exception as e:
            print(f'Failed to generate dive trajectory {i}: {e}')
            print(
                f'start_alt: {start_alt}, recovery_alt: {recovery_alt}, '
                f'gamma_dive: {gamma_dive}, level_time: {level_time}'
            )
            bad_trajectories += 1

    print(f'Count of bad trajectories: {bad_trajectories}')


if __name__ == "__main__":
    generate_trajectories(args.count)