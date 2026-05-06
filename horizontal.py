import jsbsim
import matplotlib.pyplot as plt
import numpy as np
import math
import argparse
import time
import random
import csv
import os
import uuid
from icgen import *

parser = argparse.ArgumentParser()
parser.add_argument("--realtime", default=False, action="store_true",
                    help="specifies to run in real world time")
parser.add_argument("--end", type=int, required=True, metavar="<time (int)>",
                    help="specifies the sim end time")
parser.add_argument("--count", type=int, default=3,
                    help="specifies the count of trajectories")
parser.add_argument("--plot", action="store_true",
                    help="turn on plots")
parser.add_argument("--csv", default="trajectories.csv",
                    help="path to output csv file")
# parser.add_argument("--dt", type=float, default=1,
#                     help="specifies the dt parameter")

args = parser.parse_args()

AIRCRAFT_NAME = "A4"

jsbsim.FGJSBBase().debug_lvl = 0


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


def sync_realtime(fdm, initial_seconds):
    while fdm.get_sim_time() > (time.time() - initial_seconds):
        time.sleep(0.001)


def build_trim_table(speed, alt, gamma, timestep):
    """
    Оставляю ту же идею, что у тебя была:
    несколько одинаковых trim-замеров на фиксированной высоте.
    Это не очень нужно для горизонта, но сохраняет общий стиль.
    """
    fdm = create_fdm()
    # fdm.set_dt(args.dt)
    results = []

    for _ in range(0, args.end, timestep):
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
        except jsbsim.TrimFailureError:
            pass

    if not results:
        raise RuntimeError(
            f"No trim results collected for speed={speed}, alt={alt}, gamma={gamma}"
        )

    alt_out, throttle, elevator = zip(*results)
    return np.array(alt_out), np.array(throttle), np.array(elevator)


def random_init():
    speed = random.randint(220, 320)        # KCAS
    alt = random.randint(1000, 15000)       # ft
    gamma = random.uniform(-0.5, 0.5)       # почти горизонтальный полет
    psi = random.randint(0, 359)            # курс
    return speed, alt, gamma, psi


def fly_interpolated_trim(speed, gamma, start_alt, start_psi, alt, throttle, elevator, fdm):
    fdm['ic/h-sl-ft'] = start_alt
    fdm['ic/vc-kts'] = speed
    fdm['ic/gamma-deg'] = gamma
    fdm['ic/psi-true-deg'] = start_psi

    fdm.run_ic()
    fdm['simulation/do_simple_trim'] = 1

    trajectory_id = create_trajectory_id()
    trajectory_type = "level_flight"

    rows = []
    results = []

    initial_seconds = time.time()
    result = fdm.run()

    while result and fdm.get_sim_time() <= args.end:
        if args.realtime:
            sync_realtime(fdm, initial_seconds)

        result = fdm.run()
        if not result:
            break

        throttle_cmd = np.interp(fdm['position/h-sl-ft'], alt, throttle)
        elevator_cmd = np.interp(fdm['position/h-sl-ft'], alt, elevator)

        fdm['fcs/throttle-cmd-norm'] = throttle_cmd
        fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

        results.append((
            fdm['position/h-sl-ft'],
            fdm['velocities/vc-kts'],
            fdm['flight-path/gamma-deg'],
            fdm['attitude/psi-deg'],
            fdm['position/lat-gc-deg'],
            fdm['position/long-gc-deg'],
        ))

        rows.append(
            collect_state_row(
                fdm=fdm,
                trajectory_id=trajectory_id,
                aircraft_name='A4',
                trajectory_type=trajectory_type,
            )
        )

    if not results:
        raise RuntimeError(
            f"No horizontal flight samples collected: "
            f"result={result}, alt={fdm['position/h-sl-ft']}, sim_time={fdm.get_sim_time()}"
        )

    append_rows_to_csv(args.csv, CSV_FIELDS, rows)

    alt_out, speeds, gammas, psis, lats, longs = zip(*results)
    return trajectory_id, np.array(alt_out), np.array(speeds), np.array(gammas), np.array(psis), np.array(lats), np.array(longs)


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


def plot_trajectory(index, trajectory_id, alts, speeds, gammas, psis, lats, longs):
    x, y = latlon_to_local_meters(lats, longs)

    fig, (axSpeed, axGamma) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Horizontal trajectory {index} | id={trajectory_id}")

    axSpeed.plot(alts, speeds)
    axGamma.plot(alts, gammas)

    axSpeed.set_ylabel('KCAS (kt)')
    axSpeed.set_xlabel('Altitude (ft)')
    axSpeed.set_title('Speed vs Altitude')

    axGamma.set_ylabel('Gamma (deg)')
    axGamma.set_xlabel('Altitude (ft)')
    axGamma.set_title('Gamma vs Altitude')

    plt.tight_layout()
    plt.show()

    fig, (axPsi, axTrack) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Heading / Ground Track {index} | id={trajectory_id}")

    axPsi.plot(psis)
    axPsi.set_ylabel('Psi (deg)')
    axPsi.set_xlabel('Sample')
    axPsi.set_title('Heading')

    axTrack.plot(x, y, '-', linewidth=2)
    axTrack.scatter(x[0], y[0], marker='o', s=50, label='Start')
    axTrack.scatter(x[-1], y[-1], marker='x', s=50, label='End')
    axTrack.set_xlabel('X east (m)')
    axTrack.set_ylabel('Y north (m)')
    axTrack.set_title('Ground Track')
    axTrack.axis("equal")
    axTrack.legend()

    plt.tight_layout()
    plt.show()


def generate_trajectory(init_coords):
    fdm = create_fdm()
    load_ic_from_json(fdm, "ic.json")
    fdm['ic/lat-gc-deg'], fdm['ic/long-gc-deg'] = init_coords
    speed, start_alt, gamma, start_psi = random_init()
    timestep = 30

    alt, throttle, elevator = build_trim_table(
        speed=speed,
        alt=start_alt,
        gamma=gamma,
        timestep=timestep
    )

    trajectory_id, alts, speeds, gammas, psis, lats, longs = fly_interpolated_trim(
        speed=speed,
        gamma=gamma,
        start_alt=start_alt,
        start_psi=start_psi,
        alt=alt,
        throttle=throttle,
        elevator=elevator,
        fdm=fdm
    )

    return {
        "trajectory_id": trajectory_id,
        "speed": speed,
        "start_alt": start_alt,
        "gamma": gamma,
        "start_psi": start_psi,
        "alts": alts,
        "speeds": speeds,
        "gammas": gammas,
        "psis": psis,
        "lats": lats,
        "longs": longs,
    }


def generate_trajectories(count: int, coord_center: tuple=(0,0), radius_km: int=500):
    if count <= 0:
        return

    bad_trajectories = 0
    init_coords = generate_random_coordinates(coord_center[0], coord_center[1], radius_km)
    for i in range(count):
        try:
            traj = generate_trajectory(init_coords)

            print(
                f"[{i}] OK | id={traj['trajectory_id']} | "
                f"speed={traj['speed']} kt | alt={traj['start_alt']} ft | "
                f"gamma={traj['gamma']:.3f} deg | psi={traj['start_psi']} deg"
            )

            if args.plot:
                plot_trajectory(
                    index=i,
                    trajectory_id=traj["trajectory_id"],
                    alts=traj["alts"],
                    speeds=traj["speeds"],
                    gammas=traj["gammas"],
                    psis=traj["psis"],
                    lats=traj["lats"],
                    longs=traj["longs"],
                )

        except Exception as e:
            print(f"Failed to generate horizontal trajectory {i}: {e}")
            bad_trajectories += 1

    print(f"Count of bad trajectories: {bad_trajectories}")
    print(f"CSV saved to: {args.csv}")


if __name__ == "__main__":
    generate_trajectories(args.count, (55.15905791744397, 61.36492856044555), 500)