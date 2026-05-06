import jsbsim
import matplotlib.pyplot as plt
import numpy as np
import math
import argparse
import time
import random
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
# parser.add_argument("--dt", type=float, default=0.01,
#                     help="specifies the dt parameter")

args = parser.parse_args()

AIRCRAFT_NAME = "A4"

# Avoid flooding the console with log messages
jsbsim.FGJSBBase().debug_lvl = 0


def create_fdm():
    fdm = jsbsim.FGFDMExec(None)
    if not fdm.load_model(AIRCRAFT_NAME):
        raise RuntimeError(f"Failed to load aircraft model: {AIRCRAFT_NAME}")

    if args.realtime:
        fdm.set_output_directive("data_output/flightgear.xml")
        fdm['aero/blue'] = 1

    # Set engines running
    fdm['propulsion/set-running'] = -1

    # Set alpha range for trim solutions
    fdm['aero/alpha-max-rad'] = math.radians(12)
    fdm['aero/alpha-min-rad'] = math.radians(-4.0)

    return fdm


def latlon_to_local_meters(lat_deg, lon_deg):
    lat0 = lat_deg[0]
    lon0 = lon_deg[0]

    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    lat0_rad = math.radians(lat0)
    lon0_rad = math.radians(lon0)

    R = 6371000.0  # Earth radius in meters

    x = (lon_rad - lon0_rad) * math.cos(lat0_rad) * R
    y = (lat_rad - lat0_rad) * R

    return x, y

def angle_diff_deg(a, b):
    return (a - b + 180) % 360 - 180


def build_turn_trim_table(fdm, speed, alt, gamma, start_roll, end_roll, step_roll):
    results = []

    for roll in range(start_roll, end_roll + 1, step_roll):
        fdm['ic/h-sl-ft'] = alt
        fdm['ic/vc-kts'] = speed
        fdm['ic/gamma-deg'] = gamma
        fdm['ic/phi-deg'] = roll

        fdm.run_ic()

        try:
            fdm['simulation/do_simple_trim'] = 1
            results.append((
                roll,
                fdm['fcs/throttle-cmd-norm[0]'],
                fdm['fcs/aileron-cmd-norm'],
                fdm['fcs/pitch-trim-cmd-norm']
            ))
        except jsbsim.TrimFailureError:
            pass

    if not results:
        raise RuntimeError("No trim solutions found for turn table")

    phis, throttles, ailerons, elevators = zip(*results)
    return np.array(phis), np.array(throttles), np.array(ailerons), np.array(elevators)


def fly_interpolated_turn(
    fdm,
    speed,
    gamma,
    alt,
    phi_table,
    throttle_table,
    aileron_table,
    elevator_table,
    target_roll=30,
    initial_heading=1,
    pre_straight_time=3.0,
    post_straight_time=5.0,
):
    # Set the initial conditions
    fdm['ic/h-sl-ft'] = alt
    fdm['ic/vc-kts'] = speed
    fdm['ic/gamma-deg'] = gamma
    fdm['ic/psi-true-deg'] = initial_heading
    fdm['ic/phi-deg'] = 0

    # Initialize the aircraft with initial conditions
    fdm.run_ic()
    
    trajectory_id = create_trajectory_id()
    trajectory_type = "turn" 
    rows = []

    interp_turn_results = []

    frame_duration = fdm.get_delta_t()
    current_seconds = initial_seconds = time.time()

    # start from trimmed straight flight
    result = fdm.run()
    fdm['simulation/do_simple_trim'] = 1

    # 1. short straight segment before turn
    t0 = fdm.get_sim_time()
    while result and (fdm.get_sim_time() - t0) <= pre_straight_time and fdm.get_sim_time() <= args.end:
        if args.realtime:
            current_seconds = time.time()
            actual_elapsed_time = current_seconds - initial_seconds
            sim_lag_time = actual_elapsed_time - fdm.get_sim_time()

            for _ in range(int(sim_lag_time / frame_duration)):
                result = fdm.run()
                current_seconds = time.time()
                interp_turn_results.append((
                    fdm['attitude/phi-deg'],
                    fdm['velocities/vc-kts'],
                    fdm['position/lat-gc-deg'],
                    fdm['position/long-gc-deg'],
                    fdm['attitude/psi-deg'],
                ))
        else:
            result = fdm.run()
            interp_turn_results.append((
                fdm['attitude/phi-deg'],
                fdm['velocities/vc-kts'],
                fdm['position/lat-gc-deg'],
                fdm['position/long-gc-deg'],
                fdm['attitude/psi-deg'],
            ))
            rows.append(
                collect_state_row(
                    fdm=fdm,
                    trajectory_id=trajectory_id,
                    aircraft_name=AIRCRAFT_NAME,
                    trajectory_type=trajectory_type,
                )
            )

    # 2. turn until heading changes by 90 deg
    initial_psi = fdm['attitude/psi-deg']
    result = fdm.run()

    roll_in_time = random.randint(2, 10)
    start_time = fdm.get_sim_time()
    while result and abs(angle_diff_deg(fdm['attitude/psi-deg'], initial_psi)) < random.randint(30, 359) and fdm.get_sim_time() <= args.end:
        if args.realtime:
            current_seconds = time.time()
            actual_elapsed_time = current_seconds - initial_seconds
            sim_lag_time = actual_elapsed_time - fdm.get_sim_time()

            for _ in range(int(sim_lag_time / frame_duration)):
                result = fdm.run()
                current_seconds = time.time()

                elapsed = fdm.get_sim_time() - start_time
                progress = min(1.0, elapsed / roll_in_time)
                command_roll = target_roll * progress
                command_roll = target_roll

                throttle_cmd = np.interp(command_roll, phi_table, throttle_table)
                aileron_cmd = np.interp(command_roll, phi_table, aileron_table)
                elevator_cmd = np.interp(command_roll, phi_table, elevator_table)

                fdm['fcs/throttle-cmd-norm[0]'] = throttle_cmd
                fdm['fcs/aileron-cmd-norm'] = aileron_cmd
                fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

                interp_turn_results.append((
                    fdm['attitude/phi-deg'],
                    fdm['velocities/vc-kts'],
                    fdm['position/lat-gc-deg'],
                    fdm['position/long-gc-deg'],
                    fdm['attitude/psi-deg'],
                ))
        else:
            result = fdm.run()

            throttle_cmd = np.interp(target_roll, phi_table, throttle_table)
            aileron_cmd = np.interp(target_roll, phi_table, aileron_table)
            elevator_cmd = np.interp(target_roll, phi_table, elevator_table)

            fdm['fcs/throttle-cmd-norm[0]'] = throttle_cmd
            fdm['fcs/aileron-cmd-norm'] = aileron_cmd
            fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

            interp_turn_results.append((
                fdm['attitude/phi-deg'],
                fdm['velocities/vc-kts'],
                fdm['position/lat-gc-deg'],
                fdm['position/long-gc-deg'],
                fdm['attitude/psi-deg'],
            ))
            rows.append(
                collect_state_row(
                    fdm=fdm,
                    trajectory_id=trajectory_id,
                    aircraft_name=AIRCRAFT_NAME,
                    trajectory_type=trajectory_type,
                )
            )

    # 3.  
    roll_out_time = random.randint(2, 10)
    rollout_start_time = fdm.get_sim_time()  
    result = fdm.run()
    while result and abs(fdm['attitude/phi-deg']) > 0.1 and fdm.get_sim_time() <= args.end:
        if args.realtime:
            current_seconds = time.time()
            actual_elapsed_time = current_seconds - initial_seconds
            sim_lag_time = actual_elapsed_time - fdm.get_sim_time()

            for _ in range(int(sim_lag_time / frame_duration)):
                result = fdm.run()
                current_seconds = time.time()


                elapsed = fdm.get_sim_time() - rollout_start_time
                progress = min(1.0, elapsed / roll_out_time)

                command_roll = target_roll * (1.0 - progress)
                command_roll = 0

                throttle_cmd = np.interp(command_roll, phi_table, throttle_table)
                aileron_cmd = np.interp(command_roll, phi_table, aileron_table)
                elevator_cmd = np.interp(command_roll, phi_table, elevator_table)
                
                throttle_cmd = np.interp(0, phi_table, throttle_table)
                aileron_cmd = np.interp(0, phi_table, aileron_table)
                elevator_cmd = np.interp(0, phi_table, elevator_table)

                fdm['fcs/throttle-cmd-norm[0]'] = throttle_cmd
                fdm['fcs/aileron-cmd-norm'] = aileron_cmd
                fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

                interp_turn_results.append((
                    fdm['attitude/phi-deg'],
                    fdm['velocities/vc-kts'],
                    fdm['position/lat-gc-deg'],
                    fdm['position/long-gc-deg'],
                    fdm['attitude/psi-deg'],
                ))
        else:
            result = fdm.run()

            throttle_cmd = np.interp(0, phi_table, throttle_table)
            aileron_cmd = np.interp(0, phi_table, aileron_table)
            elevator_cmd = np.interp(0, phi_table, elevator_table)

            fdm['fcs/throttle-cmd-norm[0]'] = throttle_cmd
            fdm['fcs/aileron-cmd-norm'] = aileron_cmd
            fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

            interp_turn_results.append((
                fdm['attitude/phi-deg'],
                fdm['velocities/vc-kts'],
                fdm['position/lat-gc-deg'],
                fdm['position/long-gc-deg'],
                fdm['attitude/psi-deg'],
            ))
            rows.append(
                collect_state_row(
                    fdm=fdm,
                    trajectory_id=trajectory_id,
                    aircraft_name=AIRCRAFT_NAME,
                    trajectory_type=trajectory_type,
                )
            )

    # 4. short straight segment after turn
    t1 = fdm.get_sim_time()
    result = fdm.run()
    # fdm['simulation/do_simple_trim'] = 1

    while result and (fdm.get_sim_time() - t1) <= post_straight_time and fdm.get_sim_time() <= args.end:
        if args.realtime:
            current_seconds = time.time()
            actual_elapsed_time = current_seconds - initial_seconds
            sim_lag_time = actual_elapsed_time - fdm.get_sim_time()

            for _ in range(int(sim_lag_time / frame_duration)):
                result = fdm.run()
                current_seconds = time.time()
                interp_turn_results.append((
                    fdm['attitude/phi-deg'],
                    fdm['velocities/vc-kts'],
                    fdm['position/lat-gc-deg'],
                    fdm['position/long-gc-deg'],
                    fdm['attitude/psi-deg'],
                ))
        else:
            result = fdm.run()
            interp_turn_results.append((
                fdm['attitude/phi-deg'],
                fdm['velocities/vc-kts'],
                fdm['position/lat-gc-deg'],
                fdm['position/long-gc-deg'],
                fdm['attitude/psi-deg'],
            ))
            rows.append(
                collect_state_row(
                    fdm=fdm,
                    trajectory_id=trajectory_id,
                    aircraft_name=AIRCRAFT_NAME,
                    trajectory_type=trajectory_type,
                )
            )
    
    append_rows_to_csv("trajectories.csv", CSV_FIELDS, rows)

    if not interp_turn_results:
        raise RuntimeError("No turn samples collected")

    phis, speeds, lats, longs, psis = zip(*interp_turn_results)
    return np.array(phis), np.array(speeds), np.array(lats), np.array(longs), np.array(psis)


def random_init():
    speed = random.randint(220, 320)          # KCAS
    alt = random.randint(1500, 12000)         # ft
    gamma = random.randint(-2, 5)             # deg
    max_abs_roll = random.randint(15, 45)
    turn_direction = random.choice([-1, 1])  # -1 = влево, 1 = вправо
    target_roll = turn_direction * max_abs_roll
    initial_heading = random.randint(0, 359)  # deg

    return {
        "speed": speed,
        "alt": alt,
        "gamma": gamma,
        "target_roll": target_roll,
        "initial_heading": initial_heading,
        "start_roll": -max(40, max_abs_roll + 10),
        "end_roll": max(40, max_abs_roll + 10),
        "step_roll": 2,
    }


def generate_trajectory(params, init_coords):
    fdm = create_fdm()
    load_ic_from_json(fdm, "ic.json")
    fdm['ic/lat-gc-deg'], fdm['ic/long-gc-deg'] = init_coords
    # fdm.set_dt(args.dt)

    phi_table, throttle_table, aileron_table, elevator_table = build_turn_trim_table(
        fdm=fdm,
        speed=params["speed"],
        alt=params["alt"],
        gamma=params["gamma"],
        start_roll=params["start_roll"],
        end_roll=params["end_roll"],
        step_roll=params["step_roll"],
    )

    phis, speeds, lats, longs, psis = fly_interpolated_turn(
        fdm=fdm,
        speed=params["speed"],
        gamma=params["gamma"],
        alt=params["alt"],
        phi_table=phi_table,
        throttle_table=throttle_table,
        aileron_table=aileron_table,
        elevator_table=elevator_table,
        target_roll=params["target_roll"],
        initial_heading=params["initial_heading"],
    )

    return {
        "params": params,
        "phi_table": phi_table,
        "throttle_table": throttle_table,
        "aileron_table": aileron_table,
        "elevator_table": elevator_table,
        "phis": phis,
        "speeds": speeds,
        "lats": lats,
        "longs": longs,
        "psis": psis,
    }


def plot_trim_table(phi_table, throttle_table, aileron_table, elevator_table, title_suffix=""):
    fig, (ax_thrust, ax_roll, ax_elevator) = plt.subplots(1, 3, figsize=(16, 6))

    graph_data = [
        ('Thrust', ax_thrust, throttle_table),
        ('Roll', ax_roll, aileron_table),
        ('Elevation', ax_elevator, elevator_table),
    ]

    for title, ax, data in graph_data:
        ax.plot(phi_table, data, marker='o')
        ax.set_xlabel('Phi (deg)')
        ax.set_ylabel(f'{title} (cmd-norm)')
        ax.set_title(f'{title} {title_suffix}')

    plt.tight_layout()
    plt.show()


def plot_trajectory(traj, index=None):
    params = traj["params"]
    phis = traj["phis"]
    speeds = traj["speeds"]
    lats = traj["lats"]
    longs = traj["longs"]
    psis = traj["psis"]

    prefix = f"Trajectory {index}: " if index is not None else ""

    fig, (ax_speed, ax_lat, ax_long) = plt.subplots(1, 3, figsize=(16, 6))

    ax_speed.plot(phis, speeds)
    ax_lat.plot(phis, lats)
    ax_long.plot(phis, longs)

    ax_speed.set_ylabel('KCAS (kt)')
    ax_speed.set_xlabel('Phi (deg)')

    ax_lat.set_ylabel('Lat (deg)')
    ax_lat.set_xlabel('Phi (deg)')

    ax_long.set_ylabel('Long (deg)')
    ax_long.set_xlabel('Phi (deg)')

    fig.suptitle(
        f"{prefix}speed={params['speed']} kt, alt={params['alt']} ft, "
        f"gamma={params['gamma']} deg, target_roll={params['target_roll']} deg"
    )
    plt.tight_layout()
    plt.show()

    x, y = latlon_to_local_meters(lats, longs)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(x, y, '-', linewidth=2, label='Trajectory')
    ax.scatter(x[0], y[0], marker='o', s=60, label='Start')
    ax.scatter(x[-1], y[-1], marker='x', s=60, label='End')

    ax.set_title(f"{prefix}initial_psi={psis[0]:.2f} end_psi={psis[-1]:.2f} Aircraft Ground Track")
    ax.set_xlabel("X east (m)")
    ax.set_ylabel("Y north (m)")
    ax.axis("equal")
    ax.legend()
    plt.show()
    print("psi first sample:", psis[0])
    print("psi last sample:", psis[-1])
    print("naive diff:", psis[-1] - psis[0])
    print("wrapped diff:", angle_diff_deg(psis[-1], psis[0]))


def generate_trajectories(count=5, show_trim_table=False, coord_center: tuple=(0,0), radius_km: int=500):
    bad_trajectories = 0
    init_coords = generate_random_coordinates(coord_center[0], coord_center[1], radius_km)

    for i in range(count):
        params = random_init()

        try:
            traj = generate_trajectory(params, init_coords)

            print(
                f"[{i}] OK | speed={params['speed']} kt | alt={params['alt']} ft | "
                f"gamma={params['gamma']} deg | target_roll={params['target_roll']} deg | "
                f"heading={params['initial_heading']} deg"
            )

            if args.plot:
                if show_trim_table:
                    plot_trim_table(
                        traj["phi_table"],
                        traj["throttle_table"],
                        traj["aileron_table"],
                        traj["elevator_table"],
                        title_suffix=f"(traj {i})"
                    )

                plot_trajectory(traj, i)

        except Exception as e:
            print(f"[{i}] Failed to generate trajectory: {e}")
            print(f"params={params}")
            bad_trajectories += 1

    print(f"Count of bad trajectories: {bad_trajectories}")


if __name__ == "__main__":
    if args.plot:
        show_plots = True
    else:
        show_plots = False
    generate_trajectories(count=args.count, show_trim_table=show_plots, coord_center=(55.15905791744397, 61.36492856044555), radius_km=500)
