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
# parser.add_argument("--dt", type=float, default=1,
#                     help="specifies the dt parameter")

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


def interpolate_trim(speed: float, min_alt: float, max_alt: float, alt_step: float, gamma: float, fdm):
    results = []

    for alt in range(min_alt, max_alt + 1, alt_step):
        fdm['ic/h-sl-ft'] = alt
        fdm['ic/vc-kts'] = speed
        fdm['ic/gamma-deg'] = gamma

        fdm.run_ic()

        try:
            fdm['simulation/do_simple_trim'] = 1
            results.append((alt, fdm['fcs/throttle-cmd-norm[0]'], fdm['fcs/pitch-trim-cmd-norm']))
        except jsbsim.TrimFailureError as e:
            print(f"Trim failed at alt={alt}: {e}")

    if not results:
        raise RuntimeError(
            f"No trim results collected for speed={speed}, gamma={gamma}, "
            f"alt range=[{min_alt}, {max_alt}]"
        )

    alt, throttle, elevator = zip(*results)
    return alt, throttle, elevator


def fly_interpolated_descent(speed, gamma, alt, throttle, elevator, start_alt, end_alt, fdm):
    # start_alt > end_alt
    fdm['ic/h-sl-ft'] = start_alt
    fdm['ic/vc-kts'] = speed
    fdm['ic/gamma-deg'] = gamma

    fdm.run_ic()
    fdm['simulation/do_simple_trim'] = 1

    trajectory_id = create_trajectory_id()
    trajectory_type = "descent" 
    rows = []

    interp_descent_results = []

    frame_duration = fdm.get_delta_t()
    current_seconds = initial_seconds = time.time()
    result = fdm.run()

    print(f"Initial altitude {fdm['ic/h-sl-ft']}")

    while result and fdm['position/h-sl-ft'] > end_alt and fdm.get_sim_time() <= args.end:
        if args.realtime:
            current_seconds = time.time()
            actual_elapsed_time = current_seconds - initial_seconds
            sim_lag_time = actual_elapsed_time - fdm.get_sim_time()

            for _ in range(int(sim_lag_time / frame_duration)):
                result = fdm.run()
                current_seconds = time.time()

                current_alt = fdm['position/h-sl-ft']
                throttle_cmd = np.interp(current_alt, alt, throttle)
                elevator_cmd = np.interp(current_alt, alt, elevator)

                fdm['fcs/throttle-cmd-norm'] = throttle_cmd
                fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

                interp_descent_results.append((
                    fdm['position/h-sl-ft'],
                    fdm['velocities/vc-kts'],
                    fdm['flight-path/gamma-deg']
                ))
        else:
            result = fdm.run()

            current_alt = fdm['position/h-sl-ft']
            throttle_cmd = np.interp(current_alt, alt, throttle)
            elevator_cmd = np.interp(current_alt, alt, elevator)

            fdm['fcs/throttle-cmd-norm'] = throttle_cmd
            fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

            interp_descent_results.append((
                fdm['position/h-sl-ft'],
                fdm['velocities/vc-kts'],
                fdm['flight-path/gamma-deg']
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

    if not interp_descent_results:
        raise RuntimeError(
            f"No descent samples collected: "
            f"result={result}, pos_h={fdm['position/h-sl-ft']}, "
            f"end_alt={end_alt}, sim_time={fdm.get_sim_time()}"
        )

    alt_out, speeds, gammas = zip(*interp_descent_results)
    return alt_out, speeds, gammas


def random_init(cruise_v):
    speed_delta = 30
    speed = random.randint(cruise_v - speed_delta, cruise_v + speed_delta)

    end_alt = random.randint(1000, 10000)
    start_alt = random.randint(end_alt + 2000, 25000)

    alt_step = 500
    gamma = -random.randint(3, 8)   # отрицательный угол снижения

    return speed, start_alt, end_alt, alt_step, gamma


def generate_trajectory(speed, start_alt, end_alt, alt_step, gamma, init_coords):
    fdm = create_fdm()
    # fdm.set_dt(args.dt)
    load_ic_from_json(fdm, "ic.json")
    
    fdm['ic/lat-gc-deg'], fdm['ic/long-gc-deg'] = init_coords
    trim_min_alt = end_alt
    trim_max_alt = start_alt

    alt, throttle, elevator = interpolate_trim(
        speed, trim_min_alt, trim_max_alt, alt_step, gamma, fdm
    )

    alts, speeds, gammas = fly_interpolated_descent(
        speed, gamma, alt, throttle, elevator, start_alt, end_alt, fdm
    )

    return alts, speeds, gammas


def generate_trajectories(count: int, coord_center: tuple=(0,0), radius_km: int=500):
    if count <= 0:
        return

    cruise_speed = 300
    bad_trajectories = 0
    init_coords = generate_random_coordinates(coord_center[0], coord_center[1], radius_km)
    for i in range(count):
        speed, start_alt, end_alt, alt_step, gamma = random_init(cruise_speed)

        try:
            alts, speeds, gammas = generate_trajectory(
                speed, start_alt, end_alt, alt_step, gamma, init_coords
            )

            if args.plot:
                fig, (axSpeed, axGamma) = plt.subplots(1, 2)

                axSpeed.plot(alts, speeds)
                axGamma.plot(alts, gammas)

                axSpeed.set_ylabel('KCAS (kt)')
                axSpeed.set_xlabel('Altitude (ft)')

                axGamma.set_ylabel('Gamma (deg)')
                axGamma.set_xlabel('Altitude (ft)')

                fig.suptitle(
                    f"Descent trajectory {i}: speed={speed}, start_alt={start_alt}, "
                    f"end_alt={end_alt}, gamma={gamma}"
                )

                plt.show()

        except Exception as e:
            print(f'Failed to generate descent trajectory {i}: {e}')
            print(f'start_alt: {start_alt}, end_alt: {end_alt}, gamma: {gamma}')
            bad_trajectories += 1

    print(f'Count of bad trajectories {bad_trajectories}')


generate_trajectories(args.count, (55.15905791744397, 61.36492856044555), 500)
