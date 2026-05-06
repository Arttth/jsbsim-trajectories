import jsbsim
import matplotlib.pyplot as plt
import numpy as np
import math
import time
import random
import argparse
from icgen import *

parser = argparse.ArgumentParser()
parser.add_argument("--realtime", default=False, action="store_true", help="specifies to run in real world time")
parser.add_argument("--end", type=float, default=1E99, metavar="<time (double)>",
                    help="specifies the sim end time")
parser.add_argument("--count", type=int, default=3,
                    help="specifies the count of trajectories")
parser.add_argument("--plot", type=bool, default=False,
                    help="turn on plots")
# parser.add_argument("--dt", type=float, default=1,
#                     help="specifies the dt parameter")

args = parser.parse_args()

AIRCRAFT_NAME="A4"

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

# Avoid flooding the console with log messages
jsbsim.FGJSBBase().debug_lvl = 0



def print_ic():
    for prop in fdm.get_property_catalog():
        if prop[0:3] == 'ic/':
            real_prop = prop.split()[0]
            print(real_prop + ' ' + str(fdm.get_property_value(real_prop)))
    input()


# Set envelope limits
speed = 300         # KCAS
min_alt = 1000      # Set the minimum alt (ft).
max_alt = 20000     # Set the maximum alt (ft).
alt_step = 1000     # Set the altitude step (ft).
gamma = 5          # Set the flight path angle range (deg).


def interpolate_trim(speed: float, min_alt: float, max_alt: float, alt_step: float, gamma: float, fdm):
    # Trim results
    results = []  # Initialize an empty list to store the trim results.

    # Iterate over a range of altitudes and for each speed a range of flight path angles (gamma)
    for alt in range(min_alt, max_alt+1, alt_step):
        # Set the initial conditions
        fdm['ic/h-sl-ft'] = alt         # altitude above sea level (ft)
        fdm['ic/vc-kts'] = speed        # calibrated airspeed (kts)
        fdm['ic/gamma-deg'] = gamma     # flight path angle (deg)

        # Initialize the aircraft with initial conditions
        fdm.run_ic()

        try:
            fdm['simulation/do_simple_trim'] = 1
            results.append((alt, fdm['fcs/throttle-cmd-norm[0]'], fdm['fcs/pitch-trim-cmd-norm']))
        except jsbsim.TrimFailureError as e:
            print(f"Trim failed at alt={alt}: {e}")

    #Extract the trim results
    alt, throttle, elevator = zip(*results)
    
    if args.plot:
        # --- Plot Results ---
        plt.rcParams["figure.figsize"] = (16, 8)  # Set the figure size for matplotlib plots.

        # Plot the trim envelope results, with required thrust and AoA indicated via a colormap
        fig, (axThrust, axElevator) = plt.subplots(1, 2)  # Create a figure with two subplots (thrust and AoA)

        # Graph data for each of the sub plots (title, ax, data)
        graph_data = [ ('Thrust', axThrust, throttle), ('Elevator', axElevator, elevator) ]

        for title, ax, data in graph_data:
            ax.plot(alt, data, marker='o')
            ax.set_xlabel('Altitude (ft)')
            ax.set_ylabel(f'{title} (cmd-norm)')
            ax.set_title(f'Climb - {title}')

        plt.show()  # Display the plot.
    
    return alt, throttle, elevator


# Fly to 20,000ft starting with 1,000ft trim results, but using interpolated throttle and elevator commands 
# from the trim results at each altitude step
def fly_interpolated_trim(speed, gamma, alt, throttle, elevator, min_alt, max_alt, fdm):

    # Set the initial conditions
    fdm['ic/h-sl-ft'] = min_alt        # altitude above sea level (ft)
    fdm['ic/vc-kts'] = speed        # calibrated airspeed (kts)
    fdm['ic/gamma-deg'] = gamma     # flight path angle (deg)

    # Initialize the aircraft with initial conditions
    fdm.run_ic()

    # Trim the aircraft.
    fdm['simulation/do_simple_trim'] = 1

    trajectory_id = create_trajectory_id()
    trajectory_type = "climb" 
    rows = []

    interp_climb_results = []

    frame_duration = fdm.get_delta_t()
    current_seconds = initial_seconds = time.time()
    result = fdm.run()
    last_time = fdm.get_sim_time()
    print(f"Initial altitude {fdm['ic/h-sl-ft']}")
    while result and fdm['position/h-sl-ft'] < max_alt and fdm.get_sim_time() <= args.end:
        if args.realtime:
            current_seconds = time.time() 
            actual_elapsed_time = current_seconds - initial_seconds 
            sim_lag_time = actual_elapsed_time - fdm.get_sim_time() 

            for _ in range(int(sim_lag_time / frame_duration)): 
                result = fdm.run() 
                current_seconds = time.time() 

                # Interpolate
                throttle_cmd = np.interp(fdm['position/h-sl-ft'], alt, throttle)
                elevator_cmd = np.interp(fdm['position/h-sl-ft'], alt, elevator)

                fdm['fcs/throttle-cmd-norm'] = throttle_cmd
                fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd

                interp_climb_results.append((fdm['position/h-sl-ft'], fdm['velocities/vc-kts'], fdm['flight-path/gamma-deg']))
        else:
            result = fdm.run()
            
            throttle_cmd = np.interp(fdm['position/h-sl-ft'], alt, throttle)
            elevator_cmd = np.interp(fdm['position/h-sl-ft'], alt, elevator)
            
            fdm['fcs/throttle-cmd-norm'] = throttle_cmd
            fdm['fcs/pitch-trim-cmd-norm'] = elevator_cmd
            
            interp_climb_results.append((fdm['position/h-sl-ft'], fdm['velocities/vc-kts'], fdm['flight-path/gamma-deg']))
            rows.append(
                collect_state_row(
                    fdm=fdm,
                    trajectory_id=trajectory_id,
                    aircraft_name=AIRCRAFT_NAME,
                    trajectory_type=trajectory_type,
                )
            )
            last_time = fdm.get_sim_time()
    
    append_rows_to_csv("trajectories.csv", CSV_FIELDS, rows)

    if not interp_climb_results:
        raise RuntimeError(
            f"No climb samples collected: "
            f"result={result}, pos_h={fdm['position/h-sl-ft']}, "
            f"max_alt={max_alt}, sim_time={fdm.get_sim_time()}"
        )

    alt_out, speeds, gammas = zip(*interp_climb_results)
    return alt_out, speeds, gammas

    # fig, (axSpeed, axGamma) = plt.subplots(1, 2)

    # axSpeed.plot(alt, speeds)
    # axGamma.plot(alt, gammas)

    # axSpeed.set_ylabel('KCAS (kt)')
    # axSpeed.set_xlabel('Altitude (ft)')

    # axGamma.set_ylabel('Gamma (deg)')
    # axGamma.set_xlabel('Altitude (ft)')

    # plt.show()


def random_init(cruise_v):
    speed_delta = 30
    speed = random.randint(cruise_v-speed_delta, cruise_v+speed_delta)
    min_alt = random.randint(1000, 15000)
    max_alt = random.randint(min_alt, 25000)
    alt_step = 500
    gamma = random.randint(5, 9)
    
    return speed, min_alt, max_alt, alt_step, gamma

def generate_trajectory(speed, min_alt, max_alt, alt_step, gamma, init_coords):
    fdm = create_fdm()
    # fdm.set_dt(args.dt)
    load_ic_from_json(fdm, "ic.json")
    
    fdm['ic/lat-gc-deg'], fdm['ic/long-gc-deg'] = init_coords
    # fdm.reset_to_initial_conditions(0)
    alt, throttle, elevator = interpolate_trim(speed, min_alt, max_alt, alt_step, gamma, fdm)
    alts, speeds, gammas = fly_interpolated_trim(speed, gamma, alt, throttle,
                                            elevator, min_alt, max_alt, fdm)
    return alts, speeds, gammas

def generate_trajectories(count: int, coord_center: tuple=(0,0), radius_km: int=500):
    if count <= 0: 
        return 
    
    cruise_speed = 300
    bad_trajectories = 0
    init_coords = generate_random_coordinates(coord_center[0], coord_center[1], radius_km)
    for i in range(count):
        speed, min_alt, max_alt, alt_step, gamma = random_init(cruise_speed)
        try:
            alts, speeds, gammas = generate_trajectory(speed, min_alt, max_alt, alt_step, gamma, init_coords)
            if args.plot:
                fig, (axSpeed, axGamma) = plt.subplots(1, 2)

                axSpeed.plot(alts, speeds)
                axGamma.plot(alts, gammas)

                axSpeed.set_ylabel('KCAS (kt)')
                axSpeed.set_xlabel('Altitude (ft)')

                axGamma.set_ylabel('Gamma (deg)')
                axGamma.set_xlabel('Altitude (ft)')

                plt.show()        
        except Exception as e:
            print(f'Failed to generate trajectory {i}: {e}')
            print(f'min_alt: {min_alt}, max_alt: {max_alt}')
            bad_trajectories += 1
            
    print(f'Count of bad trajectories {bad_trajectories}')

generate_trajectories(args.count, (55.15905791744397, 61.36492856044555), 500)
