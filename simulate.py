import argparse

from src.config import Configuration
from src.helpers import str2bool
from src.simulation import Simulation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simulate leeway data')

    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--num_people', type=int, help='Number of people')
    parser.add_argument('--sim_duration', type=int, help='Simulation duration')
    parser.add_argument('--visualize', type=str2bool, nargs='?', const=True, default=False, help='Visualize the results')
    parser.add_argument('--visualize_time', type=float, help='Timing for visualizing the results')
    parser.add_argument('--verbosity', type=int, choices=[0, 1, 2], help='Verbosity level: 0=quiet, 1=normal, 2=detailed')
    parser.add_argument('--seed', type=int, help='Random seed')

    parser.add_argument('--ad', type=float, help='Person parameter A_d')
    parser.add_argument('--ac', type=float, help='Person parameter A_cp')
    parser.add_argument('--bd', type=float, help='Person parameter B_d')
    parser.add_argument('--bcp', type=float, help='Person parameter B_cp')

    parser.add_argument('--wind_mean', type=float, help='Mean wind speed')
    parser.add_argument('--wind_std', type=float, help='Wind speed standard deviation')
    parser.add_argument('--wind_direction_mean', type=float, help='Mean wind direction')
    parser.add_argument('--wind_direction_std', type=float, help='Wind direction standard deviation')

    parser.add_argument('--current_mean', type=float, help='Mean current speed')
    parser.add_argument('--current_std', type=float, help='Current speed standard deviation')
    parser.add_argument('--current_direction_mean', type=float, help='Mean current direction')
    parser.add_argument('--current_direction_std', type=float, help='Current direction standard deviation')

    parser.add_argument('--uav_speed', type=float, help='UAV speed')
    parser.add_argument('--uav_start_time', type=int, help='UAV start time')
    parser.add_argument('--search_pattern', type=str, help='Search pattern')
    parser.add_argument('--uav_altitude', type=float, help='UAV altitude')
    parser.add_argument('--uav_battery_life', type=int, help='UAV battery life')

    parser.add_argument('--camera_fov_x', type=float, help='Camera field of view in x')
    parser.add_argument('--camera_fov_y', type=float, help='Camera field of view in y')
    parser.add_argument('--camera_fps', type=int, help='Camera frames per second')

    parser.add_argument('--detection_threshold', type=float, help='Detection threshold')

    parser.add_argument('--n_std', type=float, help='Number of standard deviations')

    parser.add_argument('--ekf_q', type=float, help='EKF process noise')
    parser.add_argument('--ekf_r', type=float, help='EKF measurement noise')

    args = parser.parse_args()

    config = Configuration(args)

    sim = Simulation(
        config=config
    )
    if config.verbosity >= 1:
        sim.print_simulation_parameters()

    sim.simulate()

    sim.diagnostics()

    sim.save_results()

