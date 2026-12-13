import argparse
import itertools
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

from src.config import Configuration
from src.simulation import Simulation

# Parameter grid of the paper's Table 5.
wind_speeds = [5., 10., 15., 20., 25.]
wind_variances = [5.0, 10.0]
wind_directions = [45 * i for i in range(8)]
wind_direction_variances = [5.0, 10.0, 15.0]
current_speeds = [0.5, 1.0, 1.5, 2.0]
current_variances = [0.25, 0.5]
current_direction_variances = [5.0, 10.0, 15.0]
uav_start_times = [300, 600, 900, 1200]
uav_altitudes = [60, 90, 120]
detection_thresholds = [1.0, 0.5, 0.3]
search_patterns = [
    "zigzag",
    "boustrophedon",
    "spiral",
    "pis",
    "ipis",
    ]

def run_simulation(ws, wv, wd, wdv, cs, cv, cdv, uav_start_time, uav_altitude, search_pattern, detection_threshold, verbosity):
    args = argparse.Namespace(
        config=None,
        num_people=100,
        sim_duration=6400,
        visualize=False,
        visualize_time=0.0,
        verbosity=verbosity,
        ad=0.0096,
        ac=0.0054,
        bd=0.0083,
        bcp=0.0067,
        wind_mean=ws,
        wind_std=wv,
        wind_direction_mean=wd,
        wind_direction_std=wdv,
        current_mean=cs,
        current_std=cv,
        current_direction_mean=0,
        current_direction_std=cdv,
        uav_speed=20.0,
        uav_start_time=uav_start_time,
        search_pattern=search_pattern,
        uav_altitude=uav_altitude,
        camera_fov_x=45.0,
        camera_fov_y=45.0,
        camera_fps=30,
        n_std=4.0,
        uav_battery_life=1800,
        ekf_q=4.0,
        ekf_r=1.0,
        detection_threshold = detection_threshold,
        results_dir='results',
        seed=zlib.crc32(repr((ws, wv, wd, wdv, cs, cv, cdv, uav_start_time, uav_altitude, detection_threshold)).encode()),
    )

    config = Configuration(args)
    sim = Simulation(config=config)

    sim.simulate()
    sim.diagnostics()
    sim.save_results()

parameter_combinations = list(itertools.product(
    wind_speeds, wind_variances, wind_directions, wind_direction_variances,
    current_speeds, current_variances, current_direction_variances, uav_start_times, uav_altitudes, search_patterns, detection_thresholds
))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run leeway simulation experiments in parallel.')
    parser.add_argument(
        '--verbosity',
        type=int,
        choices=[0, 1, 2],
        default=1,
        help='Verbosity level: 0=quiet, 1=normal (progress bar), 2=detailed'
    )
    args = parser.parse_args()

    max_available = os.cpu_count() or 1
    n_workers = max(1, max_available - 2)
    verbosity = args.verbosity

    parameter_combinations_with_verbosity = [
        (*params, verbosity) for params in parameter_combinations
    ]

    if verbosity >= 1:
        print(f"Running {len(parameter_combinations_with_verbosity)} experiments with {n_workers} workers")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(run_simulation, *params)
            for params in parameter_combinations_with_verbosity
        ]

        failures = 0
        iterator = tqdm(
            futures,
            total=len(futures),
            desc="Running experiments",
            disable=(verbosity == 0)
        )

        for future in iterator:
            try:
                future.result()
            except Exception as e:
                failures += 1
                if verbosity >= 1:
                    print(f"Simulation failed with exception: {e}")

        if verbosity >= 1 or failures > 0:
            print(f"Finished experiments. Failures: {failures}")
