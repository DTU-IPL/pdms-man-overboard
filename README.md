# Dynamic UAV-based search operations using probabilistic diffusion modeling of Man Overboard incident victims

This repository contains the simulation environment, the prediction method and the five search methods of the paper. Simulated people drift according to the Leeway model, represented as Monte Carlo particles. An Extended Kalman Filter (EKF) tracks the expected position of a person and its uncertainty, which defines an expanding search ellipse. A UAV with a downward-facing camera searches this ellipse using one of five methods. The scripts run the parameter sweep of the paper and summarise the results.

Paper: D. Angelis and E. Boukas, "Dynamic UAV-based search operations using probabilistic diffusion modeling of Man Overboard incident victims", *Robotics and Autonomous Systems*, vol. 207, 105801, 2027. [doi:10.1016/j.robot.2026.105801](https://doi.org/10.1016/j.robot.2026.105801) (open access).

## Search methods

| `search_pattern` | Method in the paper | Section |
|---|---|---|
| `zigzag` | Zigzag | §4.1 |
| `boustrophedon` | Boustrophedon | §4.2 |
| `spiral` | Spiral | §4.3 |
| `pis` | Probability Informed Search (PIS) | §4.4 |
| `ipis` | Improved Probability Informed Search (IPIS) | §4.5 |

## Installation

Tested with Python 3.10.

```bash
git clone https://github.com/DTU-IPL/pdms-man-overboard.git
cd pdms-man-overboard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

`configurations/config.yaml` uses the weather and UAV parameters of the single experiment in §5.6 (20 m altitude, 20 m/s), with IPIS as the search method. A shortened run without the live plot:

```bash
python simulate.py --config configurations/config.yaml --visualize false --sim_duration 400 --uav_start_time 100
```

Leave out `--visualize false` to watch the particles, the search ellipse, the planned search points and the UAV in a live plot (the config sets `visualize: 1`). Command-line options override the values in the YAML file. Run `python simulate.py --help` to list them.

Each run writes a folder `results/<timestamp>/` containing:

- `config.yaml`: the full configuration of the run;
- `diagnostics.txt`: people found, success rate, simulation time and UAV flight time;
- `saved_people.csv`: one row per simulated second, with the number of people found in that second and the second.

A run stops when every person has been found, when the UAV must return because of its battery, when PIS has visited all its grid points, or after `sim_duration` seconds.

## Reproducing the paper

`experiments.py` runs every combination of the parameters in Table 5 with each of the five methods and the three detection probabilities (1.0, 0.5, 0.3). That is 1,036,800 simulations. It uses all CPU cores except two, and writes one folder per simulation to `results/`. Each sweep run is seeded from its scenario parameters, so any single run can be reproduced and all methods of a scenario start with the same people.

```bash
python experiments.py --verbosity 1
```

Plan the compute before you start. Rough figures, measured on one core of an Intel i9-14900KF:

- The full-length example, `python simulate.py --config configurations/config.yaml --visualize false` (IPIS at 20 m, stopped by the battery after 2,573 simulated seconds), takes about 2.5 minutes.
- The Table 5 grid flies higher (60–120 m), so its search grids are coarser. A random sample of 40 grid simulations took 1.9 s on average (0.4–7.3 s). That is roughly 550 core-hours for the full grid: about 18 hours on 30 worker processes if each ran at single-core speed, longer in practice.
- Each simulation writes about 20 KB in 3 files, so the full grid produces about 21 GB in 3.1 million files.

Then collect the result folders into one CSV and evaluate it:

```bash
python parse_experiments.py --results-dir results --output-csv results.csv
python eval.py --results-csv results.csv --output-folder results_eval
```

`eval.py` writes `average_performance.csv` (one row per method), the same metrics grouped by UAV altitude, wind speed, current speed and detection probability (`average_performance_by_*.csv`), and one plot of found people over time per detection probability (`average_saved_people_after_start_threshold_*.pdf`). Further options:

- `--results-folder DIR`: merge and evaluate every CSV in `DIR` instead of a single `--results-csv`;
- `--uav-altitudes`, `--detection-thresholds`, `--wind-speeds`: evaluate only the listed values, e.g. `--uav-altitudes 60 90`.

## Configuration

The keys of `configurations/config.yaml`. The speed units follow Table 5 of the paper.

| Key | Unit | Meaning |
|---|---|---|
| `num_people` | | number of simulated people (particles) |
| `sim_duration` | s | maximum simulated time |
| `visualize` | | show the live plot (0/1) |
| `visualize_time` | s | pause between plot frames |
| `results_dir` | | output directory |
| `verbosity` | | 0 = quiet, 1 = summary, 2 = detailed |
| `seed` | | random seed of the simulation |
| `ad`, `ac` | decimal | downwind and crosswind Leeway slopes (PIW-1) |
| `bd`, `bcp` | m/s | downwind and crosswind Leeway offsets (PIW-1) |
| `dwstd`, `cwstd` | m/s | downwind and crosswind Leeway standard deviations (PIW-1) |
| `wind_mean`, `wind_std` | m/s | wind speed mean and standard deviation |
| `wind_direction_mean`, `wind_direction_std` | degrees | wind direction mean and standard deviation |
| `current_mean`, `current_std` | m/s | current speed mean and standard deviation |
| `current_direction_mean`, `current_direction_std` | degrees | current direction mean and standard deviation |
| `uav_speed` | m/s | UAV speed |
| `uav_start_time` | s | time between the incident and the start of the search |
| `uav_altitude` | m | UAV altitude |
| `uav_battery_life` | s | UAV flight time |
| `camera_fov_x`, `camera_fov_y` | degrees | camera field of view |
| `camera_fps` | frames/s | camera frame rate |
| `detection_threshold` | | probability of detecting a person inside the field of view |
| `search_pattern` | | one of the names in the table above |
| `n_std` | | size of the search ellipse in standard deviations |
| `ekf_q`, `ekf_r` | | EKF process and measurement noise (Q = q·I, R = r·I) |
| `logging.*` | | which output files to write; `save_uav_trajectory` adds `uav_trajectory.txt` |

Directions use the meteorological convention: 0 = North, 90 = East.

## Repository layout

```
simulate.py                 one simulation, configured by YAML and/or command-line options
experiments.py              parameter sweep of Table 5 (parallel)
parse_experiments.py        result folders -> one CSV
eval.py                     CSV -> summary tables and plots
configurations/config.yaml  example configuration (§5.6)
src/
  simulation.py             simulation loop and result files
  people.py                 drift of the simulated people (Leeway model)
  weather.py                wind and current sampling
  ekf.py                    EKF for the position of the person
  agent.py                  UAV: EKF, movement, battery, search method selection
  search_patterns.py        the five search methods
  helpers.py                A* grid used by IPIS, plotting and CLI helpers
  sensors.py                camera field of view and detection
  config.py                 configuration loading and saving
```

## How to cite

```bibtex
@article{angelis2027dynamic,
  author  = {Angelis, Dimosthenis and Boukas, Evangelos},
  title   = {Dynamic {UAV}-based search operations using probabilistic diffusion modeling of Man Overboard incident victims},
  journal = {Robotics and Autonomous Systems},
  volume  = {207},
  pages   = {105801},
  year    = {2027},
  doi     = {10.1016/j.robot.2026.105801}
}
```

Citation metadata is also available in `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`). The paper is published open access under CC BY 4.0.

## Acknowledgments

This work was supported by Den Danske Maritime Fond (2023-053) and the Orient's Fond (2023-11).
