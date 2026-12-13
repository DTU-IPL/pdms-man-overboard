import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


LEGACY_SEARCH_PATTERNS = {
    'unlimited_zigzag_fov': 'zigzag',
    'unlimited_lawnmower_fov': 'boustrophedon',
    'unlimited_spiral': 'spiral',
    'bayes': 'pis',
    'astar_bayes': 'ipis',
}

def canonical_search_pattern(name):
    if not isinstance(name, str):
        return name
    # Lowercasing also maps the display names ('IPIS', ...) that older versions of this script wrote to CSV.
    name = name.strip().lower()
    return LEGACY_SEARCH_PATTERNS.get(name, name)

def parse_experiment(experiment_path):
    config_file = os.path.join(experiment_path, 'config.yaml')

    with open(config_file, 'r') as file:
        configuration = yaml.safe_load(file)

    diagnostics_file = os.path.join(experiment_path, 'diagnostics.txt')

    with open(diagnostics_file, 'r') as file:
        diagnostics = file.readlines()

    for line in diagnostics:
        key, value = line.split(':', 1)
        configuration[key] = value.strip()

    saved_people_file = os.path.join(experiment_path, 'saved_people.csv')
    saved_people = pd.read_csv(saved_people_file, header=None)

    saved_people.columns = ["Number_Saved", "Index"]

    cumulative_saved_people = saved_people['Number_Saved'].fillna(0).to_numpy().cumsum()

    timesteps = saved_people['Index'].fillna(pd.Series(np.arange(len(saved_people)))).to_numpy()

    total_people = int(configuration.get('num_people', 0) or 0)
    uav_start_time = float(configuration.get('uav_start_time', 0) or 0)

    if 'search_pattern' in configuration:
        configuration['search_pattern'] = canonical_search_pattern(configuration['search_pattern'])

    start_idx = int(np.searchsorted(timesteps, uav_start_time, side='left'))
    if start_idx < len(saved_people):
        post_start_counts = saved_people['Number_Saved'].fillna(0).to_numpy()[start_idx:]
        post_start_timesteps = timesteps[start_idx:]
    else:
        post_start_counts = np.array([])
        post_start_timesteps = np.array([])

    found_mask = post_start_counts > 0
    found_seconds_after_start = (post_start_timesteps[found_mask] - uav_start_time).astype(int).tolist()
    found_people_at_second = post_start_counts[found_mask].astype(int).tolist()

    configuration['found_seconds_after_start'] = found_seconds_after_start
    configuration['found_people_at_second'] = found_people_at_second

    total_rescued = int(cumulative_saved_people[-1]) if cumulative_saved_people.size else 0

    configuration['Number of people rescued'] = total_rescued
    if total_people > 0:
        rescued_percentage = 100.0 * total_rescued / total_people
        configuration['Percentage of people rescued'] = f'{rescued_percentage:.1f}%'
    else:
        configuration['Percentage of people rescued'] = np.nan

    simulation_time_raw = configuration.get('Simulation time', np.nan)
    simulation_time_text = str(simulation_time_raw)
    if simulation_time_text.endswith('s'):
        simulation_time_text = simulation_time_text[:-1]
    simulation_time_val = pd.to_numeric(simulation_time_text, errors='coerce')

    if pd.isna(simulation_time_val):
        simulation_time_val = float(timesteps[-1]) if len(timesteps) else np.nan

    if pd.isna(simulation_time_val):
        configuration['UAV flight time'] = np.nan
    else:
        configuration['UAV flight time'] = max(0.0, float(simulation_time_val) - uav_start_time)

    for percentage in range(10, 101, 10):
        field_name = f'F{percentage}'

        if total_people <= 0:
            configuration[field_name] = np.nan
            continue

        people_threshold = int(np.ceil((percentage / 100) * total_people))
        matching_indices = np.where(cumulative_saved_people >= people_threshold)[0]

        if matching_indices.size:
            configuration[field_name] = int(timesteps[matching_indices[0]])
        else:
            configuration[field_name] = np.nan

    return configuration


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parse simulation experiment folders into a single CSV file.')
    parser.add_argument('--results-dir', type=str, default='results', help='Path to the directory containing experiment subfolders')
    parser.add_argument('--output-csv', type=str, default='results.csv', help='Path to output CSV file')
    args = parser.parse_args()

    results_dir = args.results_dir
    if not os.path.isdir(results_dir):
        raise NotADirectoryError(f"Results directory not found: {results_dir}")

    results = []

    experiment_files = [
        name for name in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, name))
    ]

    def process_experiment(experiment):
        experiment_path = os.path.join(results_dir, experiment)
        return parse_experiment(experiment_path)

    with ThreadPoolExecutor(max_workers=28) as executor:
        future_to_experiment = {executor.submit(process_experiment, experiment): experiment for experiment in experiment_files}

        for future in tqdm(as_completed(future_to_experiment), total=len(experiment_files)):
            experiment = future_to_experiment[future]
            try:
                results.append(future.result())
            except Exception as e:
                print(f"Experiment {experiment} failed with exception: {e}")

    results_df = pd.DataFrame(results)

    if 'Percentage of people rescued' in results_df.columns:
        percent_series = results_df['Percentage of people rescued'].astype(str).str.replace('%', '', regex=False)
        results_df['Percentage of people rescued'] = pd.to_numeric(percent_series, errors='coerce')

    if 'Simulation time' in results_df.columns:
        simulation_series = results_df['Simulation time'].astype(str).str.replace('s', '', regex=False)
        results_df['Simulation time'] = pd.to_numeric(simulation_series, errors='coerce')

    if 'UAV flight time' in results_df.columns:
        flight_series = results_df['UAV flight time'].astype(str).str.replace('s', '', regex=False)
        results_df['UAV flight time'] = pd.to_numeric(flight_series, errors='coerce')

    results_df.to_csv(args.output_csv, index=False)
