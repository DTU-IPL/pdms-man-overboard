import argparse
import ast
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from parse_experiments import canonical_search_pattern


METHOD_LEGEND_ORDER = [
    'zigzag',
    'boustrophedon',
    'spiral',
    'pis',
    'ipis',
]

METHOD_DISPLAY_NAMES = {
    'zigzag': 'Zigzag',
    'boustrophedon': 'Boustrophedon',
    'spiral': 'Spiral',
    'pis': 'PIS',
    'ipis': 'IPIS',
}

METHOD_LINE_STYLES = {
    'zigzag': '-',
    'boustrophedon': '--',
    'spiral': '-.',
    'pis': ':',
    'ipis': (0, (3, 1, 1, 1)),
}

FALLBACK_LINE_STYLES = ['-', '--', '-.', ':']

def apply_plot_style():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({'font.size': 28})
    plt.rcParams.update({'axes.titlesize': 24})
    plt.rcParams.update({'axes.labelsize': 20})
    plt.rcParams.update({'xtick.labelsize': 16})
    plt.rcParams.update({'ytick.labelsize': 16})
    plt.rcParams.update({'legend.fontsize': 16})
    plt.rcParams.update({'axes.grid': False})


def method_sort_rank(method_name):
    try:
        return METHOD_LEGEND_ORDER.index(method_name)
    except ValueError:
        return len(METHOD_LEGEND_ORDER)


def method_display_name(method_name):
    return METHOD_DISPLAY_NAMES.get(method_name, method_name)


def method_line_style(method_name):
    if method_name in METHOD_LINE_STYLES:
        return METHOD_LINE_STYLES[method_name]
    rank = method_sort_rank(method_name)
    return FALLBACK_LINE_STYLES[rank % len(FALLBACK_LINE_STYLES)]


def build_method_order_and_colors(df):
    methods = sorted(df['search_pattern'].dropna().unique().tolist()) if 'search_pattern' in df.columns else []
    ordered_methods = sorted(
        methods,
        key=lambda method: (method_sort_rank(method), str(method_display_name(method)).lower())
    )

    color_cycle = list(plt.cm.tab20.colors)
    method_colors = {
        method: color_cycle[i % len(color_cycle)]
        for i, method in enumerate(ordered_methods)
    }
    return ordered_methods, method_colors


def parse_list_value(value):
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def compute_auc_after_start(row, flight_time_cap=None):
    event_seconds = row.get('found_seconds_after_start', [])
    event_counts = row.get('found_people_at_second', [])

    if not isinstance(event_seconds, list) or not isinstance(event_counts, list):
        return float('nan')
    if len(event_seconds) != len(event_counts):
        return float('nan')

    curve_len = int(max(event_seconds) + 1) if len(event_seconds) > 0 else 1
    if flight_time_cap is not None and pd.notna(flight_time_cap):
        curve_len = max(curve_len, int(flight_time_cap) + 1)
    else:
        uav_flight_time = row.get('UAV flight time', float('nan'))
        if pd.notna(uav_flight_time):
            curve_len = max(curve_len, int(uav_flight_time) + 1)

    per_second_found = [0] * curve_len
    for second_after_start, people_found in zip(event_seconds, event_counts):
        second_idx = int(second_after_start)
        if 0 <= second_idx < curve_len:
            per_second_found[second_idx] += int(people_found)

    cumulative_curve = pd.Series(per_second_found).cumsum().tolist()
    if len(cumulative_curve) == 1:
        return float(cumulative_curve[0])

    auc = 0.0
    for i in range(1, len(cumulative_curve)):
        auc += 0.5 * (cumulative_curve[i - 1] + cumulative_curve[i])
    return auc

def load_experiment_results(filename):
    results_df = pd.read_csv(filename)
    results_df = results_df.drop_duplicates()

    if 'search_pattern' in results_df.columns:
        results_df['search_pattern'] = results_df['search_pattern'].apply(canonical_search_pattern)

    for col in ['found_seconds_after_start', 'found_people_at_second']:
        if col in results_df.columns:
            results_df[col] = results_df[col].apply(parse_list_value)

    for col in ['Percentage of people rescued', 'Simulation time', 'UAV flight time']:
        if col in results_df.columns and results_df[col].dtype == object:
            if col == 'Percentage of people rescued':
                results_df[col] = results_df[col].str.replace('%', '', regex=False)
            else:
                results_df[col] = results_df[col].str.replace('s', '', regex=False)
            results_df[col] = pd.to_numeric(results_df[col], errors='coerce')

    for col in ['F10', 'F20', 'F30', 'F40', 'F50', 'F60', 'F70', 'F80', 'F90', 'F100']:
        if col in results_df.columns:
            results_df[col] = pd.to_numeric(results_df[col], errors='coerce')

    for col in ['uav_altitude', 'detection_threshold', 'uav_start_time', 'wind_mean', 'current_mean', 'num_people']:
        if col in results_df.columns:
            results_df[col] = pd.to_numeric(results_df[col], errors='coerce')

    return results_df


def drop_duplicates_with_lists(df):
    if df.empty:
        return df

    hashable_df = df.copy()
    for col in hashable_df.columns:
        hashable_df[col] = hashable_df[col].apply(
            lambda value: tuple(value) if isinstance(value, list) else value
        )

    keep_mask = ~hashable_df.duplicated()
    return df.loc[keep_mask].reset_index(drop=True)


def load_experiment_results_from_folder(folder_path):
    csv_files = sorted(glob.glob(os.path.join(folder_path, '*.csv')))
    if not csv_files:
        return pd.DataFrame(), []

    dataframes = []
    for csv_file in csv_files:
        try:
            dataframes.append(load_experiment_results(csv_file))
        except Exception as exc:
            print(f'Skipping unreadable CSV: {csv_file} ({exc})')

    if not dataframes:
        return pd.DataFrame(), csv_files

    combined_df = pd.concat(dataframes, ignore_index=True, sort=False)
    combined_df = drop_duplicates_with_lists(combined_df)
    return combined_df, csv_files


def get_available_f_metric_columns(df):
    return [col for col in ['F10', 'F20', 'F30', 'F40', 'F50', 'F60', 'F70', 'F80', 'F90', 'F100'] if col in df.columns]


def build_f_metric_summary(df, group_cols):
    required_cols = group_cols + ['uav_start_time', 'UAV flight time']
    if any(col not in df.columns for col in required_cols):
        return pd.DataFrame()

    f_cols = get_available_f_metric_columns(df)
    if not f_cols:
        return pd.DataFrame()

    working_df = df.copy()
    working_df['UAV flight time'] = pd.to_numeric(working_df['UAV flight time'], errors='coerce')
    default_cap = working_df['UAV flight time'].max()
    if pd.isna(default_cap):
        default_cap = 0.0

    base_counts = (
        working_df.dropna(subset=group_cols)
        .groupby(group_cols, as_index=False)
        .size()
        .rename(columns={'size': 'n_runs'})
    )

    for f_col in f_cols:
        f_col_numeric = pd.to_numeric(working_df[f_col], errors='coerce')
        after_start_col = f'{f_col}_after_start'
        reached_col = f'{f_col}_reached'
        unconditional_col = f'{f_col}_unconditional_after_start'

        working_df[after_start_col] = f_col_numeric - working_df['uav_start_time']
        working_df.loc[working_df[after_start_col] < 0, after_start_col] = pd.NA
        working_df[reached_col] = working_df[after_start_col].notna()
        working_df[unconditional_col] = working_df[after_start_col].where(working_df[reached_col], default_cap)
        working_df[unconditional_col] = working_df[unconditional_col].clip(upper=default_cap)

        metric_prefix = f_col.lower()
        conditional_col_name = f'average_{metric_prefix}_time'
        unconditional_col_name = f'average_{metric_prefix}_time_unconditional'
        reach_rate_col_name = f'{metric_prefix}_reach_rate'
        reach_count_col_name = f'{metric_prefix}_reach_count'

        conditional_summary = (
            working_df.dropna(subset=group_cols + [after_start_col])
            .groupby(group_cols, as_index=False)[after_start_col]
            .mean()
            .rename(columns={after_start_col: conditional_col_name})
        )

        unconditional_summary = (
            working_df.dropna(subset=group_cols + [unconditional_col])
            .groupby(group_cols, as_index=False)[unconditional_col]
            .mean()
            .rename(columns={unconditional_col: unconditional_col_name})
        )

        reach_counts = (
            working_df.dropna(subset=group_cols)
            .groupby(group_cols, as_index=False)[reached_col]
            .sum()
            .rename(columns={reached_col: reach_count_col_name})
        )

        base_counts = base_counts.merge(conditional_summary, on=group_cols, how='left')
        base_counts = base_counts.merge(unconditional_summary, on=group_cols, how='left')
        base_counts = base_counts.merge(reach_counts, on=group_cols, how='left')
        base_counts[reach_rate_col_name] = base_counts[reach_count_col_name] / base_counts['n_runs']

    return base_counts


def build_average_performance(df, group_col):
    if group_col not in df.columns:
        return pd.DataFrame()

    base = (
        df.dropna(subset=[group_col])
        .groupby([group_col], as_index=False)[['Percentage of people rescued', 'UAV flight time', 'AUC']]
        .mean()
        .rename(columns={
            'Percentage of people rescued': 'average_percentage_rescued',
            'UAV flight time': 'average_flight_time',
            'AUC': 'average_auc',
        })
    )

    f_metric_summary = build_f_metric_summary(df, [group_col])
    if not f_metric_summary.empty:
        base = base.merge(f_metric_summary, on=[group_col], how='left')

    output_columns = [group_col, 'average_percentage_rescued', 'average_flight_time']
    for f_col in ['F30', 'F50', 'F80']:
        metric_prefix = f_col.lower()
        unconditional_col = f'average_{metric_prefix}_time_unconditional'
        if unconditional_col in base.columns:
            output_columns.append(unconditional_col)

    output_columns.append('average_auc')

    if group_col == 'search_pattern':
        base = base.assign(_method_rank=base[group_col].apply(method_sort_rank))
        base = base.sort_values(['_method_rank', group_col]).drop(columns=['_method_rank'])
    else:
        base = base.sort_values([group_col])

    return base.reset_index(drop=True)[output_columns]


def build_group_method_summary(df, group_col):
    required_cols = [group_col, 'search_pattern']
    if any(col not in df.columns for col in required_cols):
        return pd.DataFrame()

    base = (
        df.dropna(subset=required_cols)
        .groupby(required_cols, as_index=False)[['Percentage of people rescued', 'UAV flight time', 'AUC']]
        .mean()
        .rename(columns={
            'Percentage of people rescued': 'average_percentage_rescued',
            'UAV flight time': 'average_flight_time',
            'AUC': 'average_auc',
        })
    )

    f_metric_summary = build_f_metric_summary(df, required_cols)
    if not f_metric_summary.empty:
        base = base.merge(f_metric_summary, on=required_cols, how='left')

    output_columns = [group_col, 'search_pattern', 'average_percentage_rescued', 'average_flight_time']
    for f_col in ['F30', 'F50', 'F80']:
        metric_prefix = f_col.lower()
        unconditional_col = f'average_{metric_prefix}_time_unconditional'
        if unconditional_col in base.columns:
            output_columns.append(unconditional_col)

    output_columns.append('average_auc')

    base = base.assign(_method_rank=base['search_pattern'].apply(method_sort_rank))
    base = base.sort_values([group_col, '_method_rank', 'search_pattern']).drop(columns=['_method_rank']).reset_index(drop=True)
    return base[output_columns]

def save_plot(folder_path, file_name):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, file_name))
    plt.close()


def filter_by_numeric_values(df, column_name, values, atol=1e-9):
    if values is None:
        return df

    column_values = pd.to_numeric(df[column_name], errors='coerce')
    mask = np.zeros(len(df), dtype=bool)
    for value in values:
        mask |= np.isclose(column_values, float(value), rtol=0.0, atol=atol)

    return df[mask]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate experiment results and generate summaries/plots.')
    parser.add_argument('--results-csv', type=str, default='results.csv', help='Path to parsed results CSV file')
    parser.add_argument('--results-folder', type=str, default=None, help='Folder containing CSV files to merge and evaluate')
    parser.add_argument('--output-folder', type=str, default='results_eval', help='Directory to store evaluation outputs')
    parser.add_argument('--uav-altitudes', type=float, nargs='+', default=None, help='Filter evaluation to this list of UAV altitudes')
    parser.add_argument('--detection-thresholds', type=float, nargs='+', default=None, help='Filter evaluation to this list of detection thresholds')
    parser.add_argument('--wind-speeds', type=float, nargs='+', default=None, help='Filter evaluation to this list of wind speeds (wind_mean)')
    args = parser.parse_args()
    apply_plot_style()

    if args.results_folder is not None:
        if not os.path.isdir(args.results_folder):
            print(f'Provided results folder does not exist: {args.results_folder}')
            sys.exit(1)
        results_df, loaded_csv_files = load_experiment_results_from_folder(args.results_folder)
        if not loaded_csv_files:
            print(f'No CSV files found in folder: {args.results_folder}')
            sys.exit(1)
        print(f'Loaded {len(loaded_csv_files)} CSV files from folder: {args.results_folder}')
    else:
        results_df = load_experiment_results(args.results_csv)

    if args.uav_altitudes is not None:
        if 'uav_altitude' not in results_df.columns:
            print('Column uav_altitude not found in results file.')
            sys.exit(1)
        results_df = filter_by_numeric_values(results_df, 'uav_altitude', args.uav_altitudes)

    if args.detection_thresholds is not None:
        if 'detection_threshold' not in results_df.columns:
            print('Column detection_threshold not found in results file.')
            sys.exit(1)
        results_df = filter_by_numeric_values(results_df, 'detection_threshold', args.detection_thresholds)

    if args.wind_speeds is not None:
        if 'wind_mean' not in results_df.columns:
            print('Column wind_mean not found in results file.')
            sys.exit(1)
        results_df = filter_by_numeric_values(results_df, 'wind_mean', args.wind_speeds)

    if results_df.empty:
        print('No experiments matched the provided filters.')
        sys.exit(0)

    global_flight_time_cap = pd.to_numeric(results_df['UAV flight time'], errors='coerce').max() if 'UAV flight time' in results_df.columns else None
    if pd.notna(global_flight_time_cap):
        results_df['AUC'] = results_df.apply(lambda row: compute_auc_after_start(row, flight_time_cap=global_flight_time_cap), axis=1)
    else:
        results_df['AUC'] = results_df.apply(compute_auc_after_start, axis=1)
    method_order, method_colors = build_method_order_and_colors(results_df)
    output_folder = args.output_folder
    os.makedirs(output_folder, exist_ok=True)
    csv_output_file = os.path.join(output_folder, 'average_performance.csv')

    print('\nNumber of experiments for each type of search pattern:')
    print(results_df['search_pattern'].value_counts())

    performance = results_df.groupby('search_pattern')[['Percentage of people rescued', 'UAV flight time']].mean()
    print('Performance of each search pattern:')
    print(performance)

    summary_df = build_average_performance(results_df, 'search_pattern')

    summary_df.to_csv(csv_output_file, index=False)
    print(f'\nSummary CSV saved to: {csv_output_file}')

    altitude_summary = build_group_method_summary(results_df, 'uav_altitude')
    if not altitude_summary.empty:
        altitude_csv = os.path.join(output_folder, 'average_performance_by_uav_altitude.csv')
        altitude_summary.to_csv(altitude_csv, index=False)
        print('\nAverage performance by UAV altitude and method:')
        print(altitude_summary)
        print(f'Saved to: {altitude_csv}')

    wind_summary = build_group_method_summary(results_df, 'wind_mean')
    if not wind_summary.empty:
        wind_csv = os.path.join(output_folder, 'average_performance_by_wind_speed.csv')
        wind_summary.to_csv(wind_csv, index=False)
        print('\nAverage performance by wind speed and method:')
        print(wind_summary)
        print(f'Saved to: {wind_csv}')

    current_summary = build_group_method_summary(results_df, 'current_mean')
    if not current_summary.empty:
        current_csv = os.path.join(output_folder, 'average_performance_by_current_speed.csv')
        current_summary.to_csv(current_csv, index=False)
        print('\nAverage performance by current speed and method:')
        print(current_summary)
        print(f'Saved to: {current_csv}')

    threshold_summary = build_group_method_summary(results_df, 'detection_threshold')
    if not threshold_summary.empty:
        threshold_csv = os.path.join(output_folder, 'average_performance_by_detection_threshold.csv')
        threshold_summary.to_csv(threshold_csv, index=False)
        print('\nAverage performance by detection threshold and method:')
        print(threshold_summary)
        print(f'Saved to: {threshold_csv}')

    thresholds = sorted(pd.to_numeric(results_df['detection_threshold'], errors='coerce').dropna().unique())

    for detection_threshold in thresholds:
        threshold_df = results_df[pd.to_numeric(results_df['detection_threshold'], errors='coerce') == detection_threshold]
        method_curves = {}

        methods_in_threshold = [m for m in method_order if m in set(threshold_df['search_pattern'].dropna().unique())]
        for search_pattern in methods_in_threshold:
            pattern_df = threshold_df[threshold_df['search_pattern'] == search_pattern]
            curves = []
            for _, row in pattern_df.iterrows():
                event_seconds = row.get('found_seconds_after_start', [])
                event_counts = row.get('found_people_at_second', [])

                if not isinstance(event_seconds, list) or not isinstance(event_counts, list):
                    continue
                if len(event_seconds) != len(event_counts):
                    continue

                uav_flight_time = row.get('UAV flight time', float('nan'))
                curve_len = int(max(event_seconds) + 1) if len(event_seconds) > 0 else 1
                if pd.notna(uav_flight_time):
                    curve_len = max(curve_len, int(uav_flight_time) + 1)

                per_second_found = [0] * curve_len
                for second_after_start, people_found in zip(event_seconds, event_counts):
                    second_idx = int(second_after_start)
                    if 0 <= second_idx < curve_len:
                        per_second_found[second_idx] += int(people_found)

                cumulative_curve = pd.Series(per_second_found).cumsum().tolist()
                curves.append(cumulative_curve)

            if not curves:
                continue

            max_len = max(len(curve) for curve in curves)
            padded_curves = []
            for curve in curves:
                if len(curve) < max_len:
                    curve = curve + [curve[-1]] * (max_len - len(curve))
                padded_curves.append(curve)

            method_curves[search_pattern] = pd.Series(padded_curves).apply(pd.Series).mean(axis=0).tolist()

        if not method_curves:
            continue

        plt.figure(figsize=(20, 8))
        method_handles = {}
        for search_pattern in methods_in_threshold:
            if search_pattern not in method_curves:
                continue
            avg_curve = method_curves[search_pattern]
            color = method_colors.get(search_pattern)
            line, = plt.plot(
                range(len(avg_curve)),
                avg_curve,
                label=method_display_name(search_pattern),
                color=color,
                linestyle=method_line_style(search_pattern),
                linewidth=2.5
            )
            method_handles[search_pattern] = line

        plt.xlabel('Time (s)')
        plt.ylabel('People saved (%)')
        plt.ylim(0, 100)
        ordered_handles = [method_handles[m] for m in methods_in_threshold if m in method_handles]
        ordered_labels = [method_display_name(m) for m in methods_in_threshold if m in method_handles]
        plt.legend(ordered_handles, ordered_labels, loc='upper left')
        threshold_label = str(detection_threshold).replace('.', '_')
        save_plot(output_folder, f'average_saved_people_after_start_threshold_{threshold_label}.pdf')

