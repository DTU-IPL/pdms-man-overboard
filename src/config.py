import os

import yaml

class Configuration():
    def __init__(self, args) -> None:
        config = {}
        if args.config:
            config = self.load_config(args.config)
            print(f"Loaded config from {args.config}")

        self.num_people = args.num_people if args.num_people is not None else config.get('num_people', 100)
        self.sim_duration = args.sim_duration if args.sim_duration is not None else config.get('sim_duration', 600)
        self.visualize = args.visualize if args.visualize is not None else config.get('visualize', False)
        self.visualize_time = args.visualize_time if args.visualize_time is not None else config.get('visualize_time', 0.1)
        self.results_dir = args.results_dir if hasattr(args, 'results_dir') and args.results_dir is not None else config.get('results_dir', 'results')
        self.verbosity = args.verbosity if hasattr(args, 'verbosity') and args.verbosity is not None else config.get('verbosity', 1)
        self.seed = args.seed if hasattr(args, 'seed') and args.seed is not None else config.get('seed', 42)

        self.ad = args.ad if args.ad is not None else config.get('ad', 0.0096)
        self.ac = args.ac if args.ac is not None else config.get('ac', 0.0054)
        self.bd = args.bd if args.bd is not None else config.get('bd', 0.0083)
        self.bcp = args.bcp if args.bcp is not None else config.get('bcp', 0.0067)

        dwstd_raw = config.get('dwstd', config.get('dw_std', 0.12))
        cwstd_raw = config.get('cwstd', config.get('cw_std', 0.094))

        self.dwstd = self._normalize_speed(dwstd_raw)
        self.cwstd = self._normalize_speed(cwstd_raw)

        self.wind_mean = args.wind_mean if args.wind_mean is not None else config.get('wind_mean', 15)
        self.wind_std = args.wind_std if args.wind_std is not None else config.get('wind_std', 3)
        self.wind_direction_mean = args.wind_direction_mean if args.wind_direction_mean is not None else config.get('wind_direction_mean', 0)
        self.wind_direction_std = args.wind_direction_std if args.wind_direction_std is not None else config.get('wind_direction_std', 0)

        self.current_mean = args.current_mean if args.current_mean is not None else config.get('current_mean', 0.5)
        self.current_std = args.current_std if args.current_std is not None else config.get('current_std', 0.1)
        self.current_direction_mean = args.current_direction_mean if args.current_direction_mean is not None else config.get('current_direction_mean', 0)
        self.current_direction_std = args.current_direction_std if args.current_direction_std is not None else config.get('current_direction_std', 0)

        self.uav_speed = args.uav_speed if args.uav_speed is not None else config.get('uav_speed', 20)
        self.uav_start_time = args.uav_start_time if args.uav_start_time is not None else config.get('uav_start_time', 120)
        self.search_pattern = args.search_pattern if args.search_pattern is not None else config.get('search_pattern', 'zigzag')
        self.uav_altitude = args.uav_altitude if args.uav_altitude is not None else config.get('uav_altitude', 10.)
        self.uav_battery_life = args.uav_battery_life if args.uav_battery_life is not None else config.get('uav_battery_life', 1800)

        self.camera_fov_x = args.camera_fov_x if args.camera_fov_x is not None else config.get('camera_fov_x', 60)
        self.camera_fov_y = args.camera_fov_y if args.camera_fov_y is not None else config.get('camera_fov_y', 60)
        self.camera_fps = args.camera_fps if args.camera_fps is not None else config.get('camera_fps', 30)

        self.detection_threshold = args.detection_threshold if args.detection_threshold is not None else config.get('detection_threshold', 0.9)

        self.n_std = args.n_std if args.n_std is not None else config.get('n_std', 4.0)

        self.ekf_q = args.ekf_q if args.ekf_q is not None else config.get('ekf_q', 4.0)
        self.ekf_r = args.ekf_r if args.ekf_r is not None else config.get('ekf_r', 1.0)

        logging_config = config.get('logging', {})
        self.log_save_config = logging_config.get('save_config', True)
        self.log_save_uav_trajectory = logging_config.get('save_uav_trajectory', False)
        self.log_save_diagnostics = logging_config.get('save_diagnostics', True)
        self.log_save_rescue_curve = logging_config.get('save_rescue_curve', True)

    @staticmethod
    def load_config(config_file):
        if not os.path.exists(config_file):
            raise FileNotFoundError(f"Config file not found: {config_file}")
        with open(config_file, 'r') as file:
            return yaml.safe_load(file)

    @staticmethod
    def _normalize_speed(value):
        """Normalize speed-like parameters to m/s (accepts m/s or cm/s-like inputs)."""
        speed = float(value)
        if abs(speed) > 2.0:
            speed = speed / 100.0
        return speed

    def save_config(self, folder_path):
        config = {
            'num_people': self.num_people,
            'sim_duration': self.sim_duration,
            'visualize': self.visualize,
            'results_dir': self.results_dir,
            'verbosity': self.verbosity,
            'seed': self.seed,
            'ad': self.ad,
            'ac': self.ac,
            'bd': self.bd,
            'bcp': self.bcp,
            'wind_mean': self.wind_mean,
            'wind_std': self.wind_std,
            'wind_direction_mean': self.wind_direction_mean,
            'wind_direction_std': self.wind_direction_std,
            'current_mean': self.current_mean,
            'current_std': self.current_std,
            'current_direction_mean': self.current_direction_mean,
            'current_direction_std': self.current_direction_std,
            'uav_speed': self.uav_speed,
            'uav_start_time': self.uav_start_time,
            'search_pattern': self.search_pattern,
            'uav_altitude': self.uav_altitude,
            'camera_fov_x': self.camera_fov_x,
            'camera_fov_y': self.camera_fov_y,
            'camera_fps': self.camera_fps,
            'n_std': self.n_std,
            'ekf_q': self.ekf_q,
            'ekf_r': self.ekf_r,
            'detection_threshold': self.detection_threshold,
            'dwstd': self.dwstd,
            'cwstd': self.cwstd,
            'logging': {
                'save_config': self.log_save_config,
                'save_uav_trajectory': self.log_save_uav_trajectory,
                'save_diagnostics': self.log_save_diagnostics,
                'save_rescue_curve': self.log_save_rescue_curve
            }
        }

        with open(os.path.join(folder_path, 'config.yaml'), 'w') as file:
            yaml.dump(config, file)
