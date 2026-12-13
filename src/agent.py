import os

import numpy as np

from .config import Configuration
from .ekf import EKF, H_jacobian, F_jacobian_n, F_jacobian_p
from .helpers import plot_covariance_ellipse
from .people import Position, Trajectory
from .search_patterns import Zigzag, Boustrophedon, Spiral, ProbabilityInformedSearch, ImprovedProbabilityInformedSearch
from .sensors import Camera

SEARCH_PATTERNS = {
    'zigzag': Zigzag,
    'boustrophedon': Boustrophedon,
    'spiral': Spiral,
    'pis': ProbabilityInformedSearch,
    'ipis': ImprovedProbabilityInformedSearch,
}

class UAV():
    def __init__(self, config:Configuration) -> None:
        if config.search_pattern not in SEARCH_PATTERNS:
            raise ValueError(f"Unknown search pattern '{config.search_pattern}'. Valid names: {', '.join(SEARCH_PATTERNS)}")
        self.speed = config.uav_speed
        self.trajectory = Trajectory()
        self.start_time = config.uav_start_time
        self.search_pattern = None
        self.config = config
        self.search_done = False
        self.n_std = config.n_std
        self.battery_life = config.uav_battery_life

        self.init_ekf(self.config)
        self.init_camera(self.config)

    def init_ekf(self, config):
        self.Vc = config.current_mean
        self.Vc_std = config.current_std
        self.Vc_var = self.Vc_std**2
        self.Vw = config.wind_mean
        self.Vw_std = config.wind_std
        self.Vw_var = self.Vw_std**2

        self.theta_c = config.current_direction_mean
        self.theta_c_std = config.current_direction_std
        self.theta_w = config.wind_direction_mean
        self.theta_w_std = config.wind_direction_std

        self.theta_c_rad = np.radians(self.theta_c)
        self.theta_c_rad_var = np.radians(self.theta_c_std)**2
        self.theta_w_rad = np.radians(self.theta_w)
        self.theta_w_rad_var = np.radians(self.theta_w_std)**2

        self.Vld = config.ad * self.Vw + config.bd
        self.Vlc = config.ac * self.Vw + config.bcp

        self.Vld_var = (config.ad * self.Vw_std) ** 2 + (config.dwstd ** 2) * (((10 + self.Vw) ** 2 + self.Vw_var) / 400)
        self.Vlc_var = (config.ac * self.Vw_std) ** 2 + (config.cwstd ** 2) * (((10 + self.Vw) ** 2 + self.Vw_var) / 400)

        self.dt = 1

        x = np.array([0, 0, self.Vc, self.Vld, self.Vlc, self.theta_c_rad, self.theta_w_rad])
        P = np.diag([0.1, 0.1, self.Vc_var, self.Vld_var, self.Vlc_var, self.theta_c_rad_var, self.theta_w_rad_var])
        Q = np.eye(7)*config.ekf_q
        H = H_jacobian()
        R = np.eye(5)*config.ekf_r

        self.ekf = EKF(x_dim=7, z_dim=5)
        self.ekf.set_state_matrix(x)
        self.ekf.set_state_transition_matrix_cross_n(F_jacobian_n(x, self.dt))
        self.ekf.set_state_transition_matrix_cross_p(F_jacobian_p(x, self.dt))
        self.ekf.set_covariance_matrix(P)
        self.ekf.set_process_noise_covariance(Q)
        self.ekf.set_measurement_transition_matrix(H)
        self.ekf.set_measurement_noise_covariance(R)

    def init_search_pattern(self, config):
        self.search_pattern = SEARCH_PATTERNS[config.search_pattern](self, self.ekf.x[:2], self.ekf.P[:2, :2])

    def init_camera(self, config):
        self.camera = Camera(config)

    def update_estimation(self):
        self.ekf.predict(self.dt, theta_c_var=self.theta_c_rad_var, theta_w_var=self.theta_w_rad_var)

        z = np.array([self.Vc, self.Vld, self.Vlc, self.theta_c_rad, self.theta_w_rad])
        self.ekf.update(z)

        return 1

    def search(self, people):
        if not self.search_pattern:
            self.init_search_pattern(self.config)
            self.next_position = Position(self.search_pattern.points[0, self.search_pattern.sorted_indices[self.search_pattern.current_index]], self.search_pattern.points[1, self.search_pattern.sorted_indices[self.search_pattern.current_index]])
            return 0

        self.search_pattern.update(self, self.ekf.x[:2], self.ekf.P[:2, :2])

        distance_left = self.speed*self.dt
        time_left = self.dt
        time_per_indice = []
        while distance_left > 0:
            self.next_position = Position(self.search_pattern.points[0, self.search_pattern.sorted_indices[self.search_pattern.current_index]], self.search_pattern.points[1, self.search_pattern.sorted_indices[self.search_pattern.current_index]])
            reached, distance_done, time_done = self.move_towards(time_left, self.next_position)

            time_per_indice.append(time_done)
            distance_left -= distance_done
            time_left -= time_done
            if reached:
                if not self.search_pattern.next():
                    self.search_done = True
                    return 0

        self.people = self.camera.locate_people(people, self.trajectory, time_per_indice)
        if len(self.people) == 0:
            self.search_done = True
            return 0

        self.battery_life -= 1
        if self.calculate_time_to_start() > self.battery_life:
            self.search_done = True
            return 0

        return 1

    def calculate_time_to_start(self, start_position=Position(0, 0)):
        dx = self.trajectory.position.x - start_position.x
        dy = self.trajectory.position.y - start_position.y
        distance = np.sqrt(dx**2 + dy**2)
        return distance / self.speed

    def move_towards(self, dt, final_position: Position):
        dx = final_position.x - self.trajectory.position.x
        dy = final_position.y - self.trajectory.position.y

        distance_done = np.sqrt(dx**2 + dy**2)
        if distance_done < self.speed*dt:
            self.trajectory.update_position(dx, dy)
            time_done = distance_done / self.speed
            return 1, distance_done, time_done
        else:
            self.trajectory.update_position(self.speed * dx / distance_done * dt, self.speed * dy / distance_done * dt)
            return 0, distance_done, dt

    def plot_covariance_ellipse(self, ax):
        plot_covariance_ellipse(self.ekf.x[:2], self.ekf.P[:2, :2], ax, n_std=self.n_std, facecolor='none', edgecolor='r')

    def plot_position(self, ax):
        ax.plot(self.trajectory.position.x, self.trajectory.position.y, 'go', markersize=5)

    def plot_next_position(self, ax):
        ax.plot(self.next_position.x, self.next_position.y, 'yo', markersize=5)

    def save_results(self, folder_path):
        file_path = os.path.join(folder_path, "uav_trajectory.txt")
        self.trajectory.save_positions(file_path)
