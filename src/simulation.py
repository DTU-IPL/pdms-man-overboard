import csv
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from .agent import UAV
from .config import Configuration
from .people import Person
from .weather import Wind, Current

class Simulation():
    def __init__(
            self,
            config: Configuration,
        ) -> None:

        self.config = config
        np.random.seed(config.seed)

        self.time = 0
        self.n_people = config.num_people
        self.simulation_time = config.sim_duration
        self.visualize_time = config.visualize_time
        self.plot = config.visualize
        self.people = []
        self.saved_people = []
        self.people_rescued = 0
        self.percentage_people_rescued = 0
        self.uav_flight_time = 0

        self.wind_mean = config.wind_mean
        self.wind_std = config.wind_std
        self.wind_direction_mean = config.wind_direction_mean
        self.wind_direction_std = config.wind_direction_std

        self.current_mean = config.current_mean
        self.current_std = config.current_std
        self.current_direction_mean = config.current_direction_mean
        self.current_direction_std = config.current_direction_std

        self.wind = Wind(speed_mean=self.wind_mean, speed_std=self.wind_std, direction_mean=self.wind_direction_mean, direction_std=self.wind_direction_std)
        self.current = Current(speed_mean=self.current_mean, speed_std=self.current_std, direction_mean=self.current_direction_mean, direction_std=self.current_direction_std)

        self.uav = UAV(config)

        if self.plot:
            self.init_figure()

    def init_figure(self):
        plt.ion()
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel('X Position')
        self.ax.set_ylabel('Y Position')
        self.ax.set_title('2D Particle Motion with Complex Velocity Model')

    def simulate(self):
        self.people = self.spawn_people()

        for sec in range(self.simulation_time):
            for person in self.people:
                person.calculate_drift(self.wind, self.current, dt=1.0)

            self.uav.update_estimation()

            prev_people = len(self.people)
            if sec > self.uav.start_time:
                self.uav.search(self.people)
            saved_people = prev_people - len(self.people)
            self.saved_people.append([saved_people, sec])

            if len(self.people) == 0:
                return 1

            if self.plot:
                self.visualize(sec)

            self.time = sec

            if self.uav.search_done:
                return 1

        return 1

    def spawn_people(self):
        people = []
        for _ in range(self.n_people):
            people.append(Person(self.config))

        return people

    def visualize(self, sec):
        self.ax.clear()
        x_min, x_max, y_min, y_max = self.get_visualization_limits()
        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, y_max)

        self.plot_positions()
        self.plot_covariance_ellipse()
        self.plot_uav(sec)
        self.plot_points_ellipse(sec)

        plt.draw()
        # matplotlib treats a pause <= 0 as "wait forever".
        plt.pause(max(self.visualize_time, 1e-3))

    def get_visualization_limits(self):
        positions = [person.trajectory.position for person in self.people]

        x = [position.x for position in positions]
        y = [position.y for position in positions]

        x_min = min(x) - 10
        x_max = max(x) + 10
        y_min = min(y) - 10
        y_max = max(y) + 10

        x_min = min(x_min, self.uav.trajectory.position.x - 10)
        x_max = max(x_max, self.uav.trajectory.position.x + 10)
        y_min = min(y_min, self.uav.trajectory.position.y - 10)
        y_max = max(y_max, self.uav.trajectory.position.y + 10)

        return x_min, x_max, y_min, y_max

    def plot_positions(self):
        positions = [person.trajectory.position for person in self.people]

        x = [position.x for position in positions]
        y = [position.y for position in positions]

        self.ax.scatter(x, y, color='blue', marker=".")

    def plot_covariance_ellipse(self):
        self.uav.plot_covariance_ellipse(self.ax)

    def plot_uav(self, sec):
        self.uav.plot_position(self.ax)
        if sec > self.uav.start_time:
            self.uav.plot_next_position(self.ax)

    def plot_points_ellipse(self, sec):
        if sec > self.uav.start_time:
            self.uav.search_pattern.plot_points(self.ax)

    def diagnostics(self, verbose=None):
        self.people_rescued = self.n_people - len(self.people)
        self.percentage_people_rescued = 100 * self.people_rescued/self.n_people
        self.uav_flight_time = self.time - self.uav.start_time

        if verbose is None:
            verbose = getattr(self.config, 'verbosity', 1) >= 2

        if verbose:
            print("Simulation finished")
            print('Simulation diagnostics:')
            print(f"Number of people rescued: {self.people_rescued}")
            print(f"Percentage of people rescued: {self.percentage_people_rescued}%")
            print(f"Simulation time: {self.time}s")
            print(f"UAV flight time: {self.uav_flight_time}s")

    def save_diagnostics(self, folder_path):
        with open(os.path.join(folder_path, 'diagnostics.txt'), 'w') as f:
            f.write(f"Number of people rescued: {self.people_rescued}\n")
            f.write(f"Percentage of people rescued: {self.percentage_people_rescued}%\n")
            f.write(f"Simulation time: {self.time}s\n")
            f.write(f"UAV flight time: {self.uav_flight_time}s\n")

    def save_rescue_curve(self, folder_path):
        with open(os.path.join(folder_path, 'saved_people.csv'), 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(self.saved_people)

    def save_results(self):
        time_now = int(time.time_ns())
        folder_path = os.path.join(self.config.results_dir, f'{time_now}')

        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if self.config.log_save_config:
            self.config.save_config(folder_path)

        if self.config.log_save_uav_trajectory:
            self.uav.save_results(folder_path)

        if self.config.log_save_diagnostics:
            self.save_diagnostics(folder_path)

        if self.config.log_save_rescue_curve:
            self.save_rescue_curve(folder_path)

        return

    def print_simulation_parameters(self):
        print("Simulation information:\n")
        print(f"Simulation time: {self.simulation_time}s")
        print(f"Number of people: {self.n_people}")
        print(f"Wind: {self.wind}")
        print(f"Current: {self.current}")
        print("\n")
