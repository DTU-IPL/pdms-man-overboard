import math

import numpy as np

from .helpers import EllipseGrid

class SearchPattern():
    def __init__(self) -> None:
        self.type = None
        self.sorted_indices = None

    def update(self):
        raise NotImplementedError("Update method not implemented")

    def next(self):
        self.current_index += 1
        if self.current_index == self.num_points:
            return 0
        return 1

    def plot_points(self, ax):
        ax.scatter(self.points[0, :], self.points[1, :], color='black', s=5, marker='x')

    def __str__(self) -> str:
        return f"Search pattern {self.type}"

class Zigzag(SearchPattern):
    def __init__(self, uav, ellipse_start_x, ellipse_start_P) -> None:
        super().__init__()
        self.type = 'zigzag'
        self.camera = uav.camera
        self.forward_pass = True

        self.points = self.get_diameter_points(ellipse_start_x, ellipse_start_P, n_std=uav.n_std)
        self.sorted_indices = self.sort_indices()
        self.num_points = self.points.shape[1]
        self.current_index = 0

    def update(self, uav, ellipse_x, ellipse_P):
        prev_num_points = self.points.shape[1]
        self.points = self.get_diameter_points(ellipse_x, ellipse_P, n_std=uav.n_std)
        if len(self.points) != prev_num_points:
            self.sorted_indices = self.sort_indices()
            self.num_points = self.points.shape[1]
            self.current_index += self.num_points - prev_num_points

    def get_diameter_points(self, x, P, n_std=1.0):
        theta = np.linspace(0, 2 * np.pi, 100)
        circle = np.array([np.cos(theta), np.sin(theta)])
        ellipse = x[:, None] + np.linalg.cholesky(n_std**2 * P) @ circle

        y_min = np.min(ellipse[1, :])
        y_max = np.max(ellipse[1, :])

        n_lines = math.ceil((y_max - y_min) / self.camera.fov_y)

        y_lines = [y_min + i * self.camera.fov_y for i in range(n_lines)]

        intersections = []
        P_inv = np.linalg.inv(n_std**4 *P)

        for y in y_lines:
            a = P_inv[0, 0]
            b = 2 * P_inv[0, 1] * (y - x[1])
            c = P_inv[1, 1] * (y - x[1])**2 - (1 / n_std**2)

            discriminant = b**2 - 4 * a * c
            if discriminant >= 0:
                x1 = x[0] + (-b + np.sqrt(discriminant)) / (2 * a)
                x2 = x[0] + (-b - np.sqrt(discriminant)) / (2 * a)
                intersections.append((x1, y))
                intersections.append((x2, y))

        points = np.array(intersections).T

        return points

    def sort_indices(self):
        sorted_indices = [i for i in range(self.points.shape[1])]
        return sorted_indices

    def next(self):
        if self.forward_pass:
            self.current_index += 1
            if self.current_index == self.num_points:
                self.current_index -= 1
                self.forward_pass = False
        else:
            self.current_index -= 1
            if self.current_index == 0:
                self.current_index += 1
                self.forward_pass = True

        return 1

class Boustrophedon(SearchPattern):
    def __init__(self, uav, ellipse_start_x, ellipse_start_P) -> None:
        super().__init__()
        self.type = 'boustrophedon'
        self.camera = uav.camera
        self.forward_pass = True

        self.points = self.get_diameter_points(ellipse_start_x, ellipse_start_P, n_std=uav.n_std)
        self.num_points = self.points.shape[1]
        self.sorted_indices = self.sort_indices()
        self.current_index = 0

    def update(self, uav, ellipse_x, ellipse_P):
        prev_num_points = self.points.shape[1]
        self.points = self.get_diameter_points(ellipse_x, ellipse_P, n_std=uav.n_std)
        if len(self.points) != prev_num_points:
            self.sorted_indices = self.sort_indices()
            self.num_points = self.points.shape[1]

    def get_diameter_points(self, x, P, n_std=1.0):
        theta = np.linspace(0, 2 * np.pi, 100)
        circle = np.array([np.cos(theta), np.sin(theta)])
        ellipse = x[:, None] + np.linalg.cholesky(n_std**2 * P) @ circle

        y_min = np.min(ellipse[1, :])
        y_max = np.max(ellipse[1, :])

        n_lines = math.ceil((y_max - y_min) / self.camera.fov_y)

        y_lines = [y_min + i * self.camera.fov_y for i in range(n_lines)]

        intersections = []
        P_inv = np.linalg.inv(n_std**4 *P)

        for y in y_lines:
            a = P_inv[0, 0]
            b = 2 * P_inv[0, 1] * (y - x[1])
            c = P_inv[1, 1] * (y - x[1])**2 - (1 / n_std**2)

            discriminant = b**2 - 4 * a * c
            if discriminant >= 0:
                x1 = x[0] + (-b + np.sqrt(discriminant)) / (2 * a)
                x2 = x[0] + (-b - np.sqrt(discriminant)) / (2 * a)
                intersections.append((x1, y))
                intersections.append((x2, y))

        points = np.array(intersections).T

        return points

    def sort_indices(self):
        sorted_indices = [0]
        counter = 1
        while len(sorted_indices) < self.points.shape[1]:
            sorted_indices.append(counter)
            if len(sorted_indices) == self.points.shape[1]: break
            sorted_indices.append(counter + 2)

            counter += 1
            if len(sorted_indices) == self.points.shape[1]: break
            sorted_indices.append(counter)
            if len(sorted_indices) == self.points.shape[1]: break
            sorted_indices.append(counter + 2)
            counter += 3

        return sorted_indices

    def next(self):
        if self.forward_pass:
            self.current_index += 1
            if self.current_index == self.num_points:
                self.current_index -= 1
                self.forward_pass = False
        else:
            self.current_index -= 1
            if self.current_index == 0:
                self.current_index += 1
                self.forward_pass = True

        return 1

class Spiral(SearchPattern):
    def __init__(self, uav, ellipse_start_x, ellipse_start_P) -> None:
        super().__init__()
        self.type = 'spiral'
        self.camera = uav.camera

        self.points = self.get_spiral_points(ellipse_start_x, ellipse_start_P, n_std=uav.n_std)
        self.sorted_indices = self.sort_indices(ellipse_start_x)
        self.current_index = 0

    def update(self, uav, ellipse_x, ellipse_P):
        prev_num_points = self.points.shape[1]
        self.points = self.get_spiral_points(ellipse_x, ellipse_P, n_std=uav.n_std)
        if len(self.points) != prev_num_points:
            self.sorted_indices = self.sort_indices(ellipse_x)
            self.num_points = self.points.shape[1]
            if prev_num_points > self.num_points:
                self.current_index += self.num_points - prev_num_points

    def get_spiral_points(self, x, P, n_std=1.0):
        theta = np.linspace(0, 2 * np.pi, 100)
        circle = np.array([np.cos(theta), np.sin(theta)])
        ellipse = x[:, None] + np.linalg.cholesky(n_std**2 * P) @ circle

        y_min, y_max = np.min(ellipse[1, :]), np.max(ellipse[1, :])
        x_min, x_max = np.min(ellipse[0, :]), np.max(ellipse[0, :])

        n_lines_y = math.ceil((y_max - y_min) / self.camera.fov_y)
        n_lines_x = math.ceil((x_max - x_min) / self.camera.fov_x)

        y_lines = [y_min + i * self.camera.fov_y for i in range(n_lines_y)]
        x_lines = [x_min + i * self.camera.fov_x for i in range(n_lines_x)]

        valid_points = []

        P_inv = np.linalg.inv(n_std**2 * P)

        for y in y_lines:
            for x_val in x_lines:
                point = np.array([x_val, y])
                if (point - x).T @ P_inv @ (point - x) <= 1:
                    valid_points.append(point)

        return np.array(valid_points).T

    def sort_indices(self, center):
        distances = np.sqrt((self.points[0, :] - center[0])**2 + (self.points[1, :] - center[1])**2)
        groups = np.floor(distances / self.camera.fov_x)

        angles = np.arctan2(self.points[1, :] - center[1], self.points[0, :] - center[0])
        angles = (angles + 2 * np.pi) % (2 * np.pi)

        sorted_indices = np.lexsort((angles, groups))

        return sorted_indices

    def reset_index(self):
        self.current_index = 0

    def next(self):
        self.current_index += 1
        if self.current_index == self.num_points:
            self.reset_index()
        return 1

class ProbabilityInformedSearch(SearchPattern):
    def __init__(self, uav, ellipse_start_x, ellipse_start_P) -> None:
        super().__init__()
        self.type = 'pis'
        self.current_index = 0
        self.camera = uav.camera
        self.n_std = uav.n_std

        self.points = self.get_points(ellipse_start_x, ellipse_start_P, n_std=self.n_std)
        self.likelihood = self.gaussian_2d(ellipse_start_x, ellipse_start_P)
        self.sorted_indices = self.sort_indices(self.likelihood)
        self.absence_likelihood = np.ones_like(self.likelihood)

    def update(self, uav, ellipse_x, ellipse_P):
        self.points = self.get_points(ellipse_x, ellipse_P, n_std=self.n_std)
        self.likelihood = self.gaussian_2d(ellipse_x, ellipse_P)

        center = (ellipse_x[0] - uav.trajectory.position.x, ellipse_x[1] - uav.trajectory.position.y)
        self.absence_likelihood = self.bernoulli_square_likelihood(center=center, side_lengths=(self.camera.fov_x/2, self.camera.fov_y/2))

        posterior_unormalized = self.absence_likelihood * self.likelihood
        posterior_normalized = posterior_unormalized / np.sum(posterior_unormalized)

        self.sorted_indices = self.sort_indices(posterior_normalized)

        if posterior_normalized[self.sorted_indices[self.current_index]] == 1:
            self.current_index = 1

    def get_points(self, x, P, n_std=1.0):
        theta = np.linspace(0, 2 * np.pi, 100)
        circle = np.array([np.cos(theta), np.sin(theta)])
        ellipse = x[:, None] + np.linalg.cholesky(n_std**2 * P) @ circle

        y_min, y_max = np.min(ellipse[1, :]), np.max(ellipse[1, :])
        x_min, x_max = np.min(ellipse[0, :]), np.max(ellipse[0, :])

        n_lines_y = math.ceil((y_max - y_min) / self.camera.fov_y)
        n_lines_x = math.ceil((x_max - x_min) / self.camera.fov_x)

        y_lines = [y_min + i * self.camera.fov_y for i in range(n_lines_y)]
        x_lines = [x_min + i * self.camera.fov_x for i in range(n_lines_x)]

        valid_points = []

        P_inv = np.linalg.inv(n_std**2 * P)

        for y in y_lines:
            for x_val in x_lines:
                point = np.array([x_val, y])
                if (point - x).T @ P_inv @ (point - x) <= 1:
                    valid_points.append(point)

        self.num_points = len(valid_points)

        return np.array(valid_points).T

    def sort_indices(self, distribution):
        sorted_indices = np.argsort(distribution)[::-1]
        return sorted_indices

    def gaussian_2d(self, mu, cov):
        cov_inv = np.linalg.inv(cov)
        det_cov = np.linalg.det(cov)
        norm_const = 1 / (2 * np.pi * np.sqrt(det_cov))
        diff = self.points.T - mu
        exponent = -0.5 * np.sum(diff @ cov_inv * diff, axis=1)
        return norm_const * np.exp(exponent)

    def bernoulli_square_likelihood(self, center, side_lengths):
        x_min, x_max = center[0] - side_lengths[0] / 2, center[0] + side_lengths[0] / 2
        y_min, y_max = center[1] - side_lengths[1] / 2, center[1] + side_lengths[1] / 2

        in_square = (self.points[0] >= x_min) & (self.points[0] <= x_max) & (self.points[1] >= y_min) & (self.points[1] <= y_max)

        likelihood = np.ones_like(self.likelihood)
        likelihood[in_square] = 0

        return likelihood

class ImprovedProbabilityInformedSearch(SearchPattern):
    def __init__(self, uav, ellipse_start_x, ellipse_start_P) -> None:
        super().__init__()
        self.type = 'ipis'
        self.camera = uav.camera
        self.n_std = uav.n_std

        self.uav = uav
        self.last_ellipse_x = ellipse_start_x
        self.last_ellipse_P = ellipse_start_P
        self.ellipse_center = ellipse_start_x.copy()

        self.num_uav_positions = 0
        self.uav_relative_positions = self.get_uav_relative_points(ellipse_start_x, uav.trajectory)

        self.prev_top_nodes = None
        start_pos = np.array([uav.trajectory.position.x, uav.trajectory.position.y])
        self.replan(start_pos, ellipse_start_x, ellipse_start_P)

    def update(self, uav, ellipse_x, ellipse_P):
        self.uav = uav
        self.last_ellipse_x = ellipse_x
        self.last_ellipse_P = ellipse_P

        displacement = ellipse_x - self.ellipse_center
        self.points[0, :] += displacement[0]
        self.points[1, :] += displacement[1]

        self.ellipse_center = ellipse_x.copy()

        new_uav_relative_positions = self.get_uav_relative_points(ellipse_x, uav.trajectory)
        self.uav_relative_positions = np.concatenate((self.uav_relative_positions, new_uav_relative_positions), axis=1)

    def next(self):
        if self.current_index < self.points.shape[1]:
            current_pos = self.points[:, self.current_index]
            rel_pos = np.array([[self.ellipse_center[0] - current_pos[0]],
                                [self.ellipse_center[1] - current_pos[1]]])

            self.uav_relative_positions = np.concatenate((self.uav_relative_positions, rel_pos), axis=1)

        self.current_index += 1

        if self.current_index >= self.num_points:
            if self.num_points > 0:
                current_pos = self.points[:, self.current_index - 1]
            else:
                current_pos = np.array([self.uav.trajectory.position.x, self.uav.trajectory.position.y])

            self.replan(current_pos, self.last_ellipse_x, self.last_ellipse_P)

            self.current_index = 1

        return 1

    def replan(self, start_pos, ellipse_x, ellipse_P):
        grid_points = self.get_points(ellipse_x, ellipse_P, n_std=self.n_std)

        likelihood = self.gaussian_2d(grid_points, ellipse_x, ellipse_P)

        relative_points_for_absence = np.array([(ellipse_x[0] - p[0], ellipse_x[1] - p[1]) for p in grid_points.T]).T
        absence_likelihood = self.bernoulli_square_likelihood(relative_points_for_absence, side_lengths=(2.0*self.camera.fov_x, 2.0*self.camera.fov_y))

        posterior = absence_likelihood * likelihood

        ellipse_grid = EllipseGrid(self.camera)
        ellipse_grid.create_nodes(grid_points.T, posterior)

        sorted_nodes = sorted(ellipse_grid.nodes, key=lambda n: n.gravity, reverse=True)
        top_nodes = sorted_nodes[:2]

        full_path_nodes = []

        if top_nodes:
            path1 = ellipse_grid.a_star_search(top_nodes[0], top_nodes[1])
            full_path_nodes.extend(path1)

        if full_path_nodes:
            self.points = np.array([[node.x, node.y] for node in full_path_nodes]).T
        else:
            self.points = np.array([[start_pos[0]], [start_pos[1]]])

        if np.hypot(self.points[0, -1] - start_pos[0], self.points[1, -1] - start_pos[1]) < np.hypot(self.points[0, 0] - start_pos[0], self.points[1, 0] - start_pos[1]):
            self.points = self.points[:, ::-1]

        self.num_points = self.points.shape[1]
        self.sorted_indices = list(range(self.num_points))
        self.current_index = 0

    def get_points(self, x, P, n_std=1.0):
        theta = np.linspace(0, 2 * np.pi, 100)
        circle = np.array([np.cos(theta), np.sin(theta)])
        ellipse = x[:, None] + np.linalg.cholesky(n_std**2 * P) @ circle

        y_min, y_max = np.min(ellipse[1, :]), np.max(ellipse[1, :])
        x_min, x_max = np.min(ellipse[0, :]), np.max(ellipse[0, :])

        n_lines_y = math.ceil((y_max - y_min) / self.camera.fov_y)
        n_lines_x = math.ceil((x_max - x_min) / self.camera.fov_x)

        y_lines = [y_min + i * self.camera.fov_y for i in range(n_lines_y)]
        x_lines = [x_min + i * self.camera.fov_x for i in range(n_lines_x)]

        valid_points = []

        P_inv = np.linalg.inv(n_std**2 * P)

        for y in y_lines:
            for x_val in x_lines:
                point = np.array([x_val, y])
                if (point - x).T @ P_inv @ (point - x) <= 1:
                    valid_points.append(point)

        return np.array(valid_points).T

    def get_uav_relative_points(self, x_ellipse, trajectory):
        num_new_positions = len(trajectory.positions) - self.num_uav_positions
        new_positions = trajectory.positions[-num_new_positions:] if num_new_positions > 0 else []
        self.num_uav_positions = len(trajectory.positions)
        if len(new_positions) > 0:
            return np.array([(x_ellipse[0] - pos.x, x_ellipse[1] - pos.y) for pos in new_positions]).T
        else:
            return np.empty((2, 0))

    def gaussian_2d(self, points, mu, cov):
        cov_inv = np.linalg.inv(cov)
        det_cov = np.linalg.det(cov)
        norm_const = 1 / (2 * np.pi * np.sqrt(det_cov))
        diff = points.T - mu
        exponent = -0.5 * np.sum(diff @ cov_inv * diff, axis=1)
        return norm_const * np.exp(exponent)

    def bernoulli_square_likelihood(self, relative_points, side_lengths):

        likelihood = np.ones(relative_points.shape[1])

        for position in self.uav_relative_positions.T:
            x_min = position[0] - side_lengths[0] / 2
            x_max = position[0] + side_lengths[0] / 2
            y_min = position[1] - side_lengths[1] / 2
            y_max = position[1] + side_lengths[1] / 2

            in_square = (relative_points[0] >= x_min) & \
                        (relative_points[0] <= x_max) & \
                        (relative_points[1] >= y_min) & \
                        (relative_points[1] <= y_max)

            likelihood[in_square] = 0

        return likelihood
