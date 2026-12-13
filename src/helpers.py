import argparse

import numpy as np
from matplotlib.patches import Ellipse

def plot_covariance_ellipse(x, P, ax, n_std=1.0, facecolor='none', **kwargs):
    """Plot a covariance ellipse centered at x with covariance P."""
    eigvals, eigvecs = np.linalg.eigh(P[:2, :2])
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    theta = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(eigvals)
    ellipse = Ellipse(x[:2], width, height, angle=theta, facecolor=facecolor, **kwargs)

    ax.add_patch(ellipse)

def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

class Node:
    def __init__(self, x, y, gravity, g_cost=0, h_cost=0):
        self.x = x
        self.y = y
        self.gravity = gravity
        self.g_cost = g_cost
        self.h_cost = h_cost
        self.connection = None
        self.neighbors = []

    @property
    def f_cost(self):
        return self.g_cost + self.h_cost

    def set_connection(self, connection):
        self.connection = connection

class EllipseGrid:
    def __init__(self, camera):
        self.camera = camera
        self.nodes = []

    def create_nodes(self, grid_points, likelihood):
        for i, point in enumerate(grid_points):
            self.nodes.append(Node(point[0], point[1], likelihood[i]))

        for node in self.nodes:
            node.neighbors = self.get_neighbors(node, max_distance=self.camera.fov_x*1.5)

    def get_neighbors(self, current_node, max_distance):
        neighbors = []
        for node in self.nodes:
            if node == current_node:
                continue
            distance = np.sqrt((node.x - current_node.x)**2 + (node.y - current_node.y)**2)
            if distance <= max_distance:
                neighbors.append(node)
        return neighbors

    def heuristic(self, node, goal):
        return np.sqrt((node.x - goal.x)**2 + (node.y - goal.y)**2)

    def a_star_search(self, start, goal):
        to_search = [start]
        processed = []

        while to_search:
            current = to_search[0]
            for node in to_search:
                if node.f_cost < current.f_cost:
                    current = node

            processed.append(current)
            to_search.remove(current)

            if current == goal:
                path = []
                while current:
                    path.append(current)
                    current = current.connection
                return path

            neighbors = current.neighbors
            for neighbor in neighbors:
                if neighbor in processed:
                    continue

                in_search = True if neighbor in to_search else False

                cost_to_neighbor = current.g_cost + self.heuristic(current, neighbor)

                if not in_search or cost_to_neighbor < neighbor.g_cost:
                    neighbor.g_cost = cost_to_neighbor
                    neighbor.set_connection(current)

                    if not in_search:
                        neighbor.h_cost = self.heuristic(neighbor, goal)
                        to_search.append(neighbor)

        return []
