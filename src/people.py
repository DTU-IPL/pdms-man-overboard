import numpy as np

class Position():
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __str__(self) -> str:
        return f"Position with coordinates ({self.x}, {self.y})"

class Trajectory():
    def __init__(self, position=None) -> None:
        assert position is None or isinstance(position, Position), "position must be a Position object"
        self.position = position if position else Position(0, 0)
        self.positions = [self.position]

    def __str__(self) -> str:
        return f"Trajectory with position ({self.position.x}, {self.position.y})"

    def update_position(self, dx, dy):
        new_position = Position(self.position.x + dx, self.position.y + dy)
        self.positions.append(new_position)
        self.position = new_position

    def get_position(self, index):
        return np.array([self.positions[index].x, self.positions[index].y])

    def save_positions(self, file_path):
        with open(file_path, "w") as f:
            for position in self.positions:
                f.write(f"{position.x} {position.y}\n")

class Person():
    _particle_counter = 0

    def __init__(self, config) -> None:
        self.trajectory = Trajectory()

        self.orientation = Person._particle_counter % 2  # 0=right, 1=left
        Person._particle_counter += 1

        self.ad = config.ad
        self.ac = config.ac
        self.bd = config.bd
        self.bcp = config.bcp

        self._init_perturbations(config)

    def update_position(self, dx, dy):
        self.trajectory.update_position(dx, dy)

    def calculate_drift(self, wind, current, dt=1.0):
        """leeway_simulation drift calculation aligned with OpenDrift convention."""
        wind_speed, wind_direction = wind.sample()
        wind_dir_rad = np.radians(wind_direction)

        ld, lc = self.calculate_leeway(wind_speed)

        # Directions are meteorological/OpenDrift: 0=North, 90=East.
        sinth = np.sin(wind_dir_rad)
        costh = np.cos(wind_dir_rad)
        vx_leeway = ld * sinth - lc * costh
        vy_leeway = ld * costh + lc * sinth

        current_speed, current_direction = current.sample()
        current_dir_rad = np.radians(current_direction)
        vx_current = current_speed * np.sin(current_dir_rad)
        vy_current = current_speed * np.cos(current_dir_rad)

        self.update_position((vx_leeway + vx_current) * dt,
                             (vy_leeway + vy_current) * dt)

        self._check_jibe_leeway_sim(dt)

    def _check_jibe_leeway_sim(self, dt):
        """Probabilistic jibing: flips the crosswind side."""
        jibe_rate = -np.log(1 - self.jibe_prob_leeway) / 3600
        jp_per_timestep = 1 - np.exp(-jibe_rate * dt)

        if np.random.rand() < jp_per_timestep:
            self.orientation = 1 - self.orientation

    def _init_perturbations(self, config):
        """Draw the leeway perturbations once per particle, at seeding (like OpenDrift)."""
        self.eps_dw_leeway = np.random.randn() * config.dwstd
        self.eps_cw_leeway = np.random.randn() * config.cwstd

        self.jibe_prob_leeway = 0.50  # per hour, PIW

    def calculate_leeway(self, wind_speed):
        if self.orientation == 0:
            signed_ac = self.ac
            cw_offset = self.bcp
        else:
            signed_ac = -self.ac
            cw_offset = -self.bcp

        dw_offset = self.bd

        ld = ((self.ad + self.eps_dw_leeway / 20.0) * wind_speed + dw_offset + self.eps_dw_leeway / 2.0)
        lc = ((signed_ac + self.eps_cw_leeway / 20.0) * wind_speed + cw_offset + self.eps_cw_leeway / 2.0)

        return ld, lc

    def __str__(self) -> str:
        return f"Person with trajectory {self.trajectory}"
