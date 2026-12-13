import numpy as np

class WeatherElement():
    def __init__(self, speed_mean: float, speed_std: float, direction_mean: float, direction_std: float):
        self.speed_mean = speed_mean
        self.speed_std = speed_std
        self.direction_mean = direction_mean
        self.direction_std = direction_std

    def sample(self):
        speed = np.random.normal(self.speed_mean, self.speed_std)
        direction = np.random.normal(self.direction_mean, self.direction_std)
        return speed, direction

class Wind(WeatherElement):
    def __init__(self, speed_mean=0, speed_std=0, direction_mean=0, direction_std=0):
        super().__init__(speed_mean, speed_std, direction_mean, direction_std)

    def __str__(self) -> str:
        return f"Wind with speed mean {self.speed_mean} and direction mean {self.direction_mean}"

class Current(WeatherElement):
    def __init__(self, speed_mean=0, speed_std=0, direction_mean=0, direction_std=0):
        super().__init__(speed_mean, speed_std, direction_mean, direction_std)

    def __str__(self) -> str:
        return f"Current with speed mean {self.speed_mean} and direction mean {self.direction_mean}"

