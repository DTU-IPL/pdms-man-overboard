import numpy as np

class Camera():
    def __init__(self, config) -> None:
        self.fov_x_degrees = config.camera_fov_x
        self.fov_y_degrees = config.camera_fov_y
        self.fps = config.camera_fps
        self.detection_threshold = config.detection_threshold

        self.fov_x, self.fov_y = self.calculate_fov(config.uav_altitude)

    def calculate_fov(self, uav_altitude):
        fov_x = 2 * np.tan(np.radians(self.fov_x_degrees/2)) * uav_altitude
        fov_y = 2 * np.tan(np.radians(self.fov_y_degrees/2)) * uav_altitude

        return fov_x, fov_y

    def locate_people(self, people, uav_trajectory, time_per_indice):
        camera_points = None
        n_segments = len(time_per_indice)
        for i, time in enumerate(time_per_indice):
            camera_current_position = uav_trajectory.get_position(i - n_segments)
            camera_previous_position = uav_trajectory.get_position(i - n_segments - 1)
            frames = int(time * self.fps)
            if camera_points is None:
                camera_points = np.linspace(camera_previous_position, camera_current_position, frames)
            else:
                camera_points = np.concatenate((camera_points, np.linspace(camera_previous_position, camera_current_position, frames)), axis=0)

        survivors = []
        for person in people:
            person_current_position = person.trajectory.get_position(-1)
            person_previous_position = person.trajectory.get_position(-2)
            person_points = np.linspace(person_previous_position, person_current_position, self.fps)
            detected = False
            for camera_point, person_point in zip(camera_points, person_points):
                if self.is_in_fov(camera_point, person_point):
                    detected = np.random.random() < self.detection_threshold
                    break
            if not detected:
                survivors.append(person)

        # Simulation counts rescues from its own reference to this list.
        people[:] = survivors
        return people

    def is_in_fov(self, camera_point, person_point):
        x_min = camera_point[0] - self.fov_x/2
        x_max = camera_point[0] + self.fov_x/2
        y_min = camera_point[1] - self.fov_y/2
        y_max = camera_point[1] + self.fov_y/2

        if x_min <= person_point[0] <= x_max and y_min <= person_point[1] <= y_max:
            return True
        else:
            return False

    def __str__(self) -> str:
        return f"Camera with fov_x {self.fov_x} and fov_y {self.fov_y}"

