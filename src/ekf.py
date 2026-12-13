import numpy as np

class EKF():
    def __init__(self, x_dim=6, z_dim=4):
        self.x_dim = x_dim
        self.z_dim = z_dim
        self.cross = False

    def set_state_matrix(self, x):
        assert isinstance(x, np.ndarray) and x.shape == (self.x_dim,), f"x must be a numpy array with {self.x_dim} elements"
        self.x = x
        return 1

    def set_state_transition_matrix_cross_p(self, F):
        assert isinstance(F, np.ndarray) and F.shape == (self.x_dim, self.x_dim), f"F must be a numpy array with ({self.x_dim}, {self.x_dim}) elements"
        self.Fp = F
        return 1

    def set_state_transition_matrix_cross_n(self, F):
        assert isinstance(F, np.ndarray) and F.shape == (self.x_dim, self.x_dim), f"F must be a numpy array with ({self.x_dim}, {self.x_dim}) elements"
        self.Fn = F
        return 1

    def set_covariance_matrix(self, P):
        assert isinstance(P, np.ndarray) and P.shape == (self.x_dim, self.x_dim), f"P must be a numpy array with ({self.x_dim}, {self.x_dim}) elements"
        self.P = P
        return 1

    def set_process_noise_covariance(self, Q):
        assert isinstance(Q, np.ndarray) and Q.shape == (self.x_dim, self.x_dim), f"Q must be a numpy array with ({self.x_dim}, {self.x_dim}) elements"
        self.Q = Q
        return 1

    def set_measurement_transition_matrix(self, H):
        assert isinstance(H, np.ndarray) and H.shape == (self.z_dim, self.x_dim), f"H must be a numpy array with ({self.z_dim}, {self.x_dim}) elements"
        self.H = H
        return 1

    def set_measurement_noise_covariance(self, R):
        assert isinstance(R, np.ndarray) and R.shape == (self.z_dim, self.z_dim), f"H must be a numpy array with ({self.z_dim}, {self.z_dim}) elements"
        self.R = R
        return 1

    def fp(self, dt, theta_c_var, theta_w_var):
        """Positive crosswind transition function."""
        x, y, Vc, Vld, Vlc, theta_c, theta_w = self.x

        ec = np.exp(-theta_c_var / 2)
        ew = np.exp(-theta_w_var / 2)

        Vx = ec * Vc * np.sin(theta_c) + ew * (-Vlc * np.cos(theta_w) + Vld * np.sin(theta_w))
        Vy = ec * Vc * np.cos(theta_c) + ew * (Vld * np.cos(theta_w) + Vlc * np.sin(theta_w))

        x_new = x + Vx * dt
        y_new = y + Vy * dt

        return np.array([x_new, y_new, Vc, Vld, Vlc, theta_c, theta_w])

    def fn(self, dt, theta_c_var, theta_w_var):
        """Negative crosswind transition function."""
        x, y, Vc, Vld, Vlc, theta_c, theta_w = self.x

        ec = np.exp(-theta_c_var / 2)
        ew = np.exp(-theta_w_var / 2)

        Vx = ec * Vc * np.sin(theta_c) + ew * (Vlc * np.cos(theta_w) + Vld * np.sin(theta_w))
        Vy = ec * Vc * np.cos(theta_c) + ew * (Vld * np.cos(theta_w) - Vlc * np.sin(theta_w))

        x_new = x + Vx * dt
        y_new = y + Vy * dt

        return np.array([x_new, y_new, Vc, Vld, Vlc, theta_c, theta_w])

    def predict(self, dt, theta_c_var, theta_w_var):
        if self.cross:
            self.x = self.fp(dt, theta_c_var, theta_w_var)
            self.Fp = F_jacobian_p(self.x, dt, theta_c_var, theta_w_var)
            self.P = self.Fp@self.P@self.Fp.T + self.Q
            self.cross = False
        else:
            self.x = self.fn(dt, theta_c_var, theta_w_var)
            self.Fn = F_jacobian_n(self.x, dt, theta_c_var, theta_w_var)
            self.P = self.Fn@self.P@self.Fn.T + self.Q
            self.cross = True

    def update(self, z):
        z_pred = self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - z_pred)
        self.P = (np.eye(self.P.shape[0]) - K @ self.H) @ self.P

def F_jacobian_p(state, dt, theta_c_var=0, theta_w_var=0):
    """Jacobian of the positive crosswind transition function."""
    x, y, Vc, Vld, Vlc, thetac, theta_w = state

    ec = np.exp(-theta_c_var / 2)
    ew = np.exp(-theta_w_var / 2)

    J = np.zeros((7, 7))

    J[0, 0] = 1
    J[0, 2] = ec * np.sin(thetac) * dt
    J[0, 3] = ew * np.sin(theta_w) * dt
    J[0, 4] = -ew * np.cos(theta_w) * dt
    J[0, 5] = ec * Vc * np.cos(thetac) * dt
    J[0, 6] = ew * (Vlc * np.sin(theta_w) + Vld * np.cos(theta_w)) * dt

    J[1, 1] = 1
    J[1, 2] = ec * np.cos(thetac) * dt
    J[1, 3] = ew * np.cos(theta_w) * dt
    J[1, 4] = ew * np.sin(theta_w) * dt
    J[1, 5] = -ec * Vc * np.sin(thetac) * dt
    J[1, 6] = ew * (-Vld * np.sin(theta_w) + Vlc * np.cos(theta_w)) * dt

    J[2, 2] = 1
    J[3, 3] = 1
    J[4, 4] = 1
    J[5, 5] = 1
    J[6, 6] = 1

    return J

def F_jacobian_n(state, dt, theta_c_var=0, theta_w_var=0):
    """Jacobian of the negative crosswind transition function."""
    x, y, Vc, Vld, Vlc, thetac, theta_w = state

    ec = np.exp(-theta_c_var / 2)
    ew = np.exp(-theta_w_var / 2)

    J = np.zeros((7, 7))

    J[0, 0] = 1
    J[0, 2] = ec * np.sin(thetac) * dt
    J[0, 3] = ew * np.sin(theta_w) * dt
    J[0, 4] = ew * np.cos(theta_w) * dt
    J[0, 5] = ec * Vc * np.cos(thetac) * dt
    J[0, 6] = ew * (-Vlc * np.sin(theta_w) + Vld * np.cos(theta_w)) * dt

    J[1, 1] = 1
    J[1, 2] = ec * np.cos(thetac) * dt
    J[1, 3] = ew * np.cos(theta_w) * dt
    J[1, 4] = -ew * np.sin(theta_w) * dt
    J[1, 5] = -ec * Vc * np.sin(thetac) * dt
    J[1, 6] = ew * (-Vld * np.sin(theta_w) - Vlc * np.cos(theta_w)) * dt

    J[2, 2] = 1
    J[3, 3] = 1
    J[4, 4] = 1
    J[5, 5] = 1
    J[6, 6] = 1

    return J

def H_jacobian():
    H = np.zeros((5, 7))
    H[0, 2] = 1
    H[1, 3] = 1
    H[2, 4] = 1
    H[3, 5] = 1
    H[4, 6] = 1

    return H
