"""Physical parameters and defaults for upright pendulum regulation."""

# Point mass at the end of a massless rod with viscous pivot friction.
GRAVITY = 9.81       # m/s^2
LENGTH = 1.0         # m
DAMPING = 0.2        # N m s/rad
MASS_MIN = 0.8       # kg
MASS_NOMINAL = 1.0
MASS_MAX = 1.2
U_MIN = -8.0         # N m
U_MAX = 8.0

DT = 0.1
SIM_STEPS = 50
INITIAL_STATE = (0.20, 0.30)  # angle in rad, angular speed in rad/s

# All radii and state costs use the same scaled coordinates.
STATE_SCALE = (1.0, 3.0)
TOLERANCE = 0.02
TORQUE_WEIGHT = 0.005

# Feedback gains act on the physical state. The matrix acts on the scaled state.
KP = 20.0
KD = 6.0
TERMINAL_MATRIX = ((2.0, 1.0), (1.0, 2.0))
TERMINAL_LEVEL = 0.25
TERMINAL_WEIGHT = 1.0
HORIZON = 8
FTOL = 1e-10
MAXITER = 100

# Keep the feature scale fixed across the training coverage experiment.
FEATURE_SCALE = 0.45
REGULARIZATION = 1e-4
TRAIN_RADIUS = 0.45
TRAIN_SAMPLES = 100
TRAIN_SEED = 11
TEST_SEED = 2027
GRID_RADII = (0.10, 0.20, 0.25, 0.60)
GRID_MASSES = (MASS_MIN, 0.9, MASS_NOMINAL, 1.1, MASS_MAX)
TEST_REGIONS = (("core", 0.0, 0.25), ("outer", 0.45, 0.65))
