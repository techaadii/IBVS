import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

"""Camera Control using the Image based Visual Servoing (IBVS) in 3D space"""
n_points = 4
np.random.seed(42)
target_points = np.array([
    [0.3, 0.2, 1],
    [0.4, -0.1, 1],
    [0.2, -0.2, 1],
    [0.1, 0.3, 1]
])
current_points = target_points + np.random.uniform(-0.2, 0.2, target_points.shape)

n_steps = 100
dt = 0.05
lambda_gain = 0.4

# Store trajectory for error plotting
errors = []

def ibvs_step(current, target):
    """IBVS control step using simple proportional control"""
    error = target - current
    velocity = lambda_gain * error
    current += velocity * dt
    return current, np.linalg.norm(error)


"""Creating the matplotlib setup"""
fig = plt.figure(figsize=(10, 5))

# Create two subplots: 3D animation and error plot
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
ax1.set_title("3D IBVS Simulation")
ax1.set_xlim(0, 0.6)
ax1.set_ylim(-0.4, 0.4)
ax1.set_zlim(0.8, 1.2)
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")

ax2 = fig.add_subplot(1, 2, 2)
ax2.set_title("Tracking Error Over Time")
ax2.set_xlabel("Step")
ax2.set_ylabel("Error Norm")
line_error, = ax2.plot([], [], 'r-', lw=2)
ax2.set_xlim(0, n_steps)
ax2.set_ylim(0, 0.5)

# Plot objects
scat_target = ax1.scatter(target_points[:, 0], target_points[:, 1], target_points[:, 2], c='green', s=50, label='Target')
scat_current = ax1.scatter(current_points[:, 0], current_points[:, 1], current_points[:, 2], c='red', s=50, label='Current')
ax1.legend()


def update(frame):
    global current_points
    current_points, err = ibvs_step(current_points, target_points)
    scat_current._offsets3d = (current_points[:, 0], current_points[:, 1], current_points[:, 2])
    errors.append(err)
    line_error.set_data(range(len(errors)), errors)
    return scat_current, line_error

"""Saving the animation and Setting up the animation"""
ani = FuncAnimation(fig, update, frames=n_steps, interval=100, blit=False)
plt.tight_layout()
plt.show()
