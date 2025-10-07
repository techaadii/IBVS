import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

"""Camera Control using the Image based Visual Servoing"""
f = 800
cx, cy = 320, 240


# Target Points in 3d Space
P = np.array([[0.1, 0.1, 1.0],
              [-0.1, 0.1, 1.0],
              [-0.1, -0.1, 1.0],
              [0.1, -0.1, 1.0]])

# Desired points in pixel space
s_desired = np.array([[370, 290],
                      [270, 290],
                      [270, 190],
                      [370, 190]])

# Control parameters
lambda_gain = 0.8

dt = 0.05
frames = 150

# Data storage
errors = []
points_history = []
camera_pos = np.array([0.0, 0.0, 0.0])  # initial camera position

"""IBVS Simulaton setup"""
for step in range(frames):
    # Transform target points relative to camera
    P_cam = P - camera_pos  

    # Project to 2D (pinhole projection)
    s = (f * P_cam[:, :2] / P_cam[:, 2:3]) + np.array([cx, cy])
    points_history.append(s.copy())

    # Compute feature error
    e = (s - s_desired).reshape(-1, 1)
    errors.append(np.linalg.norm(e))

    # Build interaction matrix
    Ls = []
    for i in range(P_cam.shape[0]):
        u, v = s[i]
        Z = P_cam[i, 2]
        L = np.array([[-f/Z, 0, u/Z],
                      [0, -f/Z, v/Z]])
        Ls.append(L)
    Ls = np.vstack(Ls)

    # Camera velocity (control law)
    v = -lambda_gain * np.linalg.pinv(Ls) @ e

    # Update camera position
    camera_pos += v.flatten() * dt

    if np.linalg.norm(e) < 1:
        break

points_history = np.array(points_history)
print(f"Simulation completed in {len(points_history)} frames.")



fig, ax = plt.subplots()
ax.set_xlim(200, 440)
ax.set_ylim(340, 140)
ax.set_aspect('equal')
ax.invert_yaxis()
ax.set_title("IBVS Feature Point Convergence")

# Desired shape (static)
ax.plot(np.append(s_desired[:,0], s_desired[0,0]),
        np.append(s_desired[:,1], s_desired[0,1]),
        'g--', label='Desired shape')

# Initialize dynamic elements
points_plot, = ax.plot([], [], 'ro-', label='Current shape')
traj_plots = [ax.plot([], [], '-', lw=1, alpha=0.6)[0] for _ in range(4)]
ax.legend()

def init():
    points_plot.set_data([], [])
    for tr in traj_plots:
        tr.set_data([], [])
    return [points_plot] + traj_plots

def update(frame):
    s = points_history[frame]
    # connect points as a square
    points_plot.set_data(np.append(s[:,0], s[0,0]), np.append(s[:,1], s[0,1]))
    # draw trajectory for each point
    for i in range(4):
        traj = points_history[:frame+1, i, :]
        traj_plots[i].set_data(traj[:,0], traj[:,1])
    return [points_plot] + traj_plots

ani = animation.FuncAnimation(fig, update, frames=len(points_history),
                              init_func=init, interval=80, blit=True)
plt.show()


"""Plotting the Image Feature Error"""
plt.figure()
plt.plot(errors, 'b-', linewidth=2)
plt.title("Image Feature Error vs Time")
plt.xlabel("Frame")
plt.ylabel("Error Norm")
plt.grid(True)
plt.show()


"""Plotting the Motion Vectors of Image Features"""
plt.figure()
plt.title("Motion Vectors of Image Features")
plt.xlim(200, 440)
plt.ylim(340, 140)
plt.gca().invert_yaxis()
plt.gca().set_aspect('equal')

for i in range(1, len(points_history), 3):
    prev = points_history[i-1]
    curr = points_history[i]
    plt.quiver(prev[:,0], prev[:,1],
               curr[:,0]-prev[:,0],
               curr[:,1]-prev[:,1],
               angles='xy', scale_units='xy', scale=1, color='r', alpha=0.5)

plt.plot(np.append(s_desired[:,0], s_desired[0,0]),
         np.append(s_desired[:,1], s_desired[0,1]),
         'go--', label='Desired')
plt.legend()
plt.show()
ani.save('ibvs_animation.gif', writer='pillow', fps=15)
