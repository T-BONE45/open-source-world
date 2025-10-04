"""
Fictional Jet Autopilot Simulator (SAFE & Educational)

- Very simplified 2D point-mass aircraft model (not a real flight dynamics model).
- States: x (forward), z (altitude), V (speed), heading (psi), pitch (theta).
- Controls (abstract): throttle (affects acceleration), elevator_cmd (affects pitch rate),
  rudder_cmd (affects heading rate).
- Two PID controllers: altitude hold and heading hold.
- WARNING: Do NOT use for real aircraft or real hardware. This is a toy simulation.

Dependencies: numpy, matplotlib
Run: python jet_autopilot_sim.py
"""

import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
dt = 0.05            # time step (s)
T = 200.0            # total time (s)
steps = int(T / dt)
times = np.linspace(0, T, steps)

# --- Simplified aircraft parameters (entirely abstract) ---
mass = 10000.0       # arbitrary mass unit
max_thrust = 200000.0  # arbitrary thrust units
drag_coeff = 0.02
lift_coeff = 0.3
gravity = 9.81

# --- Initial state ---
x = 0.0              # forward distance
z = 1000.0           # altitude (m)
V = 80.0             # speed (m/s)
psi = 0.0            # heading (rad)
theta = 0.0          # pitch (rad)

# Desired profile
def desired_altitude(t):
    # climb to 3000m at t=20s; hold, then descend after 120s
    if t < 20:
        return 1000.0
    elif t < 80:
        return 3000.0
    elif t < 140:
        return 3000.0
    else:
        return 1500.0

def desired_heading(t):
    # change heading from 0 to 30 degrees at t=60s
    if t < 60:
        return np.deg2rad(0.0)
    elif t < 120:
        return np.deg2rad(30.0)
    else:
        return np.deg2rad(-10.0)

# --- PID controller classes ---
class PID:
    def __init__(self, kp, ki, kd, out_min=None, out_max=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.int = 0.0
        self.prev = None
        self.out_min = out_min
        self.out_max = out_max

    def reset(self):
        self.int = 0.0
        self.prev = None

    def update(self, error, dt):
        self.int += error * dt
        der = 0.0 if self.prev is None else (error - self.prev) / dt
        self.prev = error
        out = self.kp * error + self.ki * self.int + self.kd * der
        if self.out_min is not None: out = max(self.out_min, out)
        if self.out_max is not None: out = min(self.out_max, out)
        return out

# --- Controllers (tuned for this toy sim) ---
alt_pid = PID(kp=0.005, ki=0.0008, kd=0.002, out_min=-0.3, out_max=0.3)  # elevator command (rad)
heading_pid = PID(kp=1.0, ki=0.01, kd=0.3, out_min=-0.02, out_max=0.02)  # rudder command (rad/s)
speed_pid = PID(kp=100.0, ki=10.0, kd=50.0, out_min=0.0, out_max=1.0)    # throttle command (0..1)

# Desired speed schedule (simple)
def desired_speed(t):
    if t < 30:
        return 90.0
    elif t < 120:
        return 200.0
    else:
        return 150.0

# Data logs
log = {
    't': [],
    'x': [], 'z': [], 'V': [], 'psi': [], 'theta': [],
    'alt_cmd': [], 'hdg_cmd': [], 'throttle': [],
    'elevator': [], 'rudder': []
}

for i, t in enumerate(times):
    alt_cmd = desired_altitude(t)
    hdg_cmd = desired_heading(t)
    spd_cmd = desired_speed(t)

    # Errors
    alt_error = alt_cmd - z
    # heading error: wrap to [-pi, pi]
    hdg_error = (hdg_cmd - psi + np.pi) % (2*np.pi) - np.pi
    spd_error = spd_cmd - V

    # Controller outputs (abstract commands)
    elevator_cmd = alt_pid.update(alt_error, dt)   # affects pitch rate
    rudder_cmd = heading_pid.update(hdg_error, dt) # affects yaw/heading rate
    throttle_cmd = speed_pid.update(spd_error, dt) # 0..1 fraction

    # --- Simplified dynamics (fictional & approximate) ---
    # Thrust and acceleration along body-forward axis
    thrust = throttle_cmd * max_thrust
    drag = drag_coeff * V**2
    accel = (thrust - drag) / mass  # forward acceleration (m/s^2)

    # Lift (very simplified) -> helps keep altitude when V*theta large
    lift = lift_coeff * V * np.sin(theta)  # abstract lift term
    vertical_accel = (lift - mass * gravity) / mass  # net vertical accel (m/s^2)

    # Update speeds and positions
    V += accel * dt
    # bound speed to positive
    V = max(1.0, V)

    # Heading change due to rudder (very simplified)
    psi += rudder_cmd * dt * (V / 100.0)  # faster airspeed -> more yaw effect
    # pitch rate due to elevator
    theta += elevator_cmd * dt
    # limit pitch to reasonable toy bounds
    theta = np.clip(theta, np.deg2rad(-20), np.deg2rad(20))

    # update position (project forward with heading and altitude change)
    dx = V * np.cos(psi) * dt
    dz = (V * np.sin(theta) + vertical_accel * dt) * dt  # approximate vertical displacement
    x += dx
    z += dz
    # prevent going below ground
    if z < 0:
        z = 0
        V = max(1.0, V * 0.8)  # crude bounce / deceleration

    # log
    log['t'].append(t)
    log['x'].append(x)
    log['z'].append(z)
    log['V'].append(V)
    log['psi'].append(np.rad2deg(psi))
    log['theta'].append(np.rad2deg(theta))
    log['alt_cmd'].append(alt_cmd)
    log['hdg_cmd'].append(np.rad2deg(hdg_cmd))
    log['throttle'].append(throttle_cmd)
    log['elevator'].append(np.rad2deg(elevator_cmd))
    log['rudder'].append(np.rad2deg(rudder_cmd))

# --- Plotting results ---
plt.figure(figsize=(12,10))

plt.subplot(3,1,1)
plt.plot(log['t'], log['z'], label='Altitude (m)')
plt.plot(log['t'], log['alt_cmd'], '--', label='Altitude Cmd')
plt.ylabel('Altitude (m)')
plt.legend()
plt.grid(True)

plt.subplot(3,1,2)
plt.plot(log['t'], log['V'], label='Speed (m/s)')
plt.plot(log['t'], log['throttle'], '--', label='Throttle (0..1)')
plt.ylabel('Speed / Throttle')
plt.legend()
plt.grid(True)

plt.subplot(3,1,3)
plt.plot(log['t'], log['psi'], label='Heading (deg)')
plt.plot(log['t'], log['hdg_cmd'], '--', label='Heading Cmd (deg)')
plt.ylabel('Heading (deg)')
plt.xlabel('Time (s)')
plt.legend()
plt.grid(True)

plt.suptitle('Fictional Jet Autopilot Simulation (Educational Only)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
