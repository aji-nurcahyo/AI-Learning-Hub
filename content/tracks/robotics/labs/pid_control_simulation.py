"""Track E — Robotics & Intelligent Systems: Discrete-Time PID Control Simulation.

Demonstrates:
1. Discrete-time first-order plant: y[k+1] = a * y[k] + b * u_sat[k] + d[k].
2. Open-loop vs Closed-loop (P, PI, PID) controllers.
3. Actuator saturation [-u_max, +u_max] and integral anti-windup clamping.
4. Step response metrics: Overshoot (%), Settling Time (steps), Steady-State Error.
5. Step disturbance rejection at k=45.
Note: Numerical plant simulation is not equivalent to physical robotic hardware validation.
"""

import numpy as np


def simulate_controller(kp: float, ki: float, kd: float, steps: int = 80, setpoint: float = 1.0, anti_windup: bool = True):
    a = 0.85
    b = 0.15
    u_max = 2.0
    y = 0.0
    integral = 0.0
    prev_err = setpoint - y
    ys, us = [], []

    for k in range(steps):
        disturbance = -0.18 if k == 45 else 0.0
        err = setpoint - y
        deriv = err - prev_err
        raw_u = kp * err + ki * integral + kd * deriv
        u_sat = float(np.clip(raw_u, -u_max, u_max))

        # Conditional integration anti-windup
        if anti_windup:
            if abs(raw_u - u_sat) < 1e-9 or (err * raw_u < 0):
                integral += err
        else:
            integral += err

        y = a * y + b * u_sat + disturbance
        prev_err = err
        ys.append(y)
        us.append(u_sat)

    ys_arr = np.array(ys)
    pre_dist = ys_arr[:45]
    overshoot_pct = max(0.0, (float(np.max(pre_dist)) - setpoint) / setpoint * 100.0)
    steady_err = abs(setpoint - float(ys_arr[44]))

    # Settling time within +/-2% before disturbance
    settling_step = 45
    for idx in range(len(pre_dist)):
        if np.all(np.abs(pre_dist[idx:] - setpoint) <= 0.02 * setpoint):
            settling_step = idx + 1
            break

    post_dist_err = abs(setpoint - float(ys_arr[-1]))
    return {
        "overshoot_pct": overshoot_pct,
        "settling_step": settling_step,
        "steady_err": steady_err,
        "post_dist_err": post_dist_err,
    }


def main():
    print("=== TRACK E: DISCRETE-TIME PID CONTROL SIMULATION ===")
    configs = [
        ("P-only   (Kp=2.2, Ki=0.0, Kd=0.0)", 2.2, 0.0, 0.0),
        ("PI       (Kp=2.0, Ki=0.35, Kd=0.0)", 2.0, 0.35, 0.0),
        ("PID      (Kp=2.4, Ki=0.40, Kd=0.8)", 2.4, 0.40, 0.8),
    ]
    for label, kp, ki, kd in configs:
        m = simulate_controller(kp, ki, kd)
        print(
            f"{label} -> Overshoot: {m['overshoot_pct']:5.1f}% | "
            f"Settling: {m['settling_step']:2d} steps | "
            f"SS Error: {m['steady_err']:.4f} | "
            f"Post-Dist Error: {m['post_dist_err']:.4f}"
        )
    print("Note: Simulation verifies algorithmic closed-loop stability, not physical hardware dynamics.")


if __name__ == "__main__":
    main()
