"""Chapter 06: Convex Optimization, Lagrange Multipliers & KKT Verification.

Demonstrates:
1. Convex quadratic function f(x) = 0.5 * x^T Q x + c^T x (Q positive definite).
2. Verifying convexity via eigenvalues of Hessian Q (> 0).
3. Analytical global optimum x* = -Q^{-1} c vs Numerical Gradient Descent.
4. Simple KKT inequality-constrained optimization worked example:
   min 0.5 * ((x1 - 3)^2 + (x2 - 2)^2)  s.t.  x1 + x2 <= 3.
"""

import numpy as np


def main():
    print("=== CHAPTER 06: CONVEX OPTIMIZATION & KKT VERIFICATION ===")
    # 1. Unconstrained strictly convex quadratic
    Q = np.array([[4.0, 1.0], [1.0, 3.0]])
    c = np.array([-6.0, -5.0])
    eigvals = np.linalg.eigvalsh(Q)
    assert np.all(eigvals > 0), "Q must be strictly positive definite!"
    print(f"[Convexity Check PASS] Hessian eigenvalues = {np.round(eigvals, 4)} > 0")

    x_star = -np.linalg.solve(Q, c)
    # Gradient Descent
    x = np.zeros(2)
    lr = 0.15
    for _ in range(120):
        grad = Q @ x + c
        x = x - lr * grad
    err = float(np.linalg.norm(x - x_star))
    assert err < 1e-6, f"GD did not converge to analytical optimum: err={err}"
    print(f"[Optimum Check PASS] Analytical x*={np.round(x_star, 5)}, GD x={np.round(x, 5)}, ||err||={err:.2e}")

    # 2. KKT Worked Example: min 0.5 * ((x1 - 3)^2 + (x2 - 2)^2) s.t. g(x) = x1 + x2 - 3 <= 0
    # Unconstrained optimum (3, 2) violates x1 + x2 <= 3 (3+2=5 > 3), so constraint is active!
    # Stationarity: x1 - 3 + lambda = 0, x2 - 2 + lambda = 0 => x1 = 3 - lambda, x2 = 2 - lambda
    # Primal feasibility active: (3 - lambda) + (2 - lambda) = 3 => 2*lambda = 2 => lambda* = 1.0
    lam_star = 1.0
    x_kkt = np.array([3.0 - lam_star, 2.0 - lam_star])  # [2.0, 1.0]
    g_val = float(x_kkt[0] + x_kkt[1] - 3.0)
    grad_lagrangian = np.array([x_kkt[0] - 3.0 + lam_star, x_kkt[1] - 2.0 + lam_star])
    assert lam_star >= 0.0 and abs(g_val) < 1e-9 and abs(lam_star * g_val) < 1e-9
    assert np.linalg.norm(grad_lagrangian) < 1e-9
    print(f"[KKT Check PASS] x_kkt={x_kkt.tolist()}, lambda*={lam_star}, g(x)={g_val:.1f}, ||grad L||=0.0")


if __name__ == "__main__":
    main()
