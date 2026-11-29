"""Track E — Robotics & Intelligent Systems: Sampling-Based Motion Planning (RRT & PRM).

Demonstrates:
1. 2D Continuous Configuration Space [0, 10] x [0, 10] with circular obstacles.
2. Line-segment collision checker against obstacles.
3. Rapidly-exploring Random Tree (RRT) path generation.
4. Probabilistic Roadmap (PRM) graph construction + shortest path query.
5. Multi-seed planning success rate & path length comparison.
Note: Basic RRT is probabilistically complete but NOT asymptotically optimal (unlike RRT* or discrete grid A*).
"""

import heapq
import math
import numpy as np


OBSTACLES = [
    (3.5, 3.5, 1.3),
    (6.5, 6.2, 1.4),
    (5.0, 2.2, 0.9),
]
START = (0.8, 0.8)
GOAL = (9.2, 9.2)
BOUNDS = (0.0, 10.0)


def dist(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def is_point_free(p) -> bool:
    x, y = p
    if not (BOUNDS[0] <= x <= BOUNDS[1] and BOUNDS[0] <= y <= BOUNDS[1]):
        return False
    for ox, oy, r in OBSTACLES:
        if math.hypot(x - ox, y - oy) <= r + 0.15:
            return False
    return True


def is_segment_free(p1, p2, n_checks: int = 15) -> bool:
    for i in range(n_checks + 1):
        t = i / n_checks
        px = p1[0] + t * (p2[0] - p1[0])
        py = p1[1] + t * (p2[1] - p1[1])
        if not is_point_free((px, py)):
            return False
    return True


def path_length(path) -> float:
    return sum(dist(path[i], path[i + 1]) for i in range(len(path) - 1))


def plan_rrt(seed: int, max_iter: int = 450, step_size: float = 0.7):
    rng = np.random.default_rng(seed)
    nodes = [START]
    parents = {0: None}

    for _ in range(max_iter):
        sample = GOAL if rng.random() < 0.15 else (float(rng.uniform(0, 10)), float(rng.uniform(0, 10)))
        nearest_idx = min(range(len(nodes)), key=lambda i: dist(nodes[i], sample))
        nearest = nodes[nearest_idx]
        d = dist(nearest, sample)
        if d < 1e-6:
            continue
        step = min(step_size, d)
        new_pt = (
            nearest[0] + (sample[0] - nearest[0]) / d * step,
            nearest[1] + (sample[1] - nearest[1]) / d * step,
        )
        if is_segment_free(nearest, new_pt):
            new_idx = len(nodes)
            nodes.append(new_pt)
            parents[new_idx] = nearest_idx
            if dist(new_pt, GOAL) <= step_size and is_segment_free(new_pt, GOAL):
                goal_idx = len(nodes)
                nodes.append(GOAL)
                parents[goal_idx] = new_idx
                path = []
                cur = goal_idx
                while cur is not None:
                    path.append(nodes[cur])
                    cur = parents[cur]
                path.reverse()
                assert all(is_segment_free(path[i], path[i + 1]) for i in range(len(path) - 1))
                return True, path_length(path), len(nodes)
    return False, float("inf"), len(nodes)


def plan_prm(seed: int, n_samples: int = 90, k_radius: float = 2.6):
    rng = np.random.default_rng(seed)
    pts = [START, GOAL]
    while len(pts) < n_samples + 2:
        cand = (float(rng.uniform(0, 10)), float(rng.uniform(0, 10)))
        if is_point_free(cand):
            pts.append(cand)

    adj = {i: [] for i in range(len(pts))}
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = dist(pts[i], pts[j])
            if d <= k_radius and is_segment_free(pts[i], pts[j]):
                adj[i].append((j, d))
                adj[j].append((i, d))

    # Dijkstra on PRM roadmap
    pq = [(0.0, 0)]
    best = {0: 0.0}
    prev = {0: None}
    while pq:
        cost, u = heapq.heappop(pq)
        if u == 1:
            path = []
            cur = 1
            while cur is not None:
                path.append(pts[cur])
                cur = prev[cur]
            path.reverse()
            return True, path_length(path), len(pts)
        if cost > best.get(u, float("inf")):
            continue
        for v, w in adj[u]:
            if cost + w < best.get(v, float("inf")):
                best[v] = cost + w
                prev[v] = u
                heapq.heappush(pq, (cost + w, v))
    return False, float("inf"), len(pts)


def main():
    print("=== TRACK E: CONTINUOUS MOTION PLANNING (RRT & PRM) ===")
    seeds = [10, 20, 30, 40, 50]
    rrt_ok, rrt_lens = 0, []
    prm_ok, prm_lens = 0, []
    for s in seeds:
        ok_r, len_r, _ = plan_rrt(s)
        ok_p, len_p, _ = plan_prm(s)
        if ok_r:
            rrt_ok += 1
            rrt_lens.append(len_r)
        if ok_p:
            prm_ok += 1
            prm_lens.append(len_p)

    print(f"RRT (5 seeds) | Success Rate: {rrt_ok}/{len(seeds)} | Mean Path Length: {np.mean(rrt_lens):.2f} (not guaranteed optimal)")
    print(f"PRM (5 seeds) | Success Rate: {prm_ok}/{len(seeds)} | Mean Path Length: {np.mean(prm_lens):.2f}")
    print(f"Euclidean Lower Bound (no obstacles): {dist(START, GOAL):.2f}")


if __name__ == "__main__":
    main()
