# optimization/pso_optimizer.py
import numpy as np
from multiprocessing import Pool, cpu_count
from optimization.evaluate_model import evaluate_params
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from optimization.evaluate_model import evaluate_params


OUT_JSON = "optimization/best_params.json"

def _clip(x, low, high):
    return np.minimum(np.maximum(x, low), high)

def pso_optimize(pop_size=12, iters=12, n_jobs=3):
    low = np.array([10, 0])
    high = np.array([500, 100])
    dim = 2
    w, c1, c2 = 0.6, 1.2, 1.2

    positions = np.random.uniform(low, high, (pop_size, dim))
    velocities = np.zeros((pop_size, dim))
    personal_best_pos = positions.copy()
    personal_best_score = np.full((pop_size,), -np.inf)
    global_best_pos = None
    global_best_score = -np.inf

    for it in range(iters):
        particles = [tuple(pos) for pos in positions]
        with Pool(processes=n_jobs) as p:
            scores = p.map(evaluate_params, particles)
        scores = np.array(scores)

        improved = scores > personal_best_score
        personal_best_score[improved] = scores[improved]
        personal_best_pos[improved] = positions[improved]

        idx = np.argmax(personal_best_score)
        if personal_best_score[idx] > global_best_score:
            global_best_score = personal_best_score[idx]
            global_best_pos = personal_best_pos[idx].copy()

        print(f"[PSO] Iter {it+1}/{iters} - best_acc={global_best_score:.4f}")

        r1 = np.random.rand(pop_size, dim)
        r2 = np.random.rand(pop_size, dim)
        velocities = w*velocities + c1*r1*(personal_best_pos - positions) + c2*r2*(global_best_pos - positions)
        positions = positions + velocities
        positions = _clip(positions, low, high)

    n_estimators = int(round(global_best_pos[0]))
    max_depth_raw = int(round(global_best_pos[1]))
    max_depth = None if max_depth_raw <= 0 else max(1, max_depth_raw)

    best = {"n_estimators": n_estimators, "max_depth": max_depth, "accuracy": float(global_best_score)}
    os.makedirs("optimization", exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(best, f, indent=2)
    print("PSO finished. Best:", best)
    return best

if __name__ == "__main__":
    pso_optimize(pop_size=12, iters=12, n_jobs=3)
