#!/usr/bin/env python3
"""
Generate a synthetic posteriordb data set for Dynamic IRT (small cohort).

Multiple examinees, irregular time gaps, ability trajectories from the
system equation, binary responses from the logistic observation model
+ item jitter.

Output:
  dynamic_irt_cohort.json
  dynamic_irt_cohort.json.zip
"""

import argparse
import hashlib
import json
import os
import zipfile
import numpy as np

NAME = "dynamic_irt_cohort"

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default=".", help="output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--N", type=int, default=5, help="number of examinees")
    p.add_argument("--T", type=int, default=15, help="testing days per examinee")
    p.add_argument("--S", type=int, default=2, help="tests per day")
    p.add_argument("--K", type=int, default=8, help="items per test")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sigma = 0.7333
    rho = 0.1180
    Tmax = 14

    # per-examinee true parameters
    c = rng.uniform(0.005, 0.025, size=args.N)
    phi = 25.0                     # shared
    theta0 = rng.normal(0.3, 0.4, size=args.N)

    # time gaps (same schedule for simplicity; can be made examinee-specific)
    base_gaps = np.array([1, 2, 1, 3, 1, 7, 1, 2, 14, 1, 3, 2, 1, 4, 2])[:args.T]
    delta = np.tile(base_gaps, (args.N, 1)).astype(float)
    delta_plus = np.minimum(delta, Tmax)

    # ability trajectories
    theta = np.zeros((args.N, args.T))
    for i in range(args.N):
        th = theta0[i]
        for t in range(args.T):
            mean = th + c[i] * (1 - rho * th) * delta_plus[i, t]
            var = (1.0 / phi) * delta_plus[i, t]
            th = rng.normal(mean, np.sqrt(var))
            theta[i, t] = th

    # nominal difficulties
    a = np.zeros((args.N, args.T, args.S))
    for i in range(args.N):
        for t in range(args.T):
            a[i, t, :] = theta[i, t] + rng.uniform(-0.3, 0.3, size=args.S)

    # binary responses
    X = np.zeros((args.N, args.T, args.S, args.K), dtype=int)
    for i in range(args.N):
        for t in range(args.T):
            for s in range(args.S):
                for k in range(args.K):
                    eps = rng.normal(0.0, sigma)
                    logit = theta[i, t] - a[i, t, s] + eps
                    p = 1.0 / (1.0 + np.exp(-logit))
                    X[i, t, s, k] = rng.binomial(1, p)

    data = {
        "N": args.N,
        "T": args.T,
        "S": args.S,
        "K": args.K,
        "delta": delta.tolist(),
        "delta_plus": delta_plus.tolist(),
        "a": a.tolist(),
        "X": X.tolist(),
        "sigma": sigma,
        "rho": rho,
        "Tmax": Tmax,
        "true_theta": theta.tolist(),
        "true_c": c.tolist(),
        "true_phi": phi,
        "true_theta0": theta0.tolist(),
    }

    payload = json.dumps(data, separators=(",", ":"))
    json_path = os.path.join(args.outdir, f"{NAME}.json")
    with open(json_path, "w") as f:
        f.write(payload)

    with zipfile.ZipFile(json_path + ".zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(json_path, arcname=f"{NAME}.json")

    print(f"N = {args.N}, T = {args.T}, S = {args.S}, K = {args.K}")
    print(f"Total items = {args.N * args.T * args.S * args.K}")
    print(f"Proportion correct = {X.mean():.3f}")
    print(f"Wrote {json_path} and {json_path}.zip")
    print(f"sha256(json) = {hashlib.sha256(payload.encode()).hexdigest()}")

if __name__ == "__main__":
    main()