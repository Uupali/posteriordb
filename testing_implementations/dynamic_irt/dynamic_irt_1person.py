#!/usr/bin/env python3
"""
Generate a synthetic posteriordb data set for a minimal Dynamic IRT model
(single examinee).

Follows the structure of Wang, Berger & Burdick (2013):
- irregular time gaps
- ability evolution via the system equation
- logistic observation model with known nominal difficulties + item jitter

Output:
  dynamic_irt_1person.json
  dynamic_irt_1person.json.zip

Usage:
  python generate_dynamic_irt_1person.py
  python generate_dynamic_irt_1person.py --outdir out/ --seed 42
"""

import argparse
import hashlib
import json
import os
import zipfile
import numpy as np

NAME = "dynamic_irt_1person"

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default=".", help="output directory")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--T", type=int, default=12, help="number of testing days")
    p.add_argument("--S", type=int, default=2, help="tests/passages per day")
    p.add_argument("--K", type=int, default=8, help="items per test")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # --- hyperparameters (known / fixed for this synthetic instance) ---
    sigma = 0.7333          # item jitter SD (from MetaMetrics design)
    rho = 0.1180            # maturation factor
    Tmax = 14               # truncation for time gaps
    c = 0.015               # daily growth rate (true value used to generate)
    phi = 25.0              # system precision (true value)
    theta0 = 0.5            # initial ability (true value)

    # --- time gaps (irregular, realistic for school testing) ---
    # mix of short gaps and a few longer ones (including one "vacation")
    base_gaps = np.array([1, 2, 1, 3, 1, 7, 1, 2, 14, 1, 3, 2])[:args.T]
    delta = base_gaps.astype(float)
    delta_plus = np.minimum(delta, Tmax)

    # --- ability trajectory from the system equation ---
    theta = np.zeros(args.T + 1)
    theta[0] = theta0
    for t in range(1, args.T + 1):
        mean = theta[t-1] + c * (1 - rho * theta[t-1]) * delta_plus[t-1]
        var = (1.0 / phi) * delta_plus[t-1]
        theta[t] = rng.normal(mean, np.sqrt(var))

    # drop the initial (t=0) value; keep theta_1 ... theta_T
    theta = theta[1:]

    # --- nominal difficulties a_{t,s} (known) ---
    # simple schedule: difficulties centered near the ability level that day
    a = np.zeros((args.T, args.S))
    for t in range(args.T):
        a[t, :] = theta[t] + rng.uniform(-0.3, 0.3, size=args.S)

    # --- binary responses ---
    # X[t, s, l]
    X = np.zeros((args.T, args.S, args.K), dtype=int)
    for t in range(args.T):
        for s in range(args.S):
            for l in range(args.K):
                eps = rng.normal(0.0, sigma)
                logit = theta[t] - a[t, s] + eps
                p = 1.0 / (1.0 + np.exp(-logit))
                X[t, s, l] = rng.binomial(1, p)

    # --- package for Stan / PyMC ---
    data = {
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
        # true values stored only for verification (not needed by the model)
        "true_theta": theta.tolist(),
        "true_c": c,
        "true_phi": phi,
        "true_theta0": theta0,
    }

    payload = json.dumps(data, separators=(",", ":"))
    json_path = os.path.join(args.outdir, f"{NAME}.json")
    with open(json_path, "w") as f:
        f.write(payload)

    with zipfile.ZipFile(json_path + ".zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(json_path, arcname=f"{NAME}.json")

    print(f"T = {args.T}, S = {args.S}, K = {args.K}")
    print(f"Total items = {args.T * args.S * args.K}")
    print(f"Proportion correct = {X.mean():.3f}")
    print(f"Wrote {json_path} and {json_path}.zip")
    print(f"sha256(json) = {hashlib.sha256(payload.encode()).hexdigest()}")

if __name__ == "__main__":
    main()
    