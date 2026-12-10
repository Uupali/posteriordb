import json
import numpy as np
import pymc as pm
import pytensor.tensor as pt

# load data
with open("dynamic_irt_1person.json") as f:
    data = json.load(f)

T = data["T"]
S = data["S"]
K = data["K"]
delta_plus = np.array(data["delta_plus"])
a = np.array(data["a"])          # (T, S)
X = np.array(data["X"])          # (T, S, K)
sigma = data["sigma"]
rho = data["rho"]

with pm.Model() as model:
    # priors
    theta0 = pm.Normal("theta0", mu=0, sigma=1)
    c = pm.TruncatedNormal("c", mu=0, sigma=0.1, lower=0)
    phi = pm.TruncatedNormal("phi", mu=20, sigma=10, lower=0)

    # ability trajectory (free parameters)
    theta = pm.Normal("theta", mu=0, sigma=1, shape=T)

    # --- vectorized system equation ---
    # means for t = 1 ... T
    # theta[0] depends on theta0; theta[1:] depend on theta[:-1]
    mean_theta = pt.zeros(T)
    mean_theta = pt.set_subtensor(
        mean_theta[0],
        theta0 + c * (1 - rho * theta0) * delta_plus[0]
    )
    mean_theta = pt.set_subtensor(
        mean_theta[1:],
        theta[:-1] + c * (1 - rho * theta[:-1]) * delta_plus[1:]
    )
    sd_theta = pt.sqrt(delta_plus / phi)

    # log-density of the system equation
    pm.Potential(
        "system",
        pt.sum(pm.logp(pm.Normal.dist(mean_theta, sd_theta), theta))
    )

    # --- vectorized observation model ---
    # logit for every item: theta[t] - a[t, s]
    logit_mean = theta[:, None] - a          # shape (T, S)
    logit_mean = pt.broadcast_to(logit_mean[:, :, None], (T, S, K))

    pm.Bernoulli(
        "X",
        logit_p=logit_mean,
        observed=X,
    )

# optional quick sample
if __name__ == "__main__":
    with model:
        idata = pm.sample(200, tune=200, chains=2, random_seed=42, progressbar=True)
    print(idata.posterior["theta"].mean(("chain", "draw")))    