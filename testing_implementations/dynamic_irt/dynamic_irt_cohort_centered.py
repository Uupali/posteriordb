import json
import numpy as np
import pymc as pm
import pytensor.tensor as pt

def make_model(data):
    N = data["N"]
    T = data["T"]
    S = data["S"]
    K = data["K"]
    delta_plus = np.array(data["delta_plus"])
    a = np.array(data["a"])
    X = np.array(data["X"])
    rho = data["rho"]

    with pm.Model() as model:
        theta0 = pm.Normal("theta0", 0, 1, shape=N)
        c = pm.TruncatedNormal("c", 0, 0.1, lower=0, shape=N)
        phi = pm.TruncatedNormal("phi", 20, 10, lower=0)

        theta = pm.Normal("theta", 0, 1, shape=(N, T))

        mean_theta = pt.zeros((N, T))
        mean_theta = pt.set_subtensor(
            mean_theta[:, 0],
            theta0 + c * (1 - rho * theta0) * delta_plus[:, 0]
        )
        mean_theta = pt.set_subtensor(
            mean_theta[:, 1:],
            theta[:, :-1] + c[:, None] * (1 - rho * theta[:, :-1]) * delta_plus[:, 1:]
        )
        sd_theta = pt.sqrt(delta_plus / phi)
        pm.Potential("system", pt.sum(pm.logp(pm.Normal.dist(mean_theta, sd_theta), theta)))

        logit_mean = theta[:, :, None] - a
        logit_mean = pt.broadcast_to(logit_mean[:, :, :, None], (N, T, S, K))
        pm.Bernoulli("X", logit_p=logit_mean, observed=X)

    return model

if __name__ == "__main__":
    with open("dynamic_irt_cohort.json") as f:
        data = json.load(f)
    model = make_model(data)
    with model:
        idata = pm.sample(200, tune=200, chains=2, random_seed=42)
    print("done")
    