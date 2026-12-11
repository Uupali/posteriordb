import json
import numpy as np
import pymc as pm
import pytensor.tensor as pt

def make_model(data):
    T = data["T"]
    S = data["S"]
    K = data["K"]
    delta_plus = np.array(data["delta_plus"])
    a = np.array(data["a"])
    X = np.array(data["X"])
    rho = data["rho"]

    with pm.Model() as model:
        theta0 = pm.Normal("theta0", 0, 1)
        c = pm.TruncatedNormal("c", 0, 0.1, lower=0)
        phi = pm.TruncatedNormal("phi", 20, 10, lower=0)
        delta_prec = pm.TruncatedNormal("delta_prec", 1, 1, lower=0)

        theta = pm.Normal("theta", 0, 1, shape=T)
        phi_daily = pm.Normal("phi_daily", 0, 1 / pt.sqrt(delta_prec), shape=T)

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
        pm.Potential("system", pt.sum(pm.logp(pm.Normal.dist(mean_theta, sd_theta), theta)))

        logit_mean = theta[:, None] - a + phi_daily[:, None]
        logit_mean = pt.broadcast_to(logit_mean[:, :, None], (T, S, K))
        pm.Bernoulli("X", logit_p=logit_mean, observed=X)

    return model

if __name__ == "__main__":
    with open("dynamic_irt_1person.json") as f:
        data = json.load(f)
    model = make_model(data)
    with model:
        idata = pm.sample(200, tune=200, chains=2, random_seed=42)
    print("done")
        