# DIR model (Wang, Berger & Burdick 2013) -- agent_02

## (a) Model as implemented

Indices: person i = 1..N, day t = 1..T_i, test s = 1..S_{i,t}, item l = 1..K_{i,t,s}.

Log posterior (up to an additive constant), in the contract parameters
(c, phi, delta, tau, theta, varphi, eta_free):

- Priors (Sec. 3.1):
  - theta_{i,0} ~ N(mu0_i, V0_i)
  - pi(c_i) ∝ I(c_i > 0) (flat)
  - pi(phi) ∝ phi^{-3/2}, pi(delta_i) ∝ delta_i^{-3/2}, pi(tau_i) ∝ tau_i^{-3/2}
- System equation (2.3):
  theta_{i,t} ~ N( theta_{i,t-1} + c_i (1 - rho theta_{i,t-1}) Delta+_{i,t},  Delta_{i,t} / phi ),
  Delta+_{i,t} = min(Delta_{i,t}, Delta_max).
- Daily effects: varphi_{i,t} ~ N(0, 1/delta_i).
- Test effects (eq. 3.6, page 11 factor), for S_{i,t} >= 2:
  (tau_i/2pi)^{(S-1)/2} exp(-tau_i eta*' Sigma^{-1} eta* / 2), Sigma^{-1} = I + 11',
  eta* = (eta_1..eta_{S-1}), eta_S = -sum(eta*). Note eta*'(I+11')eta* = sum_{s=1}^S eta_s^2.
  For S_{i,t} = 1: eta = 0, no factor.
- Observations (2.2) with epsilon_{i,t,s,l} ~ N(0, sigma^2) integrated out:
  p_{i,t,s} = ∫ logistic(theta_{i,t} - a_{i,t,s} + varphi_{i,t} + eta_{i,t,s} + e) N(e; 0, sigma^2) de,
  likelihood prod p^{y} (1-p)^{K-y}, y = number of correct items in the test.
  The integral is computed by 64-node Gauss-Hermite quadrature on the log scale
  (log_sum_exp of log weights + log_inv_logit / log1m_inv_logit); verified accurate to ~1e-11
  relative on log p over m in [-30, 30] for sigma = 0.7333.

## (b) Data block

N, D, E, M (number of tests), rho, mu0[N], V0[N], T[N], theta_start[N] (index of theta_{i,0});
per day d = 1..D (person-major): day_person, day_theta (index of theta_{i,t} in theta; theta_{i,t-1}
is the previous index), day_Delta, day_Delta_plus (= min(Delta, Delta_max), computed in adapter),
day_S, day_test_start, day_eta_start; per test j = 1..M: test_a, test_K, test_y (sum of x);
Q, gh_eps (= sqrt(2) sigma x_k), gh_logw (= log(w_k/sqrt(pi))) for Gauss-Hermite.
varphi[d] is indexed by the global day index d; eta_free is consumed day by day in order.

## (c) Decisions / interpretations

1. **epsilon marginalized.** The contract has no epsilon / Y / nu parameters, so the target is the
   posterior of the contract parameters with epsilon_{i,t,s,l} (and the Gibbs augmentation Y, nu)
   integrated out. The K-S/latent-Y representation in (3.1)-(3.6) is only a computational device
   that leaves the model unchanged; marginalizing Y and nu gives exactly (C.1) with epsilon, and
   integrating epsilon gives the logistic-normal integral above. Since epsilon is i.i.d. per item,
   items within one test are conditionally independent with the same success probability.
   No closed form exists, hence quadrature (a numerical approximation, error ~1e-11).
2. **System-noise variance uses the untruncated Delta_{i,t}** (w ~ N(0, phi^{-1} Delta_{i,t})), while
   the growth term uses Delta+_{i,t}, as written in (2.3), Sec. 2.3 summary and (3.6).
3. **Singular eta prior** represented by the (S-1)-dimensional density from (3.6) with
   Sigma^{-1} = I + 11'. Constant factors (e.g. det terms, 2pi) are irrelevant; the tau-dependent
   factor tau^{(S-1)/2} is included, consistent with the Gibbs conditional in A.5
   (shape (sum_t S_{i,t} - (T_i+1))/2).
4. Days with S_{i,t} = 1 contribute nothing to the tau likelihood; tau_i still gets its
   tau^{-3/2} prior (if a person had only single-test days, tau_i would be determined by the
   improper prior alone).
5. theta_{i,0} prior: the paper uses group-level (mu_G, V_G); here per-person mu0_i, V0_i from data.
   The prior is N with *variance* V0_i (sd = sqrt(V0_i)).
6. Jeffreys-style priors are applied on the precision parameters themselves (phi, delta_i, tau_i)
   as in the paper; Stan adds the log-transform Jacobian automatically.
7. All normalizing constants that depend on parameters are kept (sqrt(phi/Delta), sqrt(delta),
   (tau)^{(S-1)/2}); pure constants may differ from the paper's density.
