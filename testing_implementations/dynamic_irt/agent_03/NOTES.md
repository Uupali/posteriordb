# DIR model (Wang, Berger & Burdick 2013) -- agent_03

## (a) Model as implemented (log density up to an additive constant)

Indices: person i=1..N, day t=1..T_i, test s=1..S_{i,t}, item l=1..K_{i,t,s}.
Delta+_{i,t} = min(Delta_{i,t}, Delta_max).

Priors (Sec. 3.1):
- theta_{i,0} ~ N(mu0_i, V0_i)
- pi(c_i) ∝ I(c_i > 0) (flat)
- pi(phi) ∝ phi^{-3/2}, pi(delta_i) ∝ delta_i^{-3/2}, pi(tau_i) ∝ tau_i^{-3/2}

System equation (2.3):
  theta_{i,t} ~ N( theta_{i,t-1} + c_i (1 - rho theta_{i,t-1}) Delta+_{i,t},  Delta_{i,t} / phi )

Random effects:
- varphi_{i,t} ~ N(0, 1/delta_i)
- eta_{i,t} ~ N_{S}(0, tau_i^{-1} I | sum_s eta_{i,t,s} = 0), represented through the
  first S-1 coordinates eta* with density (tau_i/2pi)^{(S-1)/2} exp(-tau_i eta*' Sigma^{-1} eta* / 2),
  Sigma^{-1} = I + 11' (eq. 3.6), so eta*'Sigma^{-1}eta* = sum_{s=1}^{S} eta_{i,t,s}^2 with
  eta_{i,t,S} = -sum_{s<S} eta_{i,t,s}. Days with S=1: eta = 0, no term.

Observation (2.2) with d_{i,t,s,l} = a_{i,t,s} + eps_{i,t,s,l}, eps ~ N(0, sigma^2) integrated out:
  P(X_{i,t,s,l}=1) = p(m_{i,t,s}) = ∫ logistic(m + eps) N(eps | 0, sigma^2) d eps,
  m_{i,t,s} = theta_{i,t} - a_{i,t,s} + varphi_{i,t} + eta_{i,t,s},
  log-lik = sum over tests of y log p(m) + (K - y) log(1 - p(m)), y = number correct.

Log density = sum of the log of all terms above (Stan adds the log-Jacobians of the
lower=0 transforms itself on the unconstrained scale).

## (b) Data block

N, D, E; Tp[N] (T_i); rho, sigma, Delta_max; mu0[N], V0[N] (variances);
per day d (person-major, D of them): day_person, day_theta (1-based index of theta_{i,t}
in `theta`; theta_{i,t-1} is at day_theta-1), Delta, S, eta_start (start of the day's block in
eta_free); per test m (M of them, ordered person/day/test): test_day, a, K, y;
quadrature: Q, quad_z (standard-normal Gauss-Hermite nodes, sqrt(2) x_k), quad_logw
(log(w_k / sqrt(pi)), weights summing to 1). Adapter uses Q = 64.

## (c) Decisions / interpretations

1. **Item-difficulty deviations eps marginalised.** The contract has no eps/Y/nu parameters.
   The paper's Gibbs formulation (3.6) augments with Y and the K-S mixing variable nu and already
   marginalises eps analytically (Y ~ N(., 4nu^2 + sigma^2)); integrating out Y and nu as well gives
   exactly the logistic-normal convolution above. This integral has no closed form, so it is
   computed by 64-node Gauss-Hermite quadrature in log space (log_sum_exp of log_inv_logit /
   log1m_inv_logit); checked against 200 nodes: agreement to ~1e-16 for m in [-40, 40].
   No probit or other approximation of the logistic is used.
2. **Items within a test are exchangeable given (theta, varphi, eta)** after marginalising
   eps independently per item, so each test contributes y log p + (K-y) log(1-p) (the
   binomial coefficient is not included; this is identical to the product of Bernoulli terms).
3. **Sign of eps.** The paper writes both F(theta - d) = F(theta - a - eps) and
   F(theta - a + ... + eps); since eps is symmetric with mean 0, the marginal is the same.
4. **System-noise variance** uses the untruncated Delta_{i,t} (w ~ N(0, phi^{-1} Delta_{i,t}),
   as in Sec. 2.2/2.3 and (3.6)); only the growth term uses Delta+_{i,t}.
5. **Singular normal for eta**: the paper's normalising factor (tau/2pi)^{(S-1)/2} is used;
   the omitted |Sigma^{-1}|^{1/2} = sqrt(S) is a constant. The tau-dependence matches the
   Gibbs conditional in A.5 (shape (sum_t S - T - 1)/2 combined with the tau^{-3/2} prior).
6. **theta_{i,0} prior** N(mu_G, V_G) with V as a variance; the canonical mu0/V0 are per person.
7. **Priors on phi, delta, tau** are the improper tau^{-3/2}-type priors of Sec. 3.1, on the
   precision scale as written (consistent with the gamma full conditionals A.5, A.7, A.8).
   c_i prior is flat on (0, inf).
8. Known constant factors (2pi, sqrt(Delta), etc.) are kept where convenient but irrelevant.
