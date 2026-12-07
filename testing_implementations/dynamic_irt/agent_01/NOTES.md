# One-parameter DIR model (Wang, Berger & Burdick 2013) -- agent_01

## (a) Model as implemented

Indices: person i = 1..N, day t = 1..T_i, test s = 1..S_{i,t}, item l = 1..K_{i,t,s}.
Delta+_{i,t} = min(Delta_{i,t}, Delta_Tmax).

Log posterior (up to a constant), parameters (c, phi, delta, tau, theta, varphi, eta_free):

- Priors (Sec. 3.1): pi(c_i) ∝ 1{c_i > 0}; pi(phi) = phi^{-3/2}; pi(delta_i) = delta_i^{-3/2};
  pi(tau_i) = tau_i^{-3/2}; theta_{i,0} ~ N(mu0_i, V0_i).
- System equation (2.3): theta_{i,t} ~ N(theta_{i,t-1} + c_i (1 - rho theta_{i,t-1}) Delta+_{i,t}, Delta_{i,t} / phi).
- Daily effects: varphi_{i,t} ~ N(0, 1/delta_i).
- Test effects: eta_{i,t} ~ N_S(0, tau_i^{-1} I | sum_s eta_{i,t,s} = 0), written as the density of
  eta*_{i,t} = (eta_{i,t,1..S-1}) as in (3.6):
  (tau_i / 2pi)^{(S-1)/2} exp(-tau_i/2 * eta*' Sigma^{-1} eta*), Sigma^{-1} = I + 11',
  which equals exp(-tau_i/2 * sum_{s=1}^{S} eta_{i,t,s}^2) with eta_{i,t,S} = -sum_{s<S} eta_{i,t,s}.
  Days with S = 1 contribute nothing (eta = 0).
- Observations (2.2) with epsilon_{i,t,s,l} ~ N(0, sigma^2) integrated out:
  P(X_{i,t,s,l} = 1) = p_{i,t,s} = ∫ logistic(m_{i,t,s} + eps) N(eps | 0, sigma^2) d eps,
  m_{i,t,s} = theta_{i,t} - a_{i,t,s} + varphi_{i,t} + eta_{i,t,s}.
  Log likelihood per test: n1 log p + (K - n1) log(1 - p), n1 = sum_l X_{i,t,s,l}.

The integral is computed by G = 50 point Gauss-Hermite quadrature on the log scale
(log_sum_exp of log weights + log_inv_logit / log1m_inv_logit), which is numerically
stable in both tails; tested against 100 nodes, agreement to ~1e-15 for m in [-30, 30].
Stan includes the log-Jacobians for the positivity constraints (as the harness requires).

## (b) Data block

N, D (=sum T_i), E (# free eta), M (# tests), T[N], theta_start[N] (index of theta_{i,0}),
mu0[N], V0[N], rho, sigma, Delta_max, Delta[D] (raw lapses, person-major), day_theta[D]
(index of theta_{i,t}), day_person[D], day_S[D], day_eta_start[D], day_test_start[D],
test_day[M], a[M], n_correct[M], n_items[M], G, gh_x[G], gh_w[G] (Gauss-Hermite nodes/weights
from numpy.polynomial.hermite.hermgauss). Delta+ is computed in transformed data.

## (c) Decisions / interpretations

1. **epsilon marginalized.** The paper's posterior (3.6)/(C.1) treats epsilon (and, in the Gibbs
   version, Y and nu) as unknowns. The parameter contract contains none of them, so the target
   is the posterior with epsilon, Y, nu integrated out. Y and nu marginalize exactly to the
   logistic link (Andrews–Mallows representation); epsilon ~ N(0, sigma^2) is integrated
   per item, giving the logistic-normal probability above. Because all items of one test share
   the same a, theta, varphi, eta, and the epsilons are i.i.d. per item, the items are
   conditionally independent Bernoulli(p_{i,t,s}) and only the count of correct answers matters.
   This integral has no closed form; quadrature error is negligible (see above), but this is
   an approximation at ~1e-13 level, not an exact identity.
2. **Sign of epsilon.** The paper writes d = a + eps but then theta - a + ... + eps; since eps is
   symmetric N(0, sigma^2) the marginal is identical either way.
3. **Delta vs Delta+.** The drift uses Delta+ = min(Delta, Delta_Tmax); the system noise variance
   uses the raw Delta_{i,t} / phi, as in (2.3)-(2.4), (3.6) and A.8.
4. **Test-effect density.** Implemented via eta* with precision tau_i (I + 11'), matching (3.6).
   The determinant factor |I + 11'|^{1/2} = S^{1/2} is a constant and omitted, as in (3.6).
   Full conditionals A.5/A.7/A.8 were checked to be consistent with these prior/likelihood terms.
5. **theta_{i,0} prior.** The paper uses group-level (grade) mean/variance mu_G, V_G; here the
   per-person mu0_i, V0_i from the data are used directly.
6. **Improper flat prior on c_i** on (0, inf): contributes only the log-Jacobian of the
   lower-bound transform. Normalizing constants of normal densities are kept (harmless).
