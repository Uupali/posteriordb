# DIR model (Wang, Berger & Burdick 2013): Stan implementation notes

## (a) Model (posterior up to a constant)

For persons i = 1..N, days t = 1..T_i, tests s = 1..S_{i,t}, items l = 1..K_{i,t,s}:

- System (2.3): theta_{i,t} ~ N(theta_{i,t-1} + c_i (1 - rho theta_{i,t-1}) Delta+_{i,t}, Delta_{i,t}/phi),
  where Delta+_{i,t} = min(Delta_{i,t}, Delta_max). theta_{i,0} ~ N(mu0_i, V0_i).
- Daily effects: varphi_{i,t} ~ N(0, 1/delta_i).
- Test effects: eta_{i,t} ~ N_S(0, tau_i^{-1} I | sum_s eta_{i,t,s} = 0). The density of the free part
  eta* = (eta_1..eta_{S-1}) is prop. to tau_i^{(S-1)/2} exp(-tau_i/2 * eta*' Sigma^{-1} eta*), Sigma^{-1} = I + 11',
  and eta*' (I + 11') eta* = sum_{s=1}^{S} eta_s^2 (the paper's (3.6)).
- Observation (2.2), with eps ~ N(0, sigma^2) integrated out:
  Pr(X_{i,t,s,l} = 1) = p(m_{i,t,s}) = E_eps[ logistic(m + eps) ],  m = theta_{i,t} - a_{i,t,s} + varphi_{i,t} + eta_{i,t,s}.
  Items within a test are conditionally independent given (theta, varphi, eta) and their own eps, so
  the test contributes y log p(m) + (K - y) log(1 - p(m)) with y = number correct.
- Priors (Sec. 3.1): pi(c_i) prop. 1{c_i > 0}, pi(phi) = phi^{-3/2}, pi(delta_i) = delta_i^{-3/2}, pi(tau_i) = tau_i^{-3/2}.

The logistic-normal integral p(m) is computed with n_quad = 40 Gauss-Hermite nodes (built in
`transformed data` by Golub-Welsch), on the log scale:
log p = log_sum_exp(log w_q + log_inv_logit(m + x_q)), log(1-p) = log_sum_exp(log w_q + log_inv_logit(-(m + x_q))).
The integrand is analytic (poles at distance pi from the real axis), so 40 nodes give essentially
machine precision; checked against an independent dense-grid evaluation of the canonical density:
the difference over the 30 points is constant to 1e-10.

## (b) Parameterisation, data, map g and Jacobian

Data (from `to_stan_data`): N, rho, sigma, Delta_max, mu0[N], V0[N], T[N], D, Delta[D] (person-major),
S[D] (tests per day), J (number of tests), per test a[J], K[J] (items), y[J] (number correct), n_quad = 40.
Individual responses are reduced to (K, y) per test, which is exact for this model.

Parameters y = g(x) (non-centred):
- c, phi, delta, tau: unchanged (declared `<lower=0>`).
- theta_raw[i,0] = (theta_{i,0} - mu0_i)/sqrt(V0_i);
  theta_raw[i,t] = (theta_{i,t} - theta_{i,t-1} - c_i(1 - rho theta_{i,t-1}) Delta+_{i,t}) / sqrt(Delta_{i,t}/phi).
- varphi_raw[i,t] = sqrt(delta_i) varphi_{i,t}.
- eta_raw[i,t,:] = sqrt(tau_i) H_S' (eta*, -sum eta*), where H_S is the S x (S-1) orthonormal
  sum-to-zero (Helmert) basis used by Stan's `sum_to_zero_vector` transform (implemented as the
  function `sum_to_zero_iso`). Days with S = 1 have no entries and eta = 0.
All raw parameters are a priori std_normal; target = log priors on (phi, delta, tau) + std_normal terms + likelihood.

Jacobian (g is triangular: theta_raw depends on theta_{t-1}, c, phi but its diagonal block is diagonal):
log|det dg/dx| = sum_i [ -1/2 log V0_i + sum_t ( 1/2 log(phi/Delta_{i,t}) + 1/2 log delta_i
                 + 1{S>1} ( (S-1)/2 log tau_i + 1/2 log S ) ) ],
since the linear map eta* -> H'(eta*, -sum eta*) has M'M = I + 11', det = S.

## (c) Decisions / interpretations

1. **eps integrated out exactly** rather than via the paper's K-S mixture / latent Y augmentation
   (3.3)-(3.6). Marginalising Y and nu in (3.6) gives exactly the logistic-normal convolution, so the
   posterior over (theta, c, phi, delta, tau, varphi, eta) is the same; the augmentation exists only for Gibbs.
2. **System variance uses the untruncated Delta_{i,t}**, the mean uses Delta+ (as written in (2.3)-(2.4)
   and (3.6)). Truncation Delta+ = min(Delta, Delta_max).
3. **Sum-to-zero test effects**: used the lower-dimensional density of (3.6); constant factors (2 pi,
   det(Sigma^{-1}) = S) are irrelevant. Implemented through an orthonormal basis, so the S-1 raw
   coordinates are iid N(0, 1/tau) before standardising.
4. **Sign of eps** in (2.2) (+eps) vs (2.1) (d = a + eps, giving -eps) is irrelevant since eps is symmetric.
5. **Priors** as in Sec. 3.1, including the improper flat prior on c_i > 0. The theta_{i,0} prior uses
   per-person (mu0_i, V0_i) supplied as data (the paper's group values mu_G, V_G).
6. rho, sigma, Delta_max, a, Delta are known data; phi is shared across persons, delta_i, tau_i, c_i per person.
7. **Non-centred parameterisation** for theta, varphi, eta: per-day data are weak (a few items per test)
   and the scales phi, delta, tau are unknown, so a centred form would produce funnels for NUTS.
