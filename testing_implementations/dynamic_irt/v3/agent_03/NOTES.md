# One-parameter DIR model (Wang, Berger & Burdick 2013) — agent_03

## (a) Model (posterior (3.6) / (C.1) with the item deviations eps integrated out)

For persons i = 1..N, days t = 1..T_i, tests s = 1..S_{i,t}, items l = 1..K_{i,t,s}:

- Prior: theta_{i,0} ~ N(mu0_i, V0_i); p(c_i) ∝ 1{c_i > 0}; p(phi) ∝ phi^{-3/2};
  p(delta_i) ∝ delta_i^{-3/2}; p(tau_i) ∝ tau_i^{-3/2}.
- System: theta_{i,t} ~ N( theta_{i,t-1} + c_i (1 - rho theta_{i,t-1}) Dplus_{i,t}, Delta_{i,t} / phi ),
  Dplus_{i,t} = min(Delta_{i,t}, Delta_max).
- Daily effects: varphi_{i,t} ~ N(0, 1/delta_i).
- Test effects: eta_{i,t} ~ N_{S}(0, tau_i^{-1} I | sum_s eta_{i,t,s} = 0), i.e. density of the free part
  eta*_{i,t} (first S-1) ∝ tau_i^{(S-1)/2} exp(-tau_i/2 · eta*' Σ^{-1} eta*), Σ^{-1} = I + 11'
  (equivalently exp(-tau_i/2 · sum_{s=1}^{S} eta_{i,t,s}^2)). Days with S = 1 have eta = 0.
- Observation: m_{i,t,s} = theta_{i,t} - a_{i,t,s} + varphi_{i,t} + eta_{i,t,s};
  Pr(X_{i,t,s,l} = 1) = p(m) = ∫ logistic(m + e) N(e | 0, sigma^2) de.
  Since items in a test share m and their eps are iid, the test contributes
  y log p(m) + (K - y) log(1 - p(m)), y = number of correct answers.
  p(m) is computed with 50-node Gauss-Hermite quadrature in log space
  (log_sum_exp of log weights + log_inv_logit); error is far below double precision
  (verified against a dense trapezoid integral: log p differences constant to 4e-10 over points).

## (b) Parameterisation, data, map g and Jacobian

Data (built by `adapter.to_stan_data`): N, D = sum T_i, J = #tests, E = sum (S-1), T[N], rho, sigma,
Delta_max, mu0[N], V0[N], Delta[D] (person-major), S[D], per test (person, day, test order) a[J],
K[J], y[J] (successes), plus Gauss-Hermite nodes/weights (n_gh, gh_x, gh_w from numpy `hermgauss`).

Parameters y: `c`, `phi`, `delta`, `tau` (lower=0, identical to canonical), and
- `z_theta[N+D]` (same stacking as canonical theta): z_{i,0} = (theta_{i,0} - mu0_i)/sqrt(V0_i),
  z_{i,t} = (theta_{i,t} - theta_{i,t-1} - c_i(1 - rho theta_{i,t-1})Dplus_{i,t}) · sqrt(phi/Delta_{i,t});
- `z_varphi[D]` = varphi_{i,t} sqrt(delta_i);
- `z_eta[E]`: per day with S >= 2, z = sqrt(tau_i) H_S' eta_full, eta_full = (eta_free, -sum eta_free),
  H_S the S×(S-1) orthonormal Helmert basis of the sum-to-zero subspace (column k: 1/sqrt(k(k+1)) in
  rows 1..k, -k/sqrt(k(k+1)) in row k+1). Model inverts with eta_full = H_S z / sqrt(tau_i).

All priors on z's are then iid N(0,1) (Σ z^2 = tau Σ_s eta_full^2), and the phi^{D/2}, delta^{T_i/2},
tau^{(S-1)/2} normalising factors are absorbed by the Jacobian.

g is triangular (z_theta depends on earlier theta, c, phi), so
log|det dg/dx| = Σ_i [ -½ log V0_i + Σ_t ½(log phi - log Delta_{i,t}) + ½ T_i log delta_i
                       + Σ_{t: S≥2} ( ½ log S_{i,t} + ½ (S_{i,t}-1) log tau_i ) ],
where ½ log S = log|det(H_S' M)|, M = [I; -1'] (since M'M = I + 11' has determinant S).
Verified against a numerical finite-difference determinant of g.

## (c) Decisions / interpretations

1. **eps marginalised, not sampled.** The canonical parameters contain no eps or Polya/K–S latent
   variables; the paper's posterior (3.6) also integrates eps out (Y ~ N(·, 4ν² + σ²)). The latent Y and
   ν (Gibbs data augmentation of the logistic) are integrated out exactly, yielding the
   logistic-normal likelihood above, which is what (C.1) gives after integrating eps.
2. **System-noise variance uses the untruncated Delta_{i,t}**, the mean uses Dplus = min(Delta, Delta_max),
   as written in (2.3), Section 2.3 and (3.6)/(A.8). Data Delta values above Delta_max (e.g. 35) are kept
   as-is in the variance.
3. **Test effects**: the singular normal is replaced by the (S-1)-dim density of the free components
   (as the paper states), including the tau^{(S-1)/2} factor (consistent with the gamma conditional in
   A.5). The constant det(Σ^{-1})^{1/2} = sqrt(S) is data-only; it is included through the Jacobian term
   only for exactness of the change of variables (irrelevant for the posterior).
4. **Priors**: c flat on (0, ∞) (paper says c_i > 0; the indicator in (C.1) is c_i ≥ 0, same density);
   phi, delta_i, tau_i with 1/x^{3/2}, as in Section 3.1 and consistent with the gamma conditionals A.5–A.8.
   theta_{i,0} prior mean/variance given per person (mu0, V0) in place of group (grade) values.
5. **rho, sigma, Delta_max, a, Delta known** (data), as in the paper.
6. **NUTS-friendly reparameterisation** (non-centred theta innovations, non-centred varphi, isometric
   sum-to-zero basis for eta) changes only coordinates, not the posterior. Items within a test are
   aggregated into binomial-type counts (exactly equal to the product of per-item terms).
7. Normalising constants of normal densities are kept (std_normal_lpdf); they are constants.

Check: `run_check_free.sh` → RESULT: PASSED (all finite).
