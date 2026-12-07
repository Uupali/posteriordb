// One-parameter Dynamic Item Response (DIR) model, Wang, Berger & Burdick (2013).
// Log posterior of (theta, c, phi, delta, tau, varphi, eta) given X, with the
// item-level difficulty deviations epsilon ~ N(0, sigma^2) integrated out
// analytically per item (Gauss-Hermite quadrature); the latent Y and nu of the
// paper's Gibbs sampler are not needed (they marginalize to the logistic link).
data {
  int<lower=1> N;                       // persons
  int<lower=1> D;                       // total test days, sum_i T_i
  int<lower=0> E;                       // number of free test effects
  int<lower=1> M;                       // total number of tests
  array[N] int<lower=1> T;              // T_i
  array[N] int<lower=1> theta_start;    // index of theta_{i,0} in theta
  vector[N] mu0;                        // prior mean of theta_{i,0}
  vector<lower=0>[N] V0;                // prior variance of theta_{i,0}
  real rho;
  real<lower=0> sigma;
  real<lower=0> Delta_max;
  vector<lower=0>[D] Delta;             // Delta_{i,t}, person-major
  array[D] int<lower=1> day_theta;      // index of theta_{i,t} in theta
  array[D] int<lower=1, upper=N> day_person;
  array[D] int<lower=1> day_S;          // S_{i,t}
  array[D] int<lower=1> day_eta_start;  // start of day's entries in eta_free
  array[D] int<lower=1> day_test_start; // start of day's tests in test arrays
  array[M] int<lower=1, upper=D> test_day;
  vector[M] a;                          // a_{i,t,s}
  array[M] int<lower=0> n_correct;      // sum_l X_{i,t,s,l}
  array[M] int<lower=0> n_items;        // K_{i,t,s}
  int<lower=1> G;                       // Gauss-Hermite order
  vector[G] gh_x;                       // physicists' Hermite nodes
  vector<lower=0>[G] gh_w;              // corresponding weights
}
transformed data {
  vector[D] Delta_plus;
  vector[G] gh_shift = sqrt2() * sigma * gh_x;   // epsilon values
  vector[G] log_gh_w = log(gh_w) - 0.5 * log(pi()); // weights for E over N(0,1)
  for (d in 1:D) Delta_plus[d] = fmin(Delta[d], Delta_max);
}
parameters {
  vector<lower=0>[N] c;
  real<lower=0> phi;
  vector<lower=0>[N] delta;
  vector<lower=0>[N] tau;
  vector[N + D] theta;
  vector[D] varphi;
  vector[E] eta_free;
}
transformed parameters {
  // full test-effect vector, one entry per test (sum-to-zero within each day)
  vector[M] eta;
  for (d in 1:D) {
    int S = day_S[d];
    int m0 = day_test_start[d];
    if (S == 1) {
      eta[m0] = 0;
    } else {
      int e0 = day_eta_start[d];
      eta[m0:(m0 + S - 2)] = eta_free[e0:(e0 + S - 2)];
      eta[m0 + S - 1] = -sum(eta_free[e0:(e0 + S - 2)]);
    }
  }
}
model {
  // priors: pi(c_i) ∝ 1 on c_i > 0 (implicit), pi(phi) = phi^{-3/2},
  // pi(delta_i) = delta_i^{-3/2}, pi(tau_i) = tau_i^{-3/2}
  target += -1.5 * log(phi);
  target += -1.5 * sum(log(delta));
  target += -1.5 * sum(log(tau));

  // initial abilities
  for (i in 1:N)
    target += normal_lpdf(theta[theta_start[i]] | mu0[i], sqrt(V0[i]));

  // system equation and daily random effects
  for (d in 1:D) {
    int i = day_person[d];
    real prev = theta[day_theta[d] - 1];
    target += normal_lpdf(theta[day_theta[d]]
                          | prev + c[i] * (1 - rho * prev) * Delta_plus[d],
                            sqrt(Delta[d] / phi));
    target += normal_lpdf(varphi[d] | 0, 1 / sqrt(delta[i]));
  }

  // test random effects: eta_{i,t} ~ N(0, tau_i^{-1} I | sum = 0),
  // density of eta*_{i,t}: (tau/2pi)^{(S-1)/2} exp(-tau/2 * sum_{s=1}^{S} eta_s^2)
  for (d in 1:D) {
    int S = day_S[d];
    if (S > 1) {
      int i = day_person[d];
      int m0 = day_test_start[d];
      target += 0.5 * (S - 1) * (log(tau[i]) - log(2 * pi()))
                - 0.5 * tau[i] * dot_self(eta[m0:(m0 + S - 1)]);
    }
  }

  // observations: P(X=1) = E_eps[logistic(theta - a + varphi + eta + eps)],
  // eps ~ N(0, sigma^2); identical for all items of a test, so each test
  // contributes n1 * log p + (K - n1) * log(1 - p).
  for (m in 1:M) {
    int d = test_day[m];
    real lin = theta[day_theta[d]] - a[m] + varphi[d] + eta[m];
    vector[G] z = lin + gh_shift;
    real lp1 = log_sum_exp(log_gh_w + log_inv_logit(z));
    real lp0 = log_sum_exp(log_gh_w + log1m_inv_logit(z));
    target += n_correct[m] * lp1 + (n_items[m] - n_correct[m]) * lp0;
  }
}
