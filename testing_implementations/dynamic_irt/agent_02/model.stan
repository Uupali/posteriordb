// One-parameter Dynamic Item Response (DIR) model, Wang, Berger & Burdick (2013).
// Item-level difficulty noise eps ~ N(0, sigma^2) is integrated out analytically-
// numerically (Gauss-Hermite) so that the target is the marginal posterior of the
// contract parameters.
data {
  int<lower=1> N;                 // persons
  int<lower=1> D;                 // total test days = sum_i T_i
  int<lower=0> E;                 // sum over days of (S_{i,t} - 1)
  int<lower=1> M;                 // total number of tests
  real rho;
  vector[N] mu0;
  vector<lower=0>[N] V0;
  array[N] int<lower=1> T;
  array[N] int<lower=1> theta_start;     // index of theta_{i,0}
  array[D] int<lower=1, upper=N> day_person;
  array[D] int<lower=1> day_theta;       // index of theta_{i,t} in theta
  vector<lower=0>[D] day_Delta;          // Delta_{i,t}
  vector<lower=0>[D] day_Delta_plus;     // min(Delta_{i,t}, Delta_max)
  array[D] int<lower=1> day_S;           // S_{i,t}
  array[D] int<lower=1> day_test_start;  // index of first test of the day
  array[D] int<lower=1> day_eta_start;   // index of first eta_free entry of the day
  vector[M] test_a;                      // a_{i,t,s}
  array[M] int<lower=0> test_K;          // K_{i,t,s}
  array[M] int<lower=0> test_y;          // number of correct answers in the test
  int<lower=1> Q;                        // Gauss-Hermite nodes
  vector[Q] gh_eps;                      // sqrt(2)*sigma*x_k
  vector[Q] gh_logw;                     // log(w_k / sqrt(pi))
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
model {
  // ---- priors ----
  // pi(c_i) propto I(c_i > 0): flat, constraint handled by declaration
  target += -1.5 * log(phi);
  target += -1.5 * sum(log(delta));
  target += -1.5 * sum(log(tau));
  for (i in 1:N)
    target += normal_lpdf(theta[theta_start[i]] | mu0[i], sqrt(V0[i]));

  for (d in 1:D) {
    int i = day_person[d];
    int k = day_theta[d];
    real th = theta[k];
    real th_prev = theta[k - 1];
    int S = day_S[d];

    // ---- system equation: theta_t ~ N(theta_{t-1} + c(1 - rho theta_{t-1}) Delta+, Delta / phi)
    target += normal_lpdf(th | th_prev + c[i] * (1 - rho * th_prev) * day_Delta_plus[d],
                          sqrt(day_Delta[d] / phi));

    // ---- daily random effect varphi ~ N(0, 1/delta_i)
    target += normal_lpdf(varphi[d] | 0, inv_sqrt(delta[i]));

    // ---- test random effects: eta_{i,t} ~ N_S(0, tau^{-1} I | sum = 0)
    vector[S] eta;
    if (S == 1) {
      eta[1] = 0;
    } else {
      vector[S - 1] es = segment(eta_free, day_eta_start[d], S - 1);
      eta[1:(S - 1)] = es;
      eta[S] = -sum(es);
      // (tau/2pi)^{(S-1)/2} exp(-tau * eta*' Sigma^{-1} eta* / 2),
      // Sigma^{-1} = I + 11'  =>  eta*' Sigma^{-1} eta* = sum_{s=1}^S eta_s^2
      target += 0.5 * (S - 1) * log(tau[i]) - 0.5 * tau[i] * dot_self(eta);
    }

    // ---- observations, eps marginalized: p = E_eps[logistic(m + eps)]
    for (s in 1:S) {
      int j = day_test_start[d] + s - 1;
      real m = th - test_a[j] + varphi[d] + eta[s];
      vector[Q] lin = m + gh_eps;
      if (test_y[j] > 0)
        target += test_y[j] * log_sum_exp(gh_logw + log_inv_logit(lin));
      if (test_K[j] - test_y[j] > 0)
        target += (test_K[j] - test_y[j]) * log_sum_exp(gh_logw + log1m_inv_logit(lin));
    }
  }
}
