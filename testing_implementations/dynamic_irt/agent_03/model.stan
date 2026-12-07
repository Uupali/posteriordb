// One-parameter Dynamic Item Response (DIR) model
// Wang, Berger & Burdick (2013), Ann. Appl. Stat. 7(1), 126-153.
// The item-difficulty deviation eps ~ N(0, sigma^2) is integrated out
// numerically (Gauss-Hermite); the logistic link is kept exact.
data {
  int<lower=1> N;                       // persons
  int<lower=1> D;                       // total test days, sum_i T_i
  int<lower=0> E;                       // sum over days of (S_{i,t} - 1)
  array[N] int<lower=1> Tp;             // T_i
  real rho;
  real<lower=0> sigma;
  real<lower=0> Delta_max;
  vector[N] mu0;
  vector<lower=0>[N] V0;
  array[D] int<lower=1, upper=N> day_person;   // person of day d
  array[D] int<lower=2, upper=N + D> day_theta; // index of theta_{i,t} in theta
  vector<lower=0>[D] Delta;             // Delta_{i,t}
  array[D] int<lower=1> S;              // S_{i,t}
  array[D] int<lower=1> eta_start;      // start of the day's block in eta_free
  int<lower=1> M;                       // total number of tests
  array[M] int<lower=1, upper=D> test_day;
  vector[M] a;                          // a_{i,t,s}
  array[M] int<lower=0> K;              // K_{i,t,s}
  array[M] int<lower=0> y;              // number of correct answers in the test
  int<lower=1> Q;                       // quadrature nodes
  vector[Q] quad_z;                     // standard-normal nodes
  vector[Q] quad_logw;                  // log weights (sum of weights = 1)
}
transformed data {
  vector[D] Delta_plus;
  array[N] int theta0_idx;
  for (d in 1:D) Delta_plus[d] = fmin(Delta[d], Delta_max);
  {
    int pos = 1;
    for (i in 1:N) {
      theta0_idx[i] = pos;
      pos += Tp[i] + 1;
    }
  }
  vector[Q] sz = sigma * quad_z;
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
  // pi(c_i) propto I(c_i > 0): flat, nothing to add
  target += -1.5 * log(phi);
  target += -1.5 * sum(log(delta));
  target += -1.5 * sum(log(tau));
  for (i in 1:N)
    target += normal_lpdf(theta[theta0_idx[i]] | mu0[i], sqrt(V0[i]));

  // ---- system equation ----
  for (d in 1:D) {
    int i = day_person[d];
    real th_prev = theta[day_theta[d] - 1];
    real mean_t = th_prev + c[i] * (1 - rho * th_prev) * Delta_plus[d];
    target += normal_lpdf(theta[day_theta[d]] | mean_t, sqrt(Delta[d] / phi));
  }

  // ---- daily random effects ----
  for (d in 1:D)
    target += normal_lpdf(varphi[d] | 0, inv_sqrt(delta[day_person[d]]));

  // ---- test random effects (sum-to-zero singular normal) ----
  // density on eta* (first S-1 coords): (tau/2pi)^{(S-1)/2}
  //   exp(-tau/2 * eta*' Sigma^{-1} eta*), Sigma^{-1} = I + 11',
  // and eta*' Sigma^{-1} eta* = sum_{s=1}^{S} eta_s^2 with eta_S = -sum(eta*).
  vector[M] eta_test;
  {
    int m = 1;
    for (d in 1:D) {
      if (S[d] == 1) {
        eta_test[m] = 0;
        m += 1;
      } else {
        int k = S[d] - 1;
        vector[k] es = segment(eta_free, eta_start[d], k);
        real last = -sum(es);
        eta_test[m:(m + k - 1)] = es;
        eta_test[m + k] = last;
        m += k + 1;
        target += 0.5 * k * log(tau[day_person[d]])
                  - 0.5 * tau[day_person[d]] * (dot_self(es) + square(last));
      }
    }
  }

  // ---- observation equation, eps integrated out ----
  // P(X = 1) = int logistic(theta - a + varphi + eta + eps) N(eps | 0, sigma^2) deps
  for (m in 1:M) {
    int d = test_day[m];
    real lin = theta[day_theta[d]] - a[m] + varphi[d] + eta_test[m];
    vector[Q] u = lin + sz;
    real lp1 = log_sum_exp(quad_logw + log_inv_logit(u));
    real lp0 = log_sum_exp(quad_logw + log1m_inv_logit(u));
    target += y[m] * lp1 + (K[m] - y[m]) * lp0;
  }
}
