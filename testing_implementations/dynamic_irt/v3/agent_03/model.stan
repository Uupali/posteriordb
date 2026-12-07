// One-parameter Dynamic Item Response (DIR) model
// Wang, Berger & Burdick (2013), Annals of Applied Statistics 7(1), 126-153.
//
// System equation:  theta[i,t] = theta[i,t-1] + c[i] * (1 - rho * theta[i,t-1]) * Dplus[i,t] + w[i,t],
//                   w[i,t] ~ N(0, Delta[i,t] / phi),  Dplus = min(Delta, Delta_max)
// Observation:      Pr(X[i,t,s,l] = 1) = logistic(theta[i,t] - a[i,t,s] + varphi[i,t] + eta[i,t,s] + eps[i,t,s,l]),
//                   eps ~ N(0, sigma^2) integrated out (Gauss-Hermite quadrature)
// Random effects:   varphi[i,t] ~ N(0, 1/delta[i]);
//                   eta[i,t,] ~ N(0, I/tau[i]) conditioned on sum_s eta[i,t,s] = 0
// Priors:           theta[i,0] ~ N(mu0[i], V0[i]); p(c[i]) propto 1 (c[i] > 0);
//                   p(phi) propto phi^(-3/2); p(delta[i]) propto delta[i]^(-3/2); p(tau[i]) propto tau[i]^(-3/2)
//
// Parameterisation: non-centred innovations for theta, non-centred varphi, and an
// orthonormal (Helmert) basis of the sum-to-zero subspace for the test effects eta.
functions {
  // Map z in R^(S-1) to the sum-to-zero vector H z in R^S, where H has orthonormal
  // Helmert columns: column k has 1/sqrt(k(k+1)) in rows 1..k and -k/sqrt(k(k+1)) in row k+1.
  vector helmert(vector z) {
    int K = rows(z);
    int S = K + 1;
    vector[S] x;
    vector[K] w;
    real acc = 0;
    for (k in 1:K) w[k] = z[k] / sqrt(k * (k + 1.0));
    for (jj in 1:S) {
      int j = S + 1 - jj;
      if (j <= K) acc += w[j];
      x[j] = acc;
      if (j > 1) x[j] -= (j - 1) * w[j - 1];
    }
    return x;
  }
}
data {
  int<lower=1> N;                       // persons
  int<lower=0> D;                       // total number of test days, sum_i T_i
  int<lower=0> J;                       // total number of tests
  int<lower=0> E;                       // number of free test effects, sum over days of (S - 1)
  array[N] int<lower=0> T;              // test days per person
  real rho;
  real<lower=0> sigma;
  real<lower=0> Delta_max;
  vector[N] mu0;
  vector<lower=0>[N] V0;
  vector<lower=0>[D] Delta;             // time lapse, person-major over days
  array[D] int<lower=1> S;              // tests per day
  vector[J] a;                          // ensemble mean difficulty per test (person, day, test order)
  array[J] int<lower=0> K;              // items per test
  array[J] int<lower=0> y;              // number of correct responses per test
  int<lower=1> n_gh;                    // Gauss-Hermite nodes
  vector[n_gh] gh_x;                    // nodes (physicists' Hermite, weight exp(-u^2))
  vector[n_gh] gh_w;                    // weights
}
transformed data {
  vector[D] Dplus;
  vector[D] sd_w = sqrt(Delta);         // multiplied by phi^(-1/2) below
  vector[n_gh] log_gh = log(gh_w) - 0.5 * log(pi());
  vector[n_gh] eps_node = sqrt(2.0) * sigma * gh_x;
  array[N] int theta_start;             // index of theta[i,0] in the stacked theta vector
  array[N] int day_start;               // index of day 1 of person i in day-indexed arrays
  array[D] int test_start;              // index of first test of each day
  array[D] int eta_start;               // index of first free test effect of each day
  for (d in 1:D) Dplus[d] = fmin(Delta[d], Delta_max);
  {
    int pt = 1;
    int pd = 1;
    for (i in 1:N) {
      theta_start[i] = pt;
      day_start[i] = pd;
      pt += T[i] + 1;
      pd += T[i];
    }
  }
  {
    int pj = 1;
    int pe = 1;
    for (d in 1:D) {
      test_start[d] = pj;
      eta_start[d] = pe;
      pj += S[d];
      pe += S[d] - 1;
    }
    if (pj != J + 1 || pe != E + 1) reject("inconsistent test counts");
  }
  for (j in 1:J) if (y[j] > K[j]) reject("y > K");
}
parameters {
  vector<lower=0>[N] c;                 // average growth rates
  real<lower=0> phi;                    // precision of system noise
  vector<lower=0>[N] delta;             // precision of daily effects
  vector<lower=0>[N] tau;               // precision of test effects
  vector[N + D] z_theta;                // standardised initial abilities / innovations
  vector[D] z_varphi;                   // standardised daily effects
  vector[E] z_eta;                      // test effects in Helmert coordinates, scaled by sqrt(tau)
}
transformed parameters {
  vector[N + D] theta;
  vector[D] varphi;
  vector[J] eta;
  {
    real inv_sqrt_phi = inv_sqrt(phi);
    for (i in 1:N) {
      int o = theta_start[i];
      theta[o] = mu0[i] + sqrt(V0[i]) * z_theta[o];
      for (t in 1:T[i]) {
        int d = day_start[i] + t - 1;
        real prev = theta[o + t - 1];
        theta[o + t] = prev + c[i] * (1 - rho * prev) * Dplus[d]
                       + inv_sqrt_phi * sd_w[d] * z_theta[o + t];
      }
      for (t in 1:T[i]) {
        int d = day_start[i] + t - 1;
        varphi[d] = z_varphi[d] / sqrt(delta[i]);
        if (S[d] == 1) {
          eta[test_start[d]] = 0;
        } else {
          eta[test_start[d]:(test_start[d] + S[d] - 1)]
            = helmert(z_eta[eta_start[d]:(eta_start[d] + S[d] - 2)]) / sqrt(tau[i]);
        }
      }
    }
  }
}
model {
  // priors on scale/precision parameters; flat prior on c > 0
  target += -1.5 * log(phi);
  target += -1.5 * sum(log(delta));
  target += -1.5 * sum(log(tau));
  // theta_{i,0} prior and system equation, daily and test effects (non-centred)
  target += std_normal_lpdf(z_theta);
  target += std_normal_lpdf(z_varphi);
  target += std_normal_lpdf(z_eta);
  // observation equation, eps ~ N(0, sigma^2) marginalised by Gauss-Hermite quadrature
  for (i in 1:N) {
    for (t in 1:T[i]) {
      int d = day_start[i] + t - 1;
      real base = theta[theta_start[i] + t] + varphi[d];
      for (s in 1:S[d]) {
        int j = test_start[d] + s - 1;
        real m = base - a[j] + eta[j];
        if (y[j] > 0)
          target += y[j] * log_sum_exp(log_gh + log_inv_logit(m + eps_node));
        if (K[j] - y[j] > 0)
          target += (K[j] - y[j]) * log_sum_exp(log_gh + log_inv_logit(-(m + eps_node)));
      }
    }
  }
}
