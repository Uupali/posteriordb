// One-parameter Dynamic Item Response (DIR) model
// Wang, Berger & Burdick (2013), Annals of Applied Statistics 7(1), 126-153.
//
// System equation (2.3):
//   theta[i,t] = theta[i,t-1] + c[i] * (1 - rho * theta[i,t-1]) * Delta_plus[i,t] + w[i,t],
//   w[i,t] ~ N(0, Delta[i,t] / phi),  Delta_plus = min(Delta, Delta_max)
//   theta[i,0] ~ N(mu0[i], V0[i])
// Observation equation (2.2), item difficulty noise eps ~ N(0, sigma^2) integrated out:
//   Pr(X = 1) = E_eps[ logistic(theta[i,t] - a[i,t,s] + varphi[i,t] + eta[i,t,s] + eps) ]
// Random effects:
//   varphi[i,t] ~ N(0, 1/delta[i])
//   eta[i,t,.] ~ N(0, tau[i]^-1 I | sum_s eta[i,t,s] = 0)
// Priors (Section 3.1): pi(c_i) flat on c_i > 0, pi(phi) = phi^-3/2,
//   pi(delta_i) = delta_i^-3/2, pi(tau_i) = tau_i^-3/2.
//
// Parameterisation: non-centred for theta (standardised system innovations),
// varphi (standardised) and eta (orthonormal sum-to-zero basis, standardised).
// Items within a test share the same linear predictor, so the likelihood
// uses the per-test count of correct answers.
functions {
  // Isometric map R^n -> {x in R^(n+1): sum(x) = 0} (orthonormal Helmert basis,
  // same construction as Stan's sum_to_zero_vector transform).
  vector sum_to_zero_iso(vector y) {
    int n = rows(y);
    vector[n + 1] z = rep_vector(0, n + 1);
    real sum_w = 0;
    for (ii in 1:n) {
      int i = n - ii + 1;
      real w = y[i] / sqrt(i * (i + 1.0));
      sum_w += w;
      z[i] += sum_w;
      z[i + 1] -= w * i;
    }
    return z;
  }
}
data {
  int<lower=1> N;                       // persons
  real rho;
  real<lower=0> sigma;
  real<lower=0> Delta_max;
  vector[N] mu0;
  vector<lower=0>[N] V0;
  array[N] int<lower=1> T;              // test days per person
  int<lower=1> D;                       // sum(T)
  vector<lower=0>[D] Delta;             // time lapses, person-major
  array[D] int<lower=1> S;              // tests per day, person-major
  int<lower=1> J;                       // total tests (= sum(S)), ordered person, day, test
  vector[J] a;                          // ensemble mean difficulty
  array[J] int<lower=0> K;              // items per test
  array[J] int<lower=0> y;              // number correct per test
  int<lower=2> n_quad;                  // Gauss-Hermite nodes for the eps integral
}
transformed data {
  int E = 0;                            // free test effects
  array[D] int day_person;
  array[J] int test_day;
  vector[D] Delta_plus;
  vector[n_quad] gh_x;                  // nodes on the eps ~ N(0, sigma^2) scale
  vector[n_quad] gh_logw;               // log weights (sum to 1)
  {
    int d = 0;
    int j = 0;
    for (i in 1:N) {
      for (t in 1:T[i]) {
        d += 1;
        day_person[d] = i;
        Delta_plus[d] = fmin(Delta[d], Delta_max);
        E += S[d] - 1;
        for (s in 1:S[d]) {
          j += 1;
          test_day[j] = d;
        }
      }
    }
  }
  {
    // Golub-Welsch for physicists' Hermite polynomials
    matrix[n_quad, n_quad] Jm = rep_matrix(0, n_quad, n_quad);
    for (k in 1:(n_quad - 1)) {
      Jm[k, k + 1] = sqrt(k / 2.0);
      Jm[k + 1, k] = Jm[k, k + 1];
    }
    vector[n_quad] ev = eigenvalues_sym(Jm);
    matrix[n_quad, n_quad] evec = eigenvectors_sym(Jm);
    for (q in 1:n_quad) {
      gh_x[q] = sqrt(2.0) * sigma * ev[q];
      gh_logw[q] = 2 * log(abs(evec[1, q]));   // sqrt(pi) * v1^2 / sqrt(pi)
    }
    gh_logw -= log_sum_exp(gh_logw);
  }
}
parameters {
  vector<lower=0>[N] c;
  real<lower=0> phi;
  vector<lower=0>[N] delta;
  vector<lower=0>[N] tau;
  vector[N + D] theta_raw;              // standardised theta_{i,0} and innovations
  vector[D] varphi_raw;                 // standardised daily effects
  vector[E] eta_raw;                    // standardised test effects (orthonormal basis)
}
transformed parameters {
  vector[N + D] theta;                  // theta_{i,0..T_i}, person-major
  vector[D] varphi = varphi_raw ./ sqrt(delta[day_person]);
  vector[J] eta = rep_vector(0, J);
  {
    int d = 0;
    int k = 0;
    for (i in 1:N) {
      k += 1;
      theta[k] = mu0[i] + sqrt(V0[i]) * theta_raw[k];
      for (t in 1:T[i]) {
        d += 1;
        k += 1;
        theta[k] = theta[k - 1] + c[i] * (1 - rho * theta[k - 1]) * Delta_plus[d]
                   + sqrt(Delta[d] / phi) * theta_raw[k];
      }
    }
  }
  {
    int j = 0;
    int e = 0;
    for (d in 1:D) {
      if (S[d] > 1) {
        eta[(j + 1):(j + S[d])] = sum_to_zero_iso(eta_raw[(e + 1):(e + S[d] - 1)])
                                  / sqrt(tau[day_person[d]]);
        e += S[d] - 1;
      }
      j += S[d];
    }
  }
}
model {
  // priors on scale/precision parameters; c has a flat prior on (0, inf)
  target += -1.5 * log(phi);
  target += -1.5 * sum(log(delta));
  target += -1.5 * sum(log(tau));

  // latent structure (non-centred)
  target += std_normal_lpdf(theta_raw);
  target += std_normal_lpdf(varphi_raw);
  target += std_normal_lpdf(eta_raw);

  // likelihood: Pr(X=1 | m) = sum_q w_q logistic(m + x_q)
  {
    int d = 0;
    int pos = 0;
    vector[J] m;
    array[D] int day_theta;             // index of theta_{i,t} in theta
    for (i in 1:N) {
      pos += 1;                         // theta_{i,0}
      for (t in 1:T[i]) {
        d += 1;
        pos += 1;
        day_theta[d] = pos;
      }
    }
    m = theta[day_theta[test_day]] - a + varphi[test_day] + eta;
    for (j in 1:J) {
      vector[n_quad] u = m[j] + gh_x;
      target += y[j] * log_sum_exp(gh_logw + log_inv_logit(u))
                + (K[j] - y[j]) * log_sum_exp(gh_logw + log_inv_logit(-u));
    }
  }
}
