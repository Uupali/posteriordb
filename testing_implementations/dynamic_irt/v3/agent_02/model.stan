// One-parameter Dynamic Item Response (DIR) model
// Wang, Berger and Burdick (2013), Annals of Applied Statistics 7(1), 126-153.
//
// Posterior (3.6)/(C.1) with the latent Y, nu and epsilon integrated out:
//   Pr(X = 1 | m) = E_eps[ logistic(m + eps) ],  eps ~ N(0, sigma^2),
//   m = theta_{i,t} - a_{i,t,s} + varphi_{i,t} + eta_{i,t,s}.
// The logistic-normal integral is evaluated by Gauss-Hermite quadrature
// (nodes/weights passed as data). Items within a test share m, so the
// likelihood of a test only needs its numbers of correct and incorrect answers.
//
// Non-centred parameterisation of theta (system innovations), varphi and eta.
data {
  int<lower=1> N;                        // persons
  array[N] int<lower=1> T;               // test days per person
  int<lower=1> D;                        // sum(T)
  vector<lower=0>[D] Delta;              // time lapses Delta_{i,t}, person-major
  real<lower=0> Delta_max;               // Delta_Tmax
  real rho;                              // known growth-correction parameter
  real<lower=0> sigma;                   // sd of item difficulty deviations
  vector[N] mu0;                         // prior mean of theta_{i,0}
  vector<lower=0>[N] V0;                 // prior variance of theta_{i,0}
  array[D] int<lower=1> S;               // tests per day
  int<lower=1> n_tests;                  // sum(S)
  vector[n_tests] a;                     // ensemble mean difficulty per test
  array[n_tests] int<lower=0> n_correct; // number of X = 1 in each test
  array[n_tests] int<lower=0> n_wrong;   // number of X = 0 in each test
  int<lower=1> n_gh;                     // Gauss-Hermite nodes
  vector[n_gh] gh_x;                     // physicists' Hermite nodes
  vector[n_gh] gh_w;                     // corresponding weights
}
transformed data {
  int E = n_tests - D;                   // free test effects
  vector[D] Delta_plus;
  vector[D] sd_w = sqrt(Delta);          // innovation sd is sd_w / sqrt(phi)
  vector[n_gh] eps_node = sqrt2() * sigma * gh_x;
  vector[n_gh] log_w = log(gh_w) - 0.5 * log(pi());
  for (d in 1:D) Delta_plus[d] = fmin(Delta[d], Delta_max);
}
parameters {
  vector<lower=0>[N] c;                  // average growth rates
  real<lower=0> phi;                     // precision of system noise
  vector<lower=0>[N] delta;              // precision of daily effects
  vector<lower=0>[N] tau;                // precision of test effects
  vector[N + D] z_theta;                 // std. innovations: theta_{i,0}, then w_{i,t}
  vector[D] z_varphi;                    // std. daily effects
  vector[E] z_eta;                       // std. coordinates of test effects in a
                                         //   Helmert basis of the sum-to-zero subspace
}
transformed parameters {
  vector[N + D] theta;
  vector[D] varphi;
  vector[n_tests] eta;
  {
    int pos = 0;  // index into theta / z_theta
    int d = 0;    // day index
    int ts = 0;   // test index
    int e = 0;    // free eta index
    real inv_sqrt_phi = inv_sqrt(phi);
    for (i in 1:N) {
      real inv_sqrt_delta = inv_sqrt(delta[i]);
      real inv_sqrt_tau = inv_sqrt(tau[i]);
      pos += 1;
      theta[pos] = mu0[i] + sqrt(V0[i]) * z_theta[pos];
      for (t in 1:T[i]) {
        d += 1;
        pos += 1;
        theta[pos] = theta[pos - 1]
                     + c[i] * (1 - rho * theta[pos - 1]) * Delta_plus[d]
                     + sd_w[d] * inv_sqrt_phi * z_theta[pos];
        varphi[d] = inv_sqrt_delta * z_varphi[d];
        // eta_{i,t} = Q z / sqrt(tau), Q = S x (S-1) Helmert contrasts
        // (orthonormal columns, orthogonal to 1) => N(0, tau^-1 I | sum = 0)
        {
          int Sd = S[d];
          vector[Sd] eta_d = rep_vector(0, Sd);
          for (k in 1:(Sd - 1)) {
            real zk = z_eta[e + k] / sqrt(k * (k + 1.0));
            eta_d[1:k] += zk;
            eta_d[k + 1] -= k * zk;
          }
          eta[(ts + 1):(ts + Sd)] = inv_sqrt_tau * eta_d;
          ts += Sd;
          e += Sd - 1;
        }
      }
    }
  }
}
model {
  // priors: pi(c_i) flat on c_i > 0; pi(phi) = phi^-3/2;
  //         pi(delta_i) = delta_i^-3/2; pi(tau_i) = tau_i^-3/2
  target += -1.5 * log(phi);
  target += -1.5 * sum(log(delta));
  target += -1.5 * sum(log(tau));

  // theta_{i,0} ~ N(mu0, V0), w_{i,t} ~ N(0, Delta/phi),
  // varphi ~ N(0, 1/delta), eta | sum = 0 ~ N(0, tau^-1 I), all non-centred
  target += std_normal_lpdf(z_theta);
  target += std_normal_lpdf(z_varphi);
  target += std_normal_lpdf(z_eta);

  // observations: logistic-normal (epsilon integrated out)
  {
    int pos = 0;
    int d = 0;
    int ts = 0;
    for (i in 1:N) {
      pos += 1;
      for (t in 1:T[i]) {
        d += 1;
        pos += 1;
        for (s in 1:S[d]) {
          real m;
          ts += 1;
          m = theta[pos] - a[ts] + varphi[d] + eta[ts];
          if (n_correct[ts] > 0)
            target += n_correct[ts] * log_sum_exp(log_w + log_inv_logit(m + eps_node));
          if (n_wrong[ts] > 0)
            target += n_wrong[ts] * log_sum_exp(log_w + log_inv_logit(-m - eps_node));
        }
      }
    }
  }
}
