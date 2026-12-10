// Non-centered Dynamic IRT (single examinee)
// Matches dynamic_irt_1person.json

data {
  int<lower=1> T;
  int<lower=1> S;
  int<lower=1> K;
  vector[T] delta_plus;
  matrix[T, S] a;
  array[T, S, K] int<lower=0, upper=1> X;
  real<lower=0> sigma;
  real rho;
}

parameters {
  vector[T] theta_raw;               // standardized innovations
  real<lower=0> c;
  real<lower=0> phi;
  real theta0;
}

transformed parameters {
  vector[T] theta;
  theta[1] = theta0 + c * (1 - rho * theta0) * delta_plus[1]
             + theta_raw[1] * sqrt(delta_plus[1] / phi);
  for (t in 2:T) {
    theta[t] = theta[t-1] + c * (1 - rho * theta[t-1]) * delta_plus[t]
               + theta_raw[t] * sqrt(delta_plus[t] / phi);
  }
}

model {
  // priors
  theta0 ~ normal(0, 1);
  c ~ normal(0, 0.1) T[0, ];
  phi ~ normal(20, 10) T[0, ];
  theta_raw ~ normal(0, 1);         // non-centered innovations

  // observation model
  for (t in 1:T) {
    for (s in 1:S) {
      for (k in 1:K) {
        X[t, s, k] ~ bernoulli_logit(theta[t] - a[t, s]);
      }
    }
  }
}
