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
  vector[T] theta;
  vector[T] phi_daily;          // daily random effects
  real<lower=0> c;
  real<lower=0> phi;            // system precision
  real<lower=0> delta_prec;     // precision of daily effects
  real theta0;
}

model {
  // priors
  theta0 ~ normal(0, 1);
  c ~ normal(0, 0.1) T[0, ];
  phi ~ normal(20, 10) T[0, ];
  delta_prec ~ normal(1, 1) T[0, ];

  // daily effects
  phi_daily ~ normal(0, inv_sqrt(delta_prec));

  // system equation
  theta[1] ~ normal(theta0 + c * (1 - rho * theta0) * delta_plus[1],
                    sqrt(delta_plus[1] / phi));
  for (t in 2:T) {
    theta[t] ~ normal(theta[t-1] + c * (1 - rho * theta[t-1]) * delta_plus[t],
                      sqrt(delta_plus[t] / phi));
  }

  // observation model with daily effect
  for (t in 1:T) {
    for (s in 1:S) {
      for (k in 1:K) {
        X[t, s, k] ~ bernoulli_logit(theta[t] - a[t, s] + phi_daily[t]);
      }
    }
  }
}
