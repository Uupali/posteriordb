data {
  int<lower=1> N;
  int<lower=1> T;
  int<lower=1> S;
  int<lower=1> K;
  array[N, T] real delta_plus;
  array[N, T, S] real a;
  array[N, T, S, K] int<lower=0, upper=1> X;
  real<lower=0> sigma;
  real rho;
}

parameters {
  array[N] vector[T] theta_raw;      // standardized innovations
  vector<lower=0>[N] c;
  real<lower=0> phi;
  vector[N] theta0;
}

transformed parameters {
  array[N] vector[T] theta;
  for (i in 1:N) {
    theta[i, 1] = theta0[i] + c[i] * (1 - rho * theta0[i]) * delta_plus[i, 1]
                  + theta_raw[i, 1] * sqrt(delta_plus[i, 1] / phi);
    for (t in 2:T) {
      theta[i, t] = theta[i, t-1] + c[i] * (1 - rho * theta[i, t-1]) * delta_plus[i, t]
                    + theta_raw[i, t] * sqrt(delta_plus[i, t] / phi);
    }
  }
}

model {
  // priors
  theta0 ~ normal(0, 1);
  c ~ normal(0, 0.1) T[0, ];
  phi ~ normal(20, 10) T[0, ];
  for (i in 1:N) {
    theta_raw[i] ~ normal(0, 1);
  }

  // observation model
  for (i in 1:N) {
    for (t in 1:T) {
      for (s in 1:S) {
        for (k in 1:K) {
          X[i, t, s, k] ~ bernoulli_logit(theta[i, t] - a[i, t, s]);
        }
      }
    }
  }
}
