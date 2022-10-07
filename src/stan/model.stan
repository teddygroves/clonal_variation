functions {
#include custom_functions.stan
}
data {
  int<lower=1> N;
  int<lower=1> N_medium;
  int<lower=1> K;                                // either protein or insertion method
  int<lower=1,upper=N_medium> medium[N];
  int<lower=1,upper=K> kk[N];
  vector[N] y;
  int<lower=0,upper=1> likelihood;
}
transformed data {
  real ysd = sd(y);
  real ym = mean(y);
  vector[N] y_std = standardise_vector(y, ym, ysd);
}
parameters {
  real<lower=1> nu;
  array[K, N_medium] real yhat_std;
  array[K, N_medium] real a_s_z;
  vector[K] mu_s_std;
  vector<lower=0>[K] tau_s;
}
transformed parameters {
  real<lower=0> sigma_std[K, N_medium];
  real<lower=0> sigma[K, N_medium];
  array[K, N_medium] real a_s;
  real yhat[K, N_medium];
  for (k in 1:K){
    for (m in 1:N_medium){
      a_s[k, m] = a_s_z[k, m] * tau_s[k];
      sigma_std[k, m] = exp(mu_s_std[k] + a_s[k, m]);
      sigma[k, m] = sigma_std[k, m] * ysd;
      yhat[k, m] = ym + yhat_std[k, m] * ysd;
    }
  }
}
model {
  // priors
  nu ~ gamma(2, 0.1);
  to_array_1d(yhat_std) ~ normal(0, 1);
  to_array_1d(a_s_z) ~ normal(0, 1);
  mu_s_std ~ normal(0, 1);
  tau_s ~ normal(0, 1);
  // likelihood
  if (likelihood){
    for (n in 1:N){
      int k = kk[n];
      int m = medium[n];
      y_std[n] ~ student_t(nu, yhat_std[k, m], sigma_std[k, m]);
    }
  }
}
generated quantities {
  vector[N] yrep;
  vector[N] llik;
  vector[K] mu_s = ysd * exp(mu_s_std);
  for (n in 1:N){
    int k = kk[n];
    int m = medium[n];
    yrep[n] = ym + student_t_rng(nu, yhat_std[k, m], sigma_std[k, m]) * ysd;
    llik[n] = student_t_lpdf(y_std[n] | nu, yhat_std[k, m], sigma_std[k, m]);
  }
}
