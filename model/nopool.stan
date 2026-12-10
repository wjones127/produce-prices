// No-pooling baseline: each item independently gets
//   y ~ student_t(nu_i, a_i + f_i(t) + s_i(t), sigma_i * exp(beta_i * lads))
// with its own HSGP trend f_i (lengthscale floor and pinned basis as in decomp.stan) and Fourier
// seasonality with fixed normal(0, 0.2 / k) priors. Nothing is shared across items, so the
// posterior factorises; fitting all items in one program is the same as fitting them one by one.
// Reuses the data layout of decomp.stan (extra fields are ignored), including its per-item
// whitening of (a_i, W[:, i]) (a constant affine map; see decomp.stan).
functions {
  vector spd_se(real alpha, real ell, vector sqrt_lambda) {
    return alpha * sqrt(ell) * pow(2 * pi(), 0.25) * exp(-0.25 * square(ell * sqrt_lambda));
  }
}
data {
  int<lower=1> N;
  int<lower=1> I;
  int<lower=1> T;
  int<lower=1> M;
  int<lower=2> K2;
  array[N] int<lower=1, upper=I> item;
  array[N] int<lower=1, upper=T> tt;
  vector[N] y;
  vector[N] lads;
  matrix[T, M] PHI;
  array[I] vector[M + 1] CEN;
  array[I] matrix[M + 1, M + 1] LCOV;
  vector[M] sqrt_lambda;
  matrix[T, K2] FOUR;
  vector[K2] harm_scale;
  vector[I] ybar;
  real ell_floor;
  real ell_mu;
  real<lower=0> ell_sd;
  int<lower=0> Np;
  array[Np] int<lower=1, upper=I> item_p;
  array[Np] int<lower=1, upper=T> tt_p;
  vector[Np] lads_p;
}
transformed data {
  array[N] int lin = tt;
  for (n in 1:N) lin[n] = (item[n] - 1) * T + tt[n];
}
parameters {
  matrix[M + 1, I] u;  // whitened (a_i, W[:, i])
  vector<lower=ell_floor>[I] ell;
  vector<lower=0>[I] alpha;
  matrix[K2, I] b_raw;
  vector<lower=0>[I] sigma;
  vector[I] beta;
  vector<lower=1>[I] nu;
}
transformed parameters {
  vector[I] a;
  matrix[M, I] W;  // HSGP coefficients
  for (i in 1:I) {
    vector[M + 1] aw = CEN[i] + LCOV[i] * u[:, i];
    a[i] = aw[1];
    W[:, i] = aw[2:(M + 1)];
  }
}
model {
  matrix[T, I] F = PHI * W + FOUR * diag_pre_multiply(0.2 * harm_scale, b_raw);
  for (i in 1:I) W[:, i] ~ normal(0, spd_se(alpha[i], ell[i], sqrt_lambda));
  a ~ normal(ybar, 0.5);
  ell ~ lognormal(ell_mu, ell_sd);
  alpha ~ normal(0, 0.3);
  to_vector(b_raw) ~ std_normal();
  sigma ~ normal(0, 0.3);
  beta ~ normal(0, 0.1);
  nu ~ gamma(2, 0.1);
  y ~ student_t(nu[item], a[item] + to_vector(F)[lin], sigma[item] .* exp(beta[item] .* lads));
}
generated quantities {
  vector[Np] mu_p;
  vector[Np] y_p;
  for (n in 1:Np) {
    int i = item_p[n];
    int t = tt_p[n];
    mu_p[n] = a[i] + PHI[t] * W[:, i] + FOUR[t] * (0.2 * harm_scale .* b_raw[:, i]);
    y_p[n] = student_t_rng(nu[i], mu_p[n], sigma[i] * exp(beta[i] * lads_p[n]));
  }
}
