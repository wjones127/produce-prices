// Seasonal decomposition of weekly advertised produce prices (tickets/0002).
//
//   y[n] ~ student_t(nu[i], a[i] + g(t) + d_i(t) + s_i(t), sigma[n])
//   log sigma[n] = log sigma_item[i] + beta * (log ads[n] - item mean)
//
// g: shared trend (HSGP, SE kernel), pinned to 0 at the first training date via the basis
//    (PHI rows are phi(t) - phi(t0)), so a[i] is the item's level at t0.
// d_i: item drift (HSGP, shared lengthscale, same pinned basis), per-item amplitude partially
//      pooled. The drift coefficients sum to zero across items for every basis function, so
//      sum_i d_i(t) = 0 and g is the item-average trend.
// Sampled as each item's total trend coefficients V[:, i] = b_g + w_i (b_g = mean_i V[:, i],
// w_i = V[:, i] - b_g): a linear bijection with constant Jacobian, so the priors on b_g and the
// sum-to-zero w_i are unchanged, but each item's likelihood depends on its own V[:, i] only.
// Sampling b_g and w_i separately coupled g to every item and ran at tree depth ~10.
// Each item's block (a[i], V[:, i]) is further whitened: (a[i], V[:, i]) = CEN[i] + LCOV[i] * u[:, i]
// where LCOV[i] is the Cholesky factor of an approximate posterior covariance computed in
// model/common.py from the data and nominal hyperparameters (a fixed block-dense metric). The
// map is constant, so the Jacobian is constant and the posterior is unchanged; without it the
// near-collinear pinned basis left a shared direction with R-hat 1.12 after 4000 draws.
// HSGP boundary factor and basis size are set in model/common.py:HSGPConfig (see there for why
// c is sized for lengthscales up to 2.5 years rather than the prior's whole range).
// s_i: centred Fourier terms, K harmonics with 1/k scale, regularized horseshoe on the item's
//      seasonal scale so items without a repeatable season shrink towards 0. The half-Cauchy
//      scales are written as half-normal x sqrt(inv-gamma(1/2, 1/2)); same prior, easier tails.
// nu_i, sigma_item_i: partially pooled on the log scale.
//
// Parameterisation. Every item has ~390 observations, so the data pin down each item's
// coefficients far more tightly than the priors do. That is the regime where centred
// parameterisations sample well and non-centred ones form scale-coefficient "bananas"; an
// all-non-centred first version ran at tree depth 10. GP, drift, noise and tail effects are
// centred. The seasonal block is switchable (season_centred) because the horseshoe's null items
// are the weak-data case.
//
// The Student-t normalising constants are summed once per item rather than per observation.
// model/common.py:forward mirrors this program; keep them in sync.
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
  array[I] vector[M + 1] CEN;  // whitening centre for (a[i], V[:, i])
  array[I] matrix[M + 1, M + 1] LCOV;  // whitening Cholesky factor
  vector[M] sqrt_lambda;
  matrix[T, K2] FOUR;
  vector[K2] harm_scale;
  vector[I] ybar;
  real ell_floor;
  real ell_mu;
  real<lower=0> ell_sd;
  // prior hyperparameters
  real<lower=0> pr_alpha_g_sd;
  real pr_log_alpha_d_mu;
  real<lower=0> pr_log_alpha_d_mu_sd;
  real<lower=0> pr_log_alpha_d_sd_sd;
  real<lower=0> pr_a_sd;
  real<lower=0> pr_tau0;
  real<lower=0> pr_slab_scale;
  real<lower=0> pr_slab_df;
  real pr_log_sigma_mu;
  real<lower=0> pr_log_sigma_mu_sd;
  real<lower=0> pr_log_sigma_sd_sd;
  real<lower=0> pr_beta_sd;
  real pr_log_nu_mu;
  real<lower=0> pr_log_nu_mu_sd;
  real<lower=0> pr_log_nu_sd_sd;
  int<lower=0, upper=1> season_centred;
  // predictions
  int<lower=0> Np;
  array[Np] int<lower=1, upper=I> item_p;
  array[Np] int<lower=1, upper=T> tt_p;
  vector[Np] lads_p;
  int<lower=0, upper=1> prior_only;
}
transformed data {
  array[N] int lin = tt;  // linear index into a T x I column-major matrix
  vector[I] n_item = rep_vector(0, I);
  for (n in 1:N) {
    lin[n] = (item[n] - 1) * T + tt[n];
    n_item[item[n]] += 1;
  }
  matrix[T, M + K2] BASIS = append_col(PHI, FOUR);
}
parameters {
  real<lower=ell_floor> ell_g;
  real<lower=0> alpha_g;
  real<lower=ell_floor> ell_d;
  real log_alpha_d_mu;
  real<lower=0> log_alpha_d_sd;
  vector[I] log_alpha_d;
  matrix[M + 1, I] u;  // whitened (a[i], V[:, i])
  matrix[K2, I] s_raw;
  real<lower=0> tau_n;
  real<lower=0> tau_ig;
  vector<lower=0>[I] lambda_n;
  vector<lower=0>[I] lambda_ig;
  real<lower=0> c2_s;
  real log_sigma_mu;
  real<lower=0> log_sigma_sd;
  vector[I] log_sigma_item;
  real beta;
  real log_nu_mu;
  real<lower=0> log_nu_sd;
  vector[I] log_nu_m1;  // log(nu - 1)
}
transformed parameters {
  vector[I] a;
  matrix[M, I] V;  // b_g + w_i per item
  for (i in 1:I) {
    vector[M + 1] av = CEN[i] + LCOV[i] * u[:, i];
    a[i] = av[1];
    V[:, i] = av[2:(M + 1)];
  }
  real tau_s = pr_tau0 * tau_n * sqrt(tau_ig);
  vector[I] lambda_s = lambda_n .* sqrt(lambda_ig);
  // regularized horseshoe: per-item scale of the harmonic-1 coefficients
  vector[I] season_scale
      = tau_s * sqrt(c2_s * square(lambda_s) ./ (c2_s + square(tau_s) * square(lambda_s)));
}
model {
  matrix[K2, I] s_sd = harm_scale * season_scale';
  matrix[K2, I] B = season_centred ? s_raw : s_raw .* s_sd;
  vector[M] b_g = V * rep_vector(1.0 / I, I);
  matrix[M, I] W = V - rep_matrix(b_g, I);  // rows sum to zero
  matrix[T, I] DS = BASIS * append_row(V, B);  // g + d_i + s_i
  vector[M] spd_d = spd_se(1.0, ell_d, sqrt_lambda);
  vector[I] alpha_d = exp(log_alpha_d);
  vector[I] nu = 1 + exp(log_nu_m1);

  // priors
  a ~ normal(ybar, pr_a_sd);
  ell_g ~ lognormal(ell_mu, ell_sd);
  ell_d ~ lognormal(ell_mu, ell_sd);
  alpha_g ~ normal(0, pr_alpha_g_sd);
  b_g ~ normal(0, spd_se(alpha_g, ell_g, sqrt_lambda));
  log_alpha_d_mu ~ normal(pr_log_alpha_d_mu, pr_log_alpha_d_mu_sd);
  log_alpha_d_sd ~ normal(0, pr_log_alpha_d_sd_sd);
  log_alpha_d ~ normal(log_alpha_d_mu, log_alpha_d_sd);
  for (j in 1:M) W[j] ~ normal(0, spd_d[j] * alpha_d);  // on the sum-to-zero subspace
  if (season_centred) to_vector(s_raw) ~ normal(0, to_vector(s_sd));
  else to_vector(s_raw) ~ std_normal();
  tau_n ~ std_normal();
  tau_ig ~ inv_gamma(0.5, 0.5);
  lambda_n ~ std_normal();
  lambda_ig ~ inv_gamma(0.5, 0.5);
  c2_s ~ inv_gamma(0.5 * pr_slab_df, 0.5 * pr_slab_df * square(pr_slab_scale));
  log_sigma_mu ~ normal(pr_log_sigma_mu, pr_log_sigma_mu_sd);
  log_sigma_sd ~ normal(0, pr_log_sigma_sd_sd);
  log_sigma_item ~ normal(log_sigma_mu, log_sigma_sd);
  beta ~ normal(0, pr_beta_sd);
  log_nu_mu ~ normal(pr_log_nu_mu, pr_log_nu_mu_sd);
  log_nu_sd ~ normal(0, pr_log_nu_sd_sd);
  log_nu_m1 ~ normal(log_nu_mu, log_nu_sd);

  if (!prior_only) {
    // Student-t log density with the per-item normalising constants summed once per item.
    vector[N] mu = a[item] + to_vector(DS)[lin];
    vector[N] log_sig = log_sigma_item[item] + beta * lads;
    vector[N] nu_n = nu[item];
    target += dot_product(n_item, lgamma(0.5 * (nu + 1)) - lgamma(0.5 * nu) - 0.5 * log(nu * pi()));
    target += -sum(log_sig)
              - 0.5 * dot_product(nu_n + 1, log1p(square((y - mu) .* exp(-log_sig)) ./ nu_n));
  }
}
generated quantities {
  vector[M] b_g = V * rep_vector(1.0 / I, I);
  matrix[M, I] w_d = V - rep_matrix(b_g, I);
  matrix[K2, I] B = season_centred ? s_raw : s_raw .* (harm_scale * season_scale');
  vector[Np] mu_p;
  vector[Np] y_p;
  {
    vector[I] nu = 1 + exp(log_nu_m1);
    for (n in 1:Np) {
      int i = item_p[n];
      int t = tt_p[n];
      mu_p[n] = a[i] + PHI[t] * V[:, i] + FOUR[t] * B[:, i];
      y_p[n] = student_t_rng(nu[i], mu_p[n], exp(log_sigma_item[i] + beta * lads_p[n]));
    }
  }
}
