# One-parameter DIR model (Wang, Berger & Burdick 2013): Stan implementation

## (a) Model as implemented

For persons i = 1..N, days t = 1..T_i, tests s = 1..S_{i,t}, items l = 1..K_{i,t,s}:

- Δ⁺_{i,t} = min(Δ_{i,t}, Δ_Tmax)
- System equation: θ_{i,t} ~ N(θ_{i,t-1} + c_i (1 − ρ θ_{i,t-1}) Δ⁺_{i,t}, Δ_{i,t}/φ)
- Initial ability: θ_{i,0} ~ N(μ0_i, V0_i)
- Daily effects: φ_{i,t} ~ N(0, 1/δ_i)
- Test effects: η_{i,t} ~ N_S(0, τ_i⁻¹ I | Σ_s η_{i,t,s} = 0). Density of the free part η*: τ_i^{(S−1)/2} exp(−τ_i η*'(I + 11')η*/2), as in (3.6). If S_{i,t} = 1 then η = 0.
- Observations, with the item deviation ε ~ N(0, σ²) integrated out:
  P(X_{i,t,s,l} = 1) = ∫ logistic(m_{i,t,s} + ε) N(ε; 0, σ²) dε, where m = θ_{i,t} − a_{i,t,s} + φ_{i,t} + η_{i,t,s}
- Priors: π(c_i) ∝ 1{c_i > 0}, π(φ) = φ^{−3/2}, π(δ_i) = δ_i^{−3/2}, π(τ_i) = τ_i^{−3/2}

The logistic-normal integral is computed with 40-node Gauss–Hermite quadrature, in log space with log_sum_exp and log_inv_logit. For P(X = 0) the integrand is logistic(−m − ε). With σ = 0.7333 the error against a 150-node rule is below 2e-15 for m in [−10, 10]. All items in a test share m, so the data are reduced to counts per test (n_correct, n_wrong).

## (b) Parameterisation, data and the map g

**Data block:**
- N, T[N], D = ΣT, Delta[D] (person-major), Delta_max, rho, sigma, mu0[N], V0[N]
- S[D]: tests per day
- n_tests: total number of tests
- per test: a, n_correct, n_wrong
- n_gh, gh_x, gh_w: Gauss–Hermite nodes and weights in physicists' convention, produced by numpy `hermgauss` in the adapter

**Parameters y:**
- c, phi, delta, tau: positive, identical to the canonical values
- z_theta[N + D]: for each person, z_{i,0} followed by z_{i,1..T_i}
- z_varphi[D]
- z_eta[E]

**Non-centred map** (x as a function of y, built in transformed parameters):
- θ_{i,0} = μ0_i + √V0_i · z_{i,0}
- θ_{i,t} = θ_{i,t−1} + c_i (1 − ρ θ_{i,t−1}) Δ⁺_{i,t} + √(Δ_{i,t}/φ) · z_{i,t}
- φ_{i,t} = z^φ_{i,t} / √δ_i
- η_{i,t} = Q_S z^η_{i,t} / √τ_i. Q_S is the S × (S−1) Helmert contrast matrix: column k has 1/√(k(k+1)) in rows 1..k and −k/√(k(k+1)) in row k+1. Its columns are orthonormal and orthogonal to 1, so η has exactly the singular N(0, τ⁻¹ I | sum = 0) distribution.

The model block adds std_normal on all z, plus the three −1.5·log priors and the likelihood. With the Jacobian switched off, target(y) is the density of y.

**Inverse map g** (in adapter.py):
- z_{i,0} = (θ_{i,0} − μ0_i)/√V0_i
- z_{i,t} = (θ_{i,t} − θ_{i,t−1} − c_i(1 − ρθ_{i,t−1})Δ⁺_{i,t}) · √(φ/Δ_{i,t})
- z^φ = √δ_i · φ_{i,t}
- z^η = √τ_i · Q_S' [η*; −Σ η*]

**Jacobian.** dg/dx is block-triangular: (c, φ, δ, τ) map to themselves, and θ enters each z_{i,t} only through θ_{i,t} and θ_{i,t−1}. So

log|det dg/dx| = Σ_i [ −½ log V0_i + Σ_t ( ½ log φ − ½ log Δ_{i,t} + ½ log δ_i + ((S_{i,t} − 1)/2) log τ_i + ½ log S_{i,t} ) ]

The last term is log|det (Q*_S)⁻¹| = ½ log S, where Q*_S is the first S − 1 rows of Q_S, because Q*' (I + 11') Q* = I. It is a constant, kept only for exactness.

**Independent check.** I wrote a direct numpy evaluation of the canonical density (3.6)/(C.1), with ε integrated on a fine grid. At all 30 test points it differs from the harness value log p(x) by a constant, with a spread of 1.6e-10.

## (c) Decisions and interpretations

1. **Marginalising ε, ν and Y.** The paper's Gibbs sampler augments with the latent normal Y and the Kolmogorov–Smirnov scale ν, and integrates out ε. That augmentation is exact (Andrews–Mallows), so integrating Y and ν back out gives the logistic likelihood with ε inside it. The canonical parameters exclude ε_{i,t,s,l}, so it must be integrated out too. This gives the logistic-normal marginal above. No closed form exists, so I use quadrature that is accurate to machine precision.
2. **Noise variance and growth term.** The system-noise variance uses the untruncated Δ_{i,t}; only the growth term uses Δ⁺. This follows (2.3) and (3.6).
3. **Normalising constant of the η prior.** The paper writes the η* density without the √S_{i,t} normalising constant (Σ⁻¹ = I + 11' has determinant S). That factor is a data constant and does not matter.
4. **Gibbs full conditionals.** The gamma shapes in A.5, A.7 and A.8 agree with the τ^{−3/2}, δ^{−3/2} and φ^{−3/2} priors combined with (3.6). There is no inconsistency to resolve.
5. **Prior support of c_i.** The prior is flat on c_i > 0. The paper's I{c_i ≥ 0} differs only at a single point.
6. **Initial ability prior.** The group-level (μ_G, V_G) for θ_{i,0} is supplied per person as mu0/V0.
7. **Treatment of ρ, σ and Δ.** ρ, σ and Δ are known, as stated in the model summary in Section 2.3.
8. **Why non-centring.** The daily and test effects are informed only weakly, by a few items each. The innovations of θ are small and heavily smoothed, since Δ/φ is about 0.04 per step. Non-centring removes the funnels in δ, τ and φ and the strong serial correlation of the θ path. The data then inform combinations of roughly independent standard-normal coordinates.
