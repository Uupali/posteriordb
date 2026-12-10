# Dynamic Item Response (DIR) Models

**Source:** Wang, Xiaojing, James O. Berger, and Donald S. Burdick.  
*"Bayesian Analysis of Dynamic Item Response Models in Educational Testing."*  
*The Annals of Applied Statistics* 7, no. 1 (2013): 126–153.  
DOI: 10.1214/12-AOAS608. arXiv:1304.4441.

---

## What is Item Response Theory?

Item response theory (IRT) is a framework for modeling the probability that a person answers a test item correctly. In the simplest one-parameter version (the Rasch model), the probability depends only on the difference between the person’s ability and the item’s difficulty:

$$
P(X_{il} = 1 \mid \theta_i, d_l) = \frac{\exp(\theta_i - d_l)}{1 + \exp(\theta_i - d_l)}.
$$

Here $\theta_i$ is the latent ability of person $i$ and $d_l$ is the difficulty of item $l$. The model assumes that, once ability and difficulty are known, the responses to different items are independent. This is called the local independence assumption.

This works well when each person takes a single test and ability can be treated as fixed. It becomes inadequate when the same people are tested repeatedly over time.

---

## Why a Dynamic Model Is Needed

In systems such as MetaMetrics’ Computer Adaptive Instruction and Testing (CAIT) program, students take reading tests on many different days, often months apart. Three problems arise:

1. **Ability changes.** Students learn, and they can also lose proficiency during long breaks (for example, summer vacations). A single fixed $\theta_i$ cannot represent this.

2. **Local independence fails.** On any given day a student may be tired, ill, or highly motivated. Items that belong to the same passage share extra dependence because understanding the passage affects all of them. Standard IRT ignores these day-level and passage-level effects.

3. **Item difficulties are only approximately known.** In CAIT the items are auto-generated cloze items whose difficulties are estimated from text-complexity algorithms (Lexile measures). These nominal difficulties are useful but not exact; there is additional item-level uncertainty.

The Dynamic Item Response (DIR) model addresses all three issues by combining a state-space model for ability with random effects that capture local dependence, while still using the logistic IRT kernel.

---

## Model Structure

The model has two parts: a system equation that describes how ability evolves from one testing day to the next, and an observation equation that links the current ability (plus random effects) to the binary responses.

### Observation Equation

For examinee $i$, testing day $t$, passage/test $s$, and item $l$,

$$
P(X_{i,t,s,l} = 1) = \operatorname{logit}^{-1}\bigl(
  \theta_{i,t} - a_{i,t,s} + \phi_{i,t} + \eta_{i,t,s} + \varepsilon_{i,t,s,l}
\bigr).
$$

Each term has a clear role:

- $\theta_{i,t}$ is the examinee’s ability on day $t$. It is assumed constant within a day but can change between days.
- $a_{i,t,s}$ is the known nominal difficulty of the items in test $s$ on day $t$ (derived from text complexity).
- $\varepsilon_{i,t,s,l} \sim N(0, \sigma^2)$ is random jitter around that nominal difficulty. In the MetaMetrics data $\sigma = 0.7333$.
- $\phi_{i,t} \sim N(0, \delta_i^{-1})$ is a daily random effect. It absorbs person-day factors such as fatigue or mood. The precision $\delta_i$ is allowed to differ across examinees.
- $\eta_{i,t,s}$ is a test/passage random effect. It captures extra dependence among items that belong to the same passage.

To keep the daily effect and the test effects identifiable, the test effects on any day are constrained to sum to zero:

$$
\sum_{s=1}^{S_{i,t}} \eta_{i,t,s} = 0.
$$

The precision of these test effects is also examinee-specific and is denoted $\tau_i$.

### System Equation (How Ability Changes)

Ability on day \(t\) is related to ability on the previous testing day by

$$
\theta_{i,t} = \theta_{i,t-1} + c_i (1 - \rho \theta_{i,t-1}) \Delta_{i,t}^{+} + w_{i,t}.
$$

- $c_i > 0$ is the examinee’s typical daily growth rate.
- $\Delta_{i,t}^{+} = \min(\Delta_{i,t}, 14)$ is the number of days since the previous test, truncated at 14. The truncation prevents long vacations from implying unrealistically large growth.
- $\rho = 0.1180$ is a known maturation factor. The term $(1 - \rho \theta_{i,t-1})$ slows growth as ability increases, reflecting the empirical observation that learning rates decline at higher ability levels.
- $w_{i,t} \sim N(0, \varphi^{-1} \Delta_{i,t}^{+})$ is a random shock. Its variance grows with the length of the time gap. The precision $\varphi$ is shared across examinees.

This equation can be rewritten as a standard first-order dynamic linear model by shifting the ability by the constant $\rho^{-1}$.



### Priors

- Initial ability is given a normal prior centered on the grade-level population mean: $\theta_{i,0} \sim N(\mu_{G_i}, V_{G_i})$.
- The growth rate $c_i$ receives a flat prior restricted to positive values.
- The scale parameters receive objective priors $\pi(\varphi) = \varphi^{-3/2}$, $\pi(\delta_i) = \delta_i^{-3/2}$, and $\pi(\tau_i) = \tau_i^{-3/2}$. These choices keep the posterior proper under mild conditions.
---

## Computational Approach Used in the Paper

The logistic observation model is not conjugate with the normal system equation. To obtain a Gibbs sampler the authors introduce latent continuous variables for every binary response. These latent variables follow a scale mixture of normals (the Kolmogorov–Smirnov representation of the logistic distribution). Conditional on the mixing variables the model becomes Gaussian, so standard dynamic linear model techniques apply.

Entire ability trajectories $\boldsymbol{\theta}_i = (\theta_{i,0}, \dots, \theta_{i,T_i})$ are drawn as single blocks using forward filtering and backward sampling (FFBS). The precision parameters have conjugate gamma full conditionals.

---

## Main Empirical Findings

When the model is applied to MetaMetrics reading data:

- Both daily and test random effects are large and clearly different from zero, showing that local independence is violated.
- Ability trajectories are often non-monotonic; clear drops appear after long breaks.
- Real-time (on-line) ability estimates from the DIR model have lower error relative to retrospective estimates than the operational MetaMetrics procedure.

---

## Planned PosteriorDB Contribution

The full hierarchical model with real MetaMetrics data is too large for routine benchmarking and the data are not public. The contribution therefore uses synthetic data that preserve the essential structure of the DIR model.

### Data instances

- **`dynamic_irt_1person`**: one examinee, a modest number of testing days and items. Isolates the state-space dynamics and local dependence in a small setting.
- **`dynamic_irt_cohort`**: a small number of examinees. Adds hierarchical variance components across individuals.

### Model variants

- Centered parameterization (direct state updates and centered random effects).
- Non-centered parameterization (standardized innovations and random effects), expected to improve sampling efficiency when precisions are small.
- Optional later probit-link version.

