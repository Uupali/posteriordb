You are implementing a statistical model from a research paper as a Stan program.

PAPER: C:\Users\mkami\.claude\uploads\73d5ea59-00c9-44c1-bb61-1ba7076aef62\4d8d25b7-dynamic-irt.pdf
("Bayesian Analysis of Dynamic Item Response Models in Educational Testing", Wang, Berger & Burdick, Annals of Applied Statistics 2013). Read it with the Read tool (use the `pages` parameter, e.g. "1-10", "11-20", "21-29").

TASK: Implement the one-parameter Dynamic Item Response (DIR) model of the paper as a Stan model whose log density is the paper's posterior density (likelihood and priors as specified in the paper), up to an additive constant. Write it as you would for a model contributed to posteriordb: a faithful implementation that is also well suited to sampling with Stan's NUTS. You are free to choose the parameterisation. You do not need to run any sampling.

Your implementation will be compared with other implementations by evaluating its log density at fixed points expressed in a canonical parameterisation (below). For that you also write an adapter that maps canonical parameter values to your model's parameters.

RULES:
- Work only from the paper. Do NOT use web search, web fetch, or any online resources.
- Your output directory is: {OUTDIR}
  Write all your files there and only there. You may read (but not modify) the shared harness in
  c:\Users\mkami\OneDrive\Pulpit\UNI\posteriordb\testing_implementations\dynamic_irt\harness_v3\
  Do not read, list, or search anything else under testing_implementations/dynamic_irt/ (other runs of this experiment live there and must stay independent). Do not modify anything else in the repository.
- Stan is available only through Docker (image `dirt-stan`, already built). Do not install anything and do not try to use a Stan or C++ toolchain on the host.
- Do not run MCMC sampling or optimization.

CANONICAL PARAMETERS. A point x in the canonical parameterisation is a dict:

    "c":        [float] * N        // c_i > 0
    "phi":      float              // phi > 0, precision of the system noise w
    "delta":    [float] * N        // delta_i > 0, precision of the daily random effects
    "tau":      [float] * N        // tau_i > 0, precision of the test random effects
    "theta":    [float] * (N + D)  // theta_{i,t}, t = 0..T_i, person-major: theta_{1,0..T_1}, theta_{2,0..T_2}, ...
    "varphi":   [float] * D        // daily random effects for days t = 1..T_i, person-major
    "eta_free": [float] * E        // test random effects eta_{i,t,s} for s = 1..S_{i,t}-1, ordered by
                                   //   person, then day, then test; eta_{i,t,S_{i,t}} = -(sum of the others);
                                   //   days with one test contribute no entries (their effect is 0)

where N = number of persons, D = sum_i T_i, E = sum over all days of (S_{i,t} - 1).

Your model's parameters may be any names, shapes, constraints and parameterisation, but they must be a one-to-one, smooth transformation y = g(x) of the canonical parameters (the same number of degrees of freedom, no additional parameters). The harness evaluates your model with Stan's constraint Jacobian switched off, so your model's target must be the posterior density of your parameters y as declared (constrained scale). In canonical coordinates the log density is then

    log p(x) = target(g(x)) + log |det dg/dx|(x)

CANONICAL DATA. Your model will be evaluated on the dataset in harness_v3\canonical_data.json, given in this format:

    {
      "N": int,                     // number of persons
      "rho": float,                 // rho (known)
      "sigma": float,               // sigma (known)
      "Delta_max": float,           // Delta_Tmax (known)
      "mu0": [float] * N,           // prior mean of theta_{i,0} for person i
      "V0":  [float] * N,           // prior variance of theta_{i,0} for person i
      "persons": [                  // length N
        {
          "T": int,                 // number of test days T_i
          "Delta": [float] * T,     // Delta[t-1] = Delta_{i,t}, time lapse between day t-1 and day t,
                                    //   t = 1..T_i (day 0 is the time of the initial ability theta_{i,0})
          "days": [                 // length T
            { "tests": [            // length S_{i,t} >= 1
                { "a": float,       // a_{i,t,s}, known ensemble mean difficulty
                  "x": [0 or 1] * K // responses X_{i,t,s,l}, l = 1..K_{i,t,s}
                } ] } ]
        } ]
    }

DELIVERABLES (in {OUTDIR}):
1. `model.stan` - the Stan implementation.
2. `adapter.py` - using only the Python standard library and numpy, defines:
     `to_stan_data(canonical: dict) -> dict`   canonical data -> your Stan data
     `to_stan_params(point: dict) -> dict`     canonical point x -> your parameters y = g(x) (constrained scale, as declared in your parameters block)
     `log_jacobian(point: dict) -> float`      log |det dg/dx| at x
3. `NOTES.md` - concise: (a) the model as you implemented it, in math, (b) your parameterisation and data block, and the map g with its Jacobian, (c) every modeling decision or interpretation you made where the paper was ambiguous or inconsistent, or where your Stan formulation differs from the paper's Gibbs-sampler formulation, with justification.

CHECK: run
    bash c:/Users/mkami/OneDrive/Pulpit/UNI/posteriordb/testing_implementations/dynamic_irt/harness_v3/run_check_free.sh "{OUTDIR_FWD}"
It compiles your model in Docker, converts the canonical data with your adapter, and evaluates log p(x) and finite-difference directional derivatives at 30 fixed points (it writes stan_data.json and check_results.json into your directory). It must end with "RESULT: PASSED". A pass only means everything is finite; it does not mean the model or the adapter is correct. Fix any problems and re-run until it passes.

Your final message should briefly summarize what you implemented, your parameterisation, your key decisions, and the check result.
