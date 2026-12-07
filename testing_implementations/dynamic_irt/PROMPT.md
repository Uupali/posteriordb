You are implementing a statistical model from a research paper as a Stan program.

PAPER: C:\Users\mkami\.claude\uploads\73d5ea59-00c9-44c1-bb61-1ba7076aef62\4d8d25b7-dynamic-irt.pdf
("Bayesian Analysis of Dynamic Item Response Models in Educational Testing", Wang, Berger & Burdick, Annals of Applied Statistics 2013). Read it with the Read tool (use the `pages` parameter, e.g. "1-10", "11-20", "21-29").

TASK: Implement the one-parameter Dynamic Item Response (DIR) model of the paper as a Stan model whose log density is the paper's posterior density (likelihood and priors as specified in the paper), up to an additive constant. Your implementation will be compared with other implementations by evaluating the log density and its gradient at fixed parameter values, so it must follow the parameter contract below exactly. No sampling is required.

RULES:
- Work only from the paper. Do NOT use web search, web fetch, or any online resources.
- Your output directory is: {OUTDIR}
  Write all your files there and only there. You may read (but not modify) the shared harness in
  c:\Users\mkami\OneDrive\Pulpit\UNI\posteriordb\testing_implementations\dynamic_irt\harness\
  Do not read, list, or search any other directory under testing_implementations/dynamic_irt/ (other runs of this experiment live there and must stay independent). Do not modify anything else in the repository.
- Stan is available only through Docker (image `dirt-stan`, already built). Do not install anything and do not try to use a Stan or C++ toolchain on the host.
- Do not run MCMC sampling or optimization.

PARAMETER CONTRACT. The parameters block of model.stan must be exactly the following: these names, in this order, with these types and constraints, and nothing else. You choose the names of the size variables (N, D, E below) and everything else in the program (data, transformed data, transformed parameters, model, functions, generated quantities).

    parameters {
      vector<lower=0>[N] c;       // c_i, i = 1..N
      real<lower=0> phi;          // phi (precision of the system noise w)
      vector<lower=0>[N] delta;   // delta_i (precision of the daily random effects)
      vector<lower=0>[N] tau;     // tau_i (precision of the test random effects)
      vector[N + D] theta;        // theta_{i,t}, t = 0..T_i, person-major:
                                  //   theta_{1,0..T_1}, theta_{2,0..T_2}, ...
      vector[D] varphi;           // daily random effects for days t = 1..T_i, person-major
      vector[E] eta_free;         // test random effects eta_{i,t,s} for s = 1..S_{i,t}-1,
                                  //   ordered by person, then day, then test;
                                  //   eta_{i,t,S_{i,t}} = -(sum of the others); days with
                                  //   one test contribute no entries (their effect is 0)
    }

where N = number of persons, D = sum_i T_i (total number of test days), E = sum over all days of (S_{i,t} - 1).

CANONICAL DATA. Your model will be evaluated on the dataset in harness\canonical_data.json, given in this format:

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

You design the Stan data block freely, and write an adapter that converts this canonical format into your data block.

DELIVERABLES (in {OUTDIR}):
1. `model.stan` - the Stan implementation following the parameter contract.
2. `adapter.py` - defines `to_stan_data(canonical: dict) -> dict`, converting the canonical data (as loaded from JSON) into the data dict for your model. Use only the Python standard library and numpy.
3. `NOTES.md` - concise: (a) the model as you implemented it, in math, (b) your data block, (c) every modeling decision or interpretation you made where the paper was ambiguous or inconsistent, or where your Stan formulation differs from the paper's Gibbs-sampler formulation, with justification.

CHECK: run
    bash c:/Users/mkami/OneDrive/Pulpit/UNI/posteriordb/testing_implementations/dynamic_irt/harness/run_check.sh "<your output directory>"
It compiles your model in Docker, converts the canonical data with your adapter, and evaluates the log density and gradient at 30 fixed points (it writes stan_data.json and check_results.json into your directory). It must end with "RESULT: PASSED". A pass only means everything is finite; it does not mean the model is correct. Fix any problems and re-run until it passes.

Your final message should briefly summarize what you implemented, your key decisions, and the check result.
