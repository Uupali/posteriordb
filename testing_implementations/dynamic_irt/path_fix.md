python -c '
import os, json, cmdstanpy

def configure_windows_compiler():
    compiler_paths = [
        r"C:\Users\DELL\.cmdstan\RTools40\usr\bin",
        r"C:\Users\DELL\.cmdstan\RTools40\mingw64\bin",
    ]
    extra = [
        r"C:\rtools40\usr\bin",
        r"C:\rtools40\mingw64\bin",
        r"C:\Users\DELL\AppData\Local\Rtools40\usr\bin",
        r"C:\Users\DELL\AppData\Local\Rtools40\mingw64\bin",
    ]
    found = [p for p in compiler_paths + extra if os.path.exists(p)]
    if found:
        os.environ["PATH"] = ";".join(found) + ";" + os.environ.get("PATH", "")
        print("Compiler paths added:", found)
    else:
        print("WARNING: no RTools paths found")

configure_windows_compiler()

data = json.load(open("dynamic_irt_1person.json"))
model = cmdstanpy.CmdStanModel(stan_file="dynamic_irt_centered.stan")
fit = model.sample(data=data, chains=2, iter_warmup=200, iter_sampling=200, seed=42)
print(fit.summary())
'