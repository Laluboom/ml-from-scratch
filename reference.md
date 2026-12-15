# Reference — ml-from-scratch

_Last refreshed: 2026-12-15_

## Purpose
Educational ML library in three layers: a C++ backend for linear algebra and distance metrics, a
Python `ctypes` bridge, and a model layer (Linear Regression, Logistic Regression, KNN). All heavy
arithmetic is *intended* to be offloaded to compiled C++ — see Current State for how that is going.
No external Python packages.

## Stack
- C++ (GCC, `-O3 -Wall -fPIC -shared` → `cpp/libvector.so`)
- Python 3 stdlib only (tested on 3.14), `ctypes` bridge
- Make for build + test

## Entry Points
```bash
make          # compile cpp/libvector.so (note: rewrites a git-tracked binary)
make test     # BROKEN — runs five files that do not exist
make clean    # remove the .so
```
There is no packaging. Imports resolve only when the repo root is on `sys.path` — i.e. a REPL or
`python3 -c` **from the repo root**. Running a script from anywhere else gives
`ModuleNotFoundError: No module named 'models'`.

## Key Files
| File | Role |
|------|------|
| `cpp/vector_math.cpp` | dot, add, scalar multiply, matrix-vector multiply, Euclidean distance |
| `cpp/libvector.so` | compiled library — **committed to git**, arch-specific; currently in sync |
| `ml_math/CPP_vector.py` | ctypes wrappers; no length validation; no `__init__.py` |
| `ml_math/utils.py` | `sigmoid` (unstable), `mse`, min-max + standard scalers |
| `models/base.py` | `BaseModel` ABC — `fit()` / `predict()`, inits `weights=[]`, `bias=0.0` |
| `models/linear_regression.py` | gradient-descent MSE regression; tracks `loss_history`, guards divergence |
| `models/logistic_regression.py` | binary classifier, `predict_proba` + `predict`; **no loss tracking** |
| `models/knn.py` | majority-vote KNN over C++ Euclidean distance |
| `Makefile` | builds the `.so`; `test` target references five nonexistent files |
| `docs/kaggle-learning-notes/` | imported EDA/modelling reading list; stub, internal paths broken |

## Current State (verified 2026-12-15)

**Linear regression is now honest.** PR #3 (`4f06de9`) added `mse` to `utils.py`, a per-epoch
`loss_history`, and a `ValueError` naming the epoch when the loss goes non-finite. The old NaN
reproduction now raises at epoch 20 instead of returning `weights=[nan, nan]`. Confirmed today.

**But the usable window without scaling is tiny.** At the default `lr=0.01`, a second feature of
magnitude 1–3 converges; magnitude **5** already diverges, 10 raises at epoch 134, 100 at epoch 49.
Scaling is a precondition for `fit()`, not advice — and the scalers can't support it (below).

**Logistic regression has the opposite problem and is the next thing to fix.** `sigmoid`
(`utils.py:8`) is the unstable `1/(1+exp(-x))` form and raises `OverflowError: math range error`
below about `x = -710`; one feature of scale 1000 triggers it. Patching in the numerically stable
branched form was tested in isolation today and it is **worse on its own**: `fit()` then returns
normally with all probabilities saturated to ~1e-29, predicting the majority class at 0.5 accuracy,
with no `loss_history` to notice it. The sigmoid fix must ship together with a `log_loss` + guard.

**There are no tests.** `.gitignore:27` ignores `test/`; `git ls-files` returns 20 files and zero
tests; the directory is absent from disk. `make test` fails immediately. Both agent PRs that have
landed here were verified only by hand.

**The C++ backend is slower than pure Python.** Re-measured at 2000×20, 20 reps:
`matrix_vector_multiply` 0.255 s vs 0.118 s pure Python (2.2x slower); KNN's per-row
`euclidean_distance` 0.527 s vs 0.028 s for stdlib `math.dist` (19x slower). Every wrapper re-marshals
its inputs per call and that dominates the arithmetic. The C++ is correct; the boundary is crossed at
the wrong granularity. `README.md:41` claims the opposite.

**Other confirmed correctness bugs:**
- `predict()` on an unfitted model (`weights == []`) returns nondeterministic values read from
  unallocated memory instead of raising — `CPP_vector.py` never validates lengths across arguments.
  Ragged matrices misalign silently; a short second argument is zero-padded.
- Both scalers (`utils.py:18`, `:56`) recompute statistics from whatever matrix they are handed and
  discard them, so training scaling cannot be applied to a test set.
- The `except TypeError` fallback in `LinearRegression.fit:23-27` prints a reassuring message and
  then crashes three lines later on the same `len()` call.

Full detail, with reproductions and measurements, in `todo.md`.

## Activity
Last human code commit: `a75feb6` (2026-03-28) — nine months ago. Since then: an agent import fix
(`b42f6c5`, September) and the agent loss guard (`4f06de9`, November). The three-layer architecture
is sound and the C++ layer is correct; the Python boundary around it is what needs work, and no human
is currently working on it.
</content>
