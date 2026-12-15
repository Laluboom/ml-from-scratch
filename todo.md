# TODOs

Ranked. Everything below was re-run against the code on 2026-12-15.

> **Task 1 of the last list landed** (PR #3, `4f06de9`): `LinearRegression.fit()` now computes MSE per
> epoch, keeps `loss_history`, and raises `ValueError` naming the epoch when the loss goes non-finite.
> Verified today — the old NaN reproduction now raises at epoch 20 instead of returning silently.
> That was the right fix and it is genuinely done.
>
> **But the next item on that list is now wrong, and fixing it as written would undo the win.** See
> task 1 below. The stable-`sigmoid` change — previously the `[QUICK WIN]` — was tested today in
> isolation and it converts logistic regression's loud `OverflowError` into a *silent* 50%-accuracy
> model. Do not ship it alone.
>
> Last human code commit is still `a75feb6` (2026-03-28) — nine months ago. Two agent PRs have landed
> since, both verified only by hand, because the repo still has zero automated tests. That is the
> standing risk: changes are accumulating here with no regression net.

---

### 1. `[DONE 2026-12-15]` Logistic regression needs the stable sigmoid **and** a loss guard, in the same change

`ml_math/utils.py:8` is the unstable form, `1 / (1 + math.exp(-x))`. `sigmoid(-709)` is fine
(`1.22e-308`); `sigmoid(-710)` raises `OverflowError: math range error`. `LogisticRegression.fit`
(`models/logistic_regression.py:26`) feeds `w·x + b` straight in, so one feature of scale 1000 kills
training mid-run:

```python
X = [[0.0,1000.0],[1.0,2000.0],[2.0,3000.0],[3.0,4000.0]]
y = [0,0,1,1]
LogisticRegression().fit(X, y)     # OverflowError: math range error
```

**The new part.** I monkeypatched in the branched stable form — `1/(1+exp(-x))` for `x >= 0`,
`exp(x)/(1+exp(x))` for `x < 0` — and re-ran the exact same input. It no longer crashes. It does this
instead:

```
weights: [1.99995, -0.0624982]   bias: -2.00001
proba  : [9.74e-29, 5.18e-55, 2.76e-81, 1.47e-107]
pred   : [0, 0, 0, 0]   true: [0, 0, 1, 1]
accuracy: 0.5
```

`fit()` returns normally. Every probability is saturated to effectively zero, the model predicts the
majority class for everything, and nothing anywhere says so. **That is the identical failure shape
PR #3 just spent an hour removing from linear regression** — and `LogisticRegression` has no
`loss_history` and no `mse`-equivalent to notice it with, so there is nothing to inspect afterwards.

Scope for this hour — mirror what PR #3 did, do not just half of it:
- Fix `sigmoid` in `ml_math/utils.py:8` to the branched form. `math.exp` of a negative argument
  cannot overflow, so both branches are safe, and it saturates to `0.0`/`1.0` instead of raising.
- Add `log_loss(y_true, y_pred)` to `ml_math/utils.py` next to `mse` (`:10`). Clamp `y_pred` into
  `[eps, 1-eps]` with `eps = 1e-15` first, or `math.log(0.0)` raises `ValueError` on exactly the
  saturated output above.
- In `LogisticRegression.fit`, compute it from the `y_predicted` it **already has** at `:26`, append
  to `self.loss_history` (initialize alongside `weights`/`bias` at `:20-21`, same as
  `linear_regression.py:31`), and raise `ValueError` naming the epoch if it is not finite.
- Saturation is the case `isfinite` will *not* catch here — a saturated log-loss is a large finite
  number, not `inf`. Worth one extra check: if the loss has not improved across the whole run, say so.

The two models should fail the same way for the same reason. Right now one of them is about to start
failing quietly.

---

### 2. `[QUICK WIN ~15min]` `predict()` before `fit()` reads unallocated memory — make it raise

`BaseModel.__init__` sets `self.weights = []` (`models/base.py:9`). `matrix_vector_multiply`
(`ml_math/CPP_vector.py:40-55`) sizes its C buffer from `len(matrix[0])` and never looks at `len(vec)`,
so `cols=3` against a zero-length weight vector walks off the end of the array. Re-confirmed today,
two calls in a row:

```python
m = LinearRegression()                              # never fitted
m.predict([[1.0,2.0,3.0],[4.0,5.0,6.0]])
# -> [2.49643184e-316, 4.9928637e-316]
# -> [2.4964317e-316,  4.9928634e-316]    different values, same input
```

Add to `LinearRegression.predict` (`:61`) and `LogisticRegression.predict_proba` (`:46`):

```python
if not self.weights:
    raise ValueError("Model is not fitted. Call fit(X, y) before predict().")
```

Two lines each, and it closes the single most embarrassing behaviour in the library — a model that
answers questions it was never trained on. Worth noting it does **not** cover the related case: after
task 1's guard fires, `self.weights` is populated with `[-9.99e+149, -2.48e+154]`, so `predict()`
passes this check and happily returns `-1.24e+159`. A `self._fitted` flag set only on a clean run
handles both; the empty-list check is the 15-minute version.

---

### 3. `[TEST]` Get a test suite under version control — the net two agent PRs have gone without

`.gitignore:27` ignores `test/`. `git ls-files` lists **20 files and not one test**, and `test/` is
absent from disk (`ls test` → No such file or directory). `Makefile:21-25` invokes five scripts that
do not exist, so `make test` — the command `README.md:62` tells people to run — fails for everyone.
PR #3's own commit message says it plainly: *"no tests in the repo, so manual verification above
is the appropriate check."* That is twice now.

Drop `test/` from `.gitignore`, create `test/`, commit it, and replace the five hand-listed
`@python3 test/...` lines with `pytest test/` (the current form stops at the first failure and the
`@` prefix hides which command died).

**The three tests worth writing, in order:**
1. `import models` — one line. The bug-shaped commit before last is `b42f6c5` ("Make the package
   importable again"), where a module-level `logging.basicConfig` into a nonexistent directory broke
   *every* model for months. Cheapest regression guard in the repo.
2. **The test that would have caught the most recent bug-shaped commit:** `fit()` on the unscaled
   two-feature example, asserting either a clean `ValueError` or `all(math.isfinite(w) for w in
   m.weights)` — never a silent NaN. That is exactly what `4f06de9` fixed and nothing currently
   guards it.
3. The same assertion for `LogisticRegression`, which will fail today (task 1) and is the reason
   task 1 exists.

---

### 4. `[BUG]` Validate lengths at the ctypes boundary

`ml_math/CPP_vector.py` sizes its C buffers from one argument and never checks the other. Beyond the
unfitted-`predict` case in task 2, two more silent failures, both re-confirmed today:

- **Ragged matrices misalign silently.** `cols` comes from row 0 only (`:45`) but the flatten at `:48`
  ignores `cols`, so `vector_math.cpp:25` indexes `matrix[i * cols + j]` into a buffer that does not
  have that stride. `V.matrix_vector_multiply([[1,1,1],[5,5],[1,1,1]], [1,1,1])` → `[3.0, 11.0, 2.0]`;
  the correct answer is `[3.0, 10.0, 3.0]`. Row 1 read `[5,5,1]`, row 2 ran off the end.
- **Short second arguments are zero-padded.** `dot`, `add`, `euclidean_distance` (`:18-31`, `:57-64`)
  do `size = len(a)` then `(c_double * size)(*b)`. So `KNN.predict` answers a 3-D query against 2-D
  training data with a confident label instead of complaining.

Add an explicit length check to each of the five wrappers, raising `ValueError` with both lengths
named, plus a rectangularity check in `matrix_vector_multiply`. ~30 min, and it turns three classes of
wrong-answer into three clear errors.

---

### 5. `[DESIGN]` Scalers cannot be applied to held-out data — and the new error message now tells
users to scale

`min_max_scaler` (`ml_math/utils.py:18`) and `standard_scaler` (`:56`) take a matrix, compute the
column statistics from *that* matrix, scale, and throw the statistics away:

```python
min_max_scaler([[0.0],[10.0]])   # train -> [[0.0], [1.0]]
min_max_scaler([[5.0],[20.0]])   # test  -> [[0.0], [1.0]]
```

`5.0` should map to `0.5` under the training scale and `20.0` to `2.0`. Instead each set is
re-normalised against itself, so held-out data silently lands in a different feature space than the
model was trained in and any accuracy number from it is meaningless. The arithmetic is correct
(population std at `:80` matches sklearn) — this is an API-shape problem. Split each into fit and
transform: return the per-column `(min, max)` / `(mean, std)` alongside the scaled data, or add small
`MinMaxScaler` / `StandardScaler` objects with `fit` / `transform` / `fit_transform`.

**Why this moved up.** PR #3's error message says *"Try a lower learning rate or scale the input
features."* I measured how narrow the unscaled window actually is, at the default `lr=0.01`:

```
feature scale 1,2,3  -> converges (loss 7.7e-06, 1.0e-06, 2.5e-07)
feature scale 5      -> ValueError, diverged
feature scale 10     -> ValueError, diverged at epoch 134
feature scale 100    -> ValueError, diverged at epoch 49
```

A second feature of magnitude **5** is enough. So scaling is not optional advice, it is the mandatory
step before `fit()` for essentially any real data — and the two functions the error message points at
cannot be used correctly on a train/test split. Also note
`docs/kaggle-learning-notes/main_question.md` is built entirely on honest validation of held-out
Kaggle data and names leakage and "weak validation" as the mistakes to avoid. These two functions are
that exact bug waiting for its first user.

---

## Parked

Still real, not worth a slot this round:

- **The C++ backend is a net performance loss, and `README.md:41` claims the opposite.** Re-measured
  today at 2000 samples × 20 features, 20 reps — essentially unchanged since September:
  ```
  mvm as written  : 0.255 s      pure python mvm : 0.118 s   <- 2.2x FASTER
  knn dist in C++ : 0.527 s      stdlib math.dist: 0.028 s   <- 19x FASTER
  ```
  Every wrapper re-marshals its inputs on each call and the marshalling dominates the arithmetic. `X`
  never changes across epochs, yet `linear_regression.py:38` and `logistic_regression.py:25`
  re-flatten and re-copy it 1000 times. The fix is a `CMatrix` holder that marshals once, plus an
  `all_distances(matrix, query, ...)` in `vector_math.cpp` so KNN crosses the boundary once per query
  instead of once per training row. Deliberately still parked — correctness first. Its own hour.
- **The `TypeError` recovery in `LinearRegression.fit:23-27` does not recover.** Confirmed again: a
  1-D `X` prints the reassuring message, sets `n_features = 1`, then dies three lines later at `:38`
  because `matrix_vector_multiply` also calls `len(matrix[0])` → `TypeError: object of type 'float'
  has no len()`. An empty `X` raises `IndexError`, which `except TypeError` does not catch either.
  Either normalise 1-D input to `[[x] for x in X]` up front and make the fallback real, or drop the
  `try/except` and raise a clear `ValueError`. Currently strictly worse than no handler. (Also
  `print` → logger; "Recieved" is misspelled.)
- **`fit(X, y)` with mismatched lengths gives a bare `IndexError: list index out of range`**, now
  raised from inside `mse` (`utils.py:16`) rather than the gradient loop. One guard at the top of
  both `fit()` methods — `if len(X) != len(y): raise ValueError(...)` — is two lines.
- **The diverged loss is never recorded.** `linear_regression.py:42-47` checks `isfinite` and raises
  *before* the `append`, so `loss_history` stops one entry short and you cannot see the value that
  tripped the guard. Append first, then check.
- **Both scalers crash on a 1-D list.** `min_max_scaler([1.0,2.0,3.0])` → `TypeError: object of type
  'float' has no len()` at `:28`. Same shape as the `LinearRegression` 1-D problem above; worth
  fixing in the same pass.
- **`logging` is imported and never used** in `models/logistic_regression.py:4`. One-line delete.
- **`make` dirties the working tree.** `cpp/libvector.so` is tracked (`git ls-files`) and
  `Makefile:11-14` rewrites it, so the first documented build command leaves `git status` dirty with
  an architecture-specific binary. Gitignore the `.so`, keep only `vector_math.cpp`. (Currently in
  sync — both files last changed in `a75feb6` — so this is latent, not broken. I did not run `make`
  during this review for exactly this reason.)
- **No packaging, and `ml_math/` has no `__init__.py`.** It resolves only as an implicit namespace
  package, so imports work from the repo root and nowhere else. A `pyproject.toml` plus
  `pip install -e .` fixes both; also needed before `pytest` is pleasant.
- **KNN design mismatches.** It inherits `BaseModel`, which allocates `weights`/`bias` that KNN never
  uses (`base.py:8-10`); `predict` before `fit` raises `IndexError` from `Counter([]).most_common(1)`
  at `knn.py:41`; `k > len(X_train)` silently uses fewer neighbours (confirmed: `k=5` on 2 rows
  returns a label, no warning); and ties in `most_common` resolve by insertion order, which makes
  even-`k` results arbitrary-but-deterministic.
- **Naive Bayes** (`models/naive_bayes.py` + test, wired into the Makefile) — no C++ changes needed.
- **More C++ distance metrics** — Manhattan and cosine in `vector_math.cpp`.
- **Feedforward net with one hidden layer** — reuses `dot` and `matrix_vector_multiply` as-is.
- **`docs/kaggle-learning-notes/` is still a stub.** `main_question.md:80-83` points at
  `kaggle_titanic/`, `prediction_modeling/`, and `research_reports/run_logs/`, none of which exist
  here; `wiki/INDEX.md` still names the repo it was folded in from (`kaggle_strategies_models`) and
  lists no pages. Either fix the paths or state plainly that it is an imported reading list.
</content>
</invoke>
