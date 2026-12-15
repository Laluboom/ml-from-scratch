# Daily brief — ml-from-scratch (2026-12-15)

## What I looked at

Full read of the model layer (`base.py`, `linear_regression.py`, `logistic_regression.py`, `knn.py`),
the ctypes bridge (`ml_math/CPP_vector.py`), `ml_math/utils.py`, `cpp/vector_math.cpp`, the Makefile,
the README, and the last 30 commits. Then I ran the code — every claim below was reproduced in a REPL
from the repo root, not inferred from reading. No browser check; this is a library, not a web app. I
deliberately did **not** run `make`, because `cpp/libvector.so` is git-tracked and the build rewrites
it.

## The good news first

**PR #3 (`4f06de9`) landed and it did the job.** `LinearRegression.fit()` now computes MSE per epoch,
keeps `self.loss_history`, and raises `ValueError` naming the epoch when the loss goes non-finite.
The reproduction from the last two reviews — two features of scale 1 and 50000 returning
`weights=[nan, nan]` with no warning — now raises at epoch 20. That was the right fix, cleanly done.

## The finding

**The next task on the old list is now the wrong thing to do, and I only found that out by testing
it.** The previous `[QUICK WIN]` was "replace the unstable `sigmoid` with the branched form so
logistic regression stops raising `OverflowError`." I monkeypatched exactly that in and re-ran the
exact failing input:

```
weights: [1.99995, -0.0624982]   bias: -2.00001
proba  : [9.74e-29, 5.18e-55, 2.76e-81, 1.47e-107]
pred   : [0, 0, 0, 0]   true: [0, 0, 1, 1]      accuracy: 0.5
```

`fit()` returns normally. Every probability is saturated, the model predicts the majority class for
everything, and nothing says so — because `LogisticRegression` has no `loss_history` and there is no
log-loss anywhere in `utils.py`. **That is the identical failure shape PR #3 just removed from linear
regression.** Shipping the sigmoid fix alone would trade a loud crash for a silent wrong answer, which
is a net regression in observability. So task 1 is now "stable sigmoid **and** `log_loss` **and** a
per-epoch guard, in one change" — mirror what PR #3 did, not half of it.

Related, and it sharpens task 5: I measured how narrow the unscaled window actually is at the default
`lr=0.01`. Feature magnitudes 1–3 converge; magnitude **5** already diverges; 10 raises at epoch 134.
So the new error message's advice ("scale the input features") is mandatory for essentially any real
data — and both scalers recompute their statistics from whatever matrix you hand them and discard
them, so they cannot be applied to a train/test split at all. `min_max_scaler([[0.0],[10.0]])` and
`min_max_scaler([[5.0],[20.0]])` both return `[[0.0],[1.0]]`.

## What I'm proposing

1. `[BUG]` Stable sigmoid + `log_loss` + divergence guard for `LogisticRegression`, together.
2. `[QUICK WIN ~15min]` Make `predict()` raise when `weights == []`. Re-confirmed today that an
   unfitted model returns nondeterministic floats out of unallocated memory (`2.49643184e-316`, then
   a different value on the next identical call).
3. `[TEST]` Un-gitignore `test/`, commit it, point the Makefile at `pytest`. The test that would have
   caught the most recent bug-shaped commit is a four-line assertion that `fit()` on unscaled data
   never leaves non-finite weights.
4. `[BUG]` Length validation at the ctypes boundary — ragged matrices give wrong answers silently
   (`[3.0, 11.0, 2.0]` where the truth is `[3.0, 10.0, 3.0]`).
5. `[DESIGN]` Split the scalers into fit/transform.

## Honest read on the repo

Two agent PRs have now landed here and both were verified only by hand, because there are still zero
tests — PR #3's own commit message says so out loud. The architecture is genuinely sound and the C++
is correct, but the last human code commit is `a75feb6` from 2026-03-28, nine months ago. The standing
question from the last two reviews has not been answered: if nobody intends to pick this up, it should
be demoted out of `01_active_projects` rather than reviewed every ten days. That is a decision, not a
task — but it is overdue.
</content>
