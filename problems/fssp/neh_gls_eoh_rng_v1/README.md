# NEH + GLS with upstream Python-only per-instance seeding

This version copies the complete `neh_gls_v1` solver and removes only its added
per-instance `np.random.seed` call. Python `random.seed(seed)` remains. All solver
control flow, CPU kernels, deadline checks, incumbent updates and return margins
are identical. The old version and historical runs remain unchanged.

The guide uses NumPy randomness, whose state continues within each candidate
process. This follows the upstream absence of an explicit per-instance NumPy
reset; it does not provide bitwise reproducibility or equal NumPy streams across
candidates. No repeated trials are silently selected.

The new training protocol also declares `reset_per_instance` in its entry
contract. The trusted worker resets Python random before constructing every
candidate strategy, within the timed call. Generated candidates therefore receive
the same Python entry seed even if they remove the baseline's own reset statement.
Legacy entry contracts retain their original solver-managed policy.

The 60-second adapter deadline covers the whole solve, including NEH and cold JIT.
That differs from upstream starting its GLS timer after NEH. Algorithm iteration
and wall-clock limits are both enforced. The whole program remains editable.
