# PINN Heat Diffusion — 2D Extension

Follow-up to the 1D project: extending the PINN to the 2D heat diffusion equation,
with a Crank-Nicolson ADI solver as the reference for comparison.

## Files

- `solver_CN_2D.py` — reference solver (2D ADI Crank-Nicolson)
- `PINN_2D.py` — 2D PINN network + training + comparison
- `comparaison_pinn_cn.gif` — PINN | CN | absolute error animation

## Technical choices

- **ADI solver**: `dt = h²/alpha` fixed to guarantee `r=1` regardless of spatial
  resolution `N` — avoids the numerical undershoot observed with a `dt` fixed
  independently of `N`.
- **Separate `A_x`/`A_y` matrices**: robustness in case `Lx != Ly` (even though tested
  here on a square domain).
- **Per-edge BC weights** (`w_bc_left`, `w_bc_right`, `w_bc_bottom`, `w_bc_top`): the
  4 edges don't have the same deviation amplitude relative to the initial condition
  (`|T_top - T0| = 10` vs `|T_bottom - T0| = 5`), so plain MSE doesn't naturally weigh
  them equally — separating them allows individual diagnosis and tuning.
- **`w_ic=20`**: as in the 1D version, a high weight to properly anchor the initial
  condition.

## Known limitation

The `(y=Ly, t=0)` corner has a conflict between the IC (`T=23°C` uniform at `t=0`)
and the BC (`T=33°C` on the top edge, for all `t`, including `t=0`). The PINN, being
a continuous function (Tanh layers), can't represent the sharp jump this implies — it
spreads the conflict over a localized region near the corner, visible on the GIF around
`t≈0`. The CN solver hides this issue since it just snaps the affected grid node to the
correct value. Left uncorrected on purpose: it's an artifact of the physically
ill-posed corner, not a bug in the network.

## Results

Steady state reached at ~9.5h (CN solver, `alpha=1.2e-6`), consistent with the order of
magnitude of the characteristic diffusion time `tau = Lx*Ly/alpha ≈ 20.8h`.
