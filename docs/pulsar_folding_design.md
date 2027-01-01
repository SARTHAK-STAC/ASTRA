# ASTRA v0.4 — Pulsar Folding Design

> **Status:** Design only (no implementation started).

## 1. Purpose and scope boundary

Pulsar folding coherently averages a time-ordered signal modulo a **known or trial spin period** $P$ (or frequency $f = 1/P$) into a pulse-phase profile with $N_{\text{bin}}$ phase bins.

- **In scope (v0.4)**: Epoch folding with a user-supplied constant period $P$ (and optional constant $\dot{P}$) and reference epoch $t_0$.
- **Out of scope (v0.4)**: Blind periodicity searches (FFT harmonic summing, Fast Folding Algorithm / FFA), acceleration searches, and automated pulsar candidate detection.

## 2. Phase calculation

For each sample timestamp $t_i$ (in seconds relative to reference epoch $t_0$, computed in **`float64`**):

$$\Delta t_i = t_i - t_0$$

For constant period $P > 0$ (spin frequency $\nu_0 = 1/P$):

$$\phi_i = \left(\frac{\Delta t_i}{P}\right) \bmod 1 \in [0, 1)$$

With optional spin-down $\dot{P}$ ($\dot{\nu} = -\dot{P} / P^2$):

$$\phi_i = \left(\nu_0 \Delta t_i + \frac{1}{2} \dot{\nu} \Delta t_i^2\right) \bmod 1 \in [0, 1)$$

Bin index assignment (floor rule, deterministic):

$$b_i = \lfloor \phi_i \cdot N_{\text{bin}} \rfloor \in \{0, 1, \dots, N_{\text{bin}} - 1\}$$

- **Phase precision**: Always compute $\Delta t_i$, $\phi_i$, and `b_i` in **`float64`** (avoid `float32` phase drift over long observations with $t / P \gg 10^4$).
- **Reference epoch**: Default to `tstart_mjd` when known; record `(t0, time_scale, period_s, p_dot, n_bin)` explicitly in provenance. Never invent a UTC time scale.

## 3. Weighted accumulation and partial / invalid samples

For each `(subint, if, pol, chan, bin)` cell, track **two** accumulators in `float64`:
- Weighted sum: $S[s, f, p, c, b] = \sum_{i \in \text{cell}} w_i \cdot x_i$
- Weight sum: $W[s, f, p, c, b] = \sum_{i \in \text{cell}} w_i$

And sample count $C[s, f, p, c, b]$ for diagnostics.

- Invalid / masked samples (`valid_mask == False` or non-finite values) contribute `0` to both $S$ and $W$ (never silently imputed).
- Empty phase bins ($W = 0$): left as `NaN` (with `valid_mask = False`) rather than fabricated `0.0`.
- **Profile normalization options**:
  - `"mean"` (default): $\bar{x} = S / W$ (preserves physical amplitude/flux units!).
  - `"sum"`: raw accumulated sum $S$.
  - `"zero_mean_unit_peak"`: diagnostic display normalization (explicitly flagged as **uncalibrated/normalized**, never confused with physical units).

## 4. Subintegration, frequency, and polarization handling

- Input may be either:
  1. A 1D dedispersed time series `(n_time, n_if, n_pol)` → folded shape **`(n_subint, n_if, n_pol, n_bin)`** (or collapsed integrated profile `(n_if, n_pol, n_bin)`).
  2. A 2D/4D search-mode filterbank `(n_time, n_if, n_pol, n_chan)` (optionally dedispersed per channel) → folded shape **`(n_subint, n_if, n_pol, n_chan, n_bin)`**, matching ASTRA v0.3 canonical fold-mode axis order!
- `n_if` and `n_pol` remain strictly distinct; never implicitly sum polarizations without explicit caller request.
- Partial trailing subintegration: preserved with its actual `subint_duration_s` and per-bin hit counts $C$ (or dropped explicitly when `drop_incomplete_subint=True`).
