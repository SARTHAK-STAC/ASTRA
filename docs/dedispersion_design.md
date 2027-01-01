# ASTRA v0.4 — Incoherent Dedispersion Design

> **Status:** Design only (no implementation started).

## 1. Cold-plasma dispersion equation

A radio pulse travelling through the ionized interstellar medium with dispersion measure $\text{DM}$ (in $\text{pc}\,\text{cm}^{-3}$) arrives at frequency $\nu$ (in $\text{MHz}$) delayed relative to a reference frequency $\nu_{\text{ref}}$ (in $\text{MHz}$) by:

$$\Delta t(\nu, \nu_{\text{ref}}, \text{DM}) = \mathcal{D} \times \text{DM} \times \left(\frac{1}{\nu^2} - \frac{1}{\nu_{\text{ref}}^2}\right)$$

where the standard pulsar dispersion constant is:

$$\mathcal{D} = \frac{1}{2.41 \times 10^{-4}} \;\text{MHz}^2\,\text{pc}^{-1}\,\text{cm}^3\,\text{s} \approx 4.148808 \times 10^{3}\;\text{MHz}^2\,\text{pc}^{-1}\,\text{cm}^3\,\text{s}$$

*(Explicitly document which constant value is used in provenance so comparisons with `PRESTO` / `sigpyproc` / `PSRCHIVE` remain reproducible — `PRESTO` uses `4148.808`, `sigpyproc`/`TEMPO` commonly use `1 / 2.41e-4 = 4149.37759336` — difference is ~0.0137%.)*

### Reference frequency conventions
- **Highest channel in band (default for finite-band incoherent dedispersion)**: $\nu_{\text{ref}} = \max_c \nu_c$. Every delay is non-negative ($\Delta t \ge 0$), shifting lower-frequency channels **earlier** in time to align with the highest-frequency channel.
- **Infinite frequency reference ($\nu_{\text{ref}} = \infty$)**: $\Delta t(\nu) = \mathcal{D} \cdot \text{DM} / \nu^2$. Used for absolute barycentric/arrival-time referencing; relative delays within the band are identical up to a constant offset.
- Both conventions must be explicitly recorded in processing provenance.

## 2. Integer-sample vs. fractional-sample delay

For sampling interval $t_{\text{samp}}$ (seconds):

$$d_c = \frac{\Delta t(\nu_c, \nu_{\text{ref}}, \text{DM})}{t_{\text{samp}}}$$

- **Initial v0.4 algorithm**: **direct integer-sample incoherent dedispersion** using $k_c = \text{round}(d_c)$ (nearest integer via `np.rint` / explicit rounding rule recorded in metadata).
- **Fractional-sample residual**: $\epsilon_c = d_c - k_c \in [-0.5, 0.5]$ samples. Documented as a known limitation; linear/Fourier sub-sample phase-shift interpolation is deferred to a future milestone.
- **Intra-channel dispersion smearing** (irreducible limit of incoherent dedispersion):

$$\tau_{\text{DM}} \approx 8.3 \times 10^{3} \cdot \text{DM} \cdot \frac{\Delta \nu_{\text{MHz}}}{\nu_{\text{MHz}}^3}\;\text{s}$$

## 3. Channel ordering, invalid channels, and `DAT_WTS`

- **Ascending and descending frequency axes**: Compute $\Delta t(\nu_c)$ directly from each channel's actual center frequency `freq_axis.get_centers()` — never assume index `0` is highest or lowest.
- **Missing / invalid / zero-weighted channels**: Excluded from channel-summed time series using `valid_mask` (never silently filled with zeros before averaging).
- **`DAT_WTS` semantics**: Statistical weights are used **strictly** in normalized weighted reductions:
  $$T_{\text{dedisp}}[t] = \frac{\sum_{c \in \text{valid}} w_c \cdot x[t + k_c, c]}{\sum_{c \in \text{valid}} w_c}$$
  (or unweighted mean when `weights=None`). Never multiply amplitudes directly by raw non-unit weights without dividing by the weight sum.

## 4. Bounded-memory streaming algorithm

Let $k_{\max} = \max_c k_c \ge 0$ (maximum integer sample shift across valid channels).

- Process the observation in blocks of $B$ output samples along the `time` axis using an **overlap buffer** of length $k_{\max}$ samples:
  - For output block $[t_0, t_0 + B)$, read input block $[t_0, t_0 + B + k_{\max})$ via `ObservationReader.read_block()` (bounded memory).
  - Accumulate shifted samples across channels directly into a pre-allocated `float32`/`float64` output buffer (`(B, n_if, n_pol)` for collapsed time series, or `(B, n_if, n_pol, n_chan)` for dedispersed filterbank cube).
  - Only the first $N_{\text{time}} - k_{\max}$ output samples have complete channel coverage across the entire band (valid-edge policy: default `"truncate_tail"` returning `n_out = n_time - k_max`, or explicit `"partial_valid"` tracking per-sample weight sum).
- **No GPU required**: Pure CPU NumPy vectorized accumulation.
- **Numerical precision**: Compute delays in `float64` before rounding; accumulate channel sums in `float64` to avoid catastrophic cancellation / precision loss on long bands, then optionally store output as `float32`.

## 5. Assumptions & limitations (v0.4)

- Search-mode observations only (`ObservationMode.SEARCH`); fold-mode archives are already phase-folded.
- Uniform sampling interval (`tsamp_s > 0`) required.
- Assumes constant channel frequencies across the observation (subint-dependent `DAT_FREQ` requires per-subint delay recomputation — flagged explicitly via `ProcessingCompatibilityError` in v0.4.0 unless enabled).
- Incoherent dedispersion cannot remove intra-channel dispersion smearing (coherent dedispersion requires complex baseband voltages, out of scope for v0.4).
