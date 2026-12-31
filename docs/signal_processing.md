# Signal Processing Foundations

This document defines the mathematical conventions used by ASTRA v0.1.

## 1. Sampling frequency and Nyquist limit

For a uniformly sampled real-valued signal $x[n] = x(n \Delta t)$ with sampling interval $\Delta t$ and sampling frequency $f_s = 1 / \Delta t$:

- The Nyquist frequency is $f_{\text{Nyquist}} = f_s / 2$.
- When `sampling_rate_hz` is unknown (`None`), ASTRA never fabricates Hz. It reports normalized digital frequency in `cycles/sample` spanning $[0, 0.5]$.

## 2. Single-sided FFT amplitude spectrum

Given length $N$, analysis window $w[n]$ (periodic / DFT-even), and FFT length $N_{\text{fft}} \ge N$:

$$
X[k] = \sum_{n=0}^{N_{\text{fft}}-1} w[n] x[n] e^{-j 2\pi k n / N_{\text{fft}}}
$$

with coherent gain $G_c = \sum_{n=0}^{N-1} w[n]$.

The single-sided amplitude spectrum is:

- $A[0] = |X[0]| / G_c$ (DC bin)
- $A[k] = 2 |X[k]| / G_c$ for interior positive-frequency bins
- $A[N_{\text{fft}}/2] = |X[N_{\text{fft}}/2]| / G_c$ when $N_{\text{fft}}$ is even (Nyquist bin)

Under this normalization, a pure cosine $A_0 \cos(2\pi f_0 t + \phi)$ aligned with an FFT bin produces a peak amplitude of $A_0$ in the original signal units.

## 3. Frequency resolution vs. zero padding

- **Physical (Rayleigh) resolution**: $\Delta f_{\text{res}} = f_s / N$, governed by observation duration $T = N / f_s$ and window main-lobe width.
- **FFT bin spacing**: $\Delta f_{\text{bin}} = f_s / N_{\text{fft}}$.

Zero padding ($N_{\text{fft}} > N$) interpolates the spectrum onto a finer frequency grid and reduces scalloping loss, **but does not improve true frequency resolution**.

## 4. Window selection

| Window | Main-lobe width | Sidelobe suppression | Typical use |
| --- | --- | --- | --- |
| `boxcar` | Narrowest | Weakest (high leakage) | Bin-centered tones or transient energy checks |
| `hann` (default) | Moderate | Good | General-purpose spectral analysis |
| `hamming` | Moderate | Moderate | Slight main-lobe reduction over Hann |
| `blackman` / `blackmanharris` | Wide | Strongest | Detecting weak tones near strong tones |

## 5. Amplitude spectrum vs. Power Spectral Density (PSD)

- **Amplitude spectrum** (`compute_fft_spectrum`): units of `signal_unit`. Suitable for measuring amplitudes of discrete tonal sinusoids.
- **Power Spectral Density** (`compute_psd_welch`): estimated via Welch's averaged modified periodogram with `scaling="density"`, units of `(signal_unit)^2 / Hz` (or `(signal_unit)^2 / (cycles/sample)` when $f_s$ is unknown). Integrating PSD over $[0, f_s/2]$ approximates signal variance/power for broadband noise.

## 6. Short-Time Fourier Transform (STFT)

`compute_spectrogram` wraps `scipy.signal.stft` with configurable segment length `nperseg`, overlap `noverlap`, FFT length `n_fft`, window, `boundary`, and `padded`.

- **Default boundary**: `boundary="zeros"` pads symmetrically by `nperseg // 2` samples on both ends so frames center on the signal start and end.
- **Default trailing padding**: `padded=True` zero-pads the end to complete the final frame.
- Pass `boundary=None, padded=False` to analyze strictly unpadded interior frames.

Time-frequency trade-off: larger `nperseg` improves frequency resolution ($\Delta f \propto f_s / \text{nperseg}$) while coarsening time resolution ($\Delta t \propto \text{nperseg} / f_s$).

## 7. Signal features

- **Discrete-time energy**: $E = \sum_{n=0}^{N-1} x[n]^2$ (units: `signal_unit^2 * sample`; not physical Joules).
- **RMS amplitude**: $x_{\text{rms}} = \sqrt{E / N}$.
- **Peak-to-RMS ratio (crest factor)**: $\max(|x[n]|) / x_{\text{rms}}$, `None` if $x_{\text{rms}} = 0$.
- **Spectral centroid**: $\frac{\sum_k f[k] A[k]}{\sum_k A[k]}$.
- **Spectral bandwidth**: $\sqrt{\frac{\sum_k (f[k] - C)^2 A[k]}{\sum_k A[k]}}$.
- **Spectral flatness (Wiener entropy)**: ratio of geometric mean to arithmetic mean of power bins $P[k] = A[k]^2$, bounded in $[0, 1]$ (approaches 0 for tonal signals, 1 for flat white noise).
