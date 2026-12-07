# Balanced-realization, noise, and stability checks on the 40-mass chain: summary

**Scope:** Three checks on the 40-mass chain with quadratic–cubic spring at mass 29, Rayleigh damping $\bm{C}=\alpha\bm{I}+\beta\bm{K}$, forced at mass 21). Results are in the JSON files named below.

---

## Experiment 1A — Friswell–Penny–Garvey (1996) Balanced Realization (`BR12_fo`, `BR12_so`)

- **Formulation:** 80-state linear chain with inputs $\bm{B}_{\mathrm{in}} = [\bm{b}, \bm{g}]$ ($\bm{b}=\bm{e}_{21}, \bm{g}=\bm{e}_{29}$) and output $y = \bm{g}^{\mathsf{T}}\bm{x}$.
  - `BR12_fo`: Top-12 left singular vectors of the 24 dominant first-order balanced displacement states.
  - `BR12_so`: QR-orthonormalized top-12 modes of the $40\times 40$ second-order position-Gramian pair $(\bm{W}_{\mathrm c,qq}, \bm{W}_{\mathrm o,qq})$.
- **Geometry vs. $\{\bm{K}^{-1}\bm{g}, \bm{g}, \bm{K}\bm{g}\}$ (`results_1a_br12.json`):**
  - `BR12_fo`: `lev29 = 0.641`, `res(K^-1 g) = 0.027`, `res(g) = 0.599`, `res(K g) = 0.856`.
  - `BR12_so`: `lev29 = 0.965`, `res(K^-1 g) = 0.011`, `res(g) = 0.188`, `res(K g) = 0.413`.
- **Forced 5-history census at $2.05\,\omega_1$ (`255` records) + `rest` across 3 frequencies:**
  - `BR12_fo` performs at the bottom (**`55/85` spurious aperiodic**, tying `M10S2`; $\tau = 0.6518$; `10/12` and `6/19` on `1.03 w3` / `1.03 w2` rest histories). It holds $\bm{K}^{-1}\bm{g}$ but not $\bm{g}$ or $\bm{K}\bm{g}$ (residuals above).
  - `BR12_so` captures most of $\bm{g}$ and cuts spurious chaos at $2.05\,\omega_1$ to **`12/85`**, yet still misses $\bm{K}\bm{g}$: it trails `M9F3` and `U12a` across all metrics ($\tau = 0.7389$ vs. `0.9130` / `0.8117`), reproduces only **`1/12`** real aperiodic records (`medErr = 0.1122`), and leaves **`5/12`** (`1.03 w3` rest) and **`4/19`** (`1.03 w2` rest) spurious aperiodic records.

---

## Experiment 1B — `U12a` Noise Floor & Blind-Release Stress Test (`results_1b_noise_blind.json`)

- **Clean verification:** Reproduces stored `U12a` to $2.68\times 10^{-7}\text{ deg}$ (`rank@1e-6 = 12`, rest $\tau = 0.8367$, `2/17` spurious).
- **Additive Gaussian noise cliff (`3` random seeds per SNR on `disp`/`vel`/`acc`):** The 11th and 12th union singular values are $\widehat\sigma_{11} = 2.6\times 10^{-4}$ and $\widehat\sigma_{12} = 8.2\times 10^{-6}$; the agreement of the identification without denoising degrades from 140 dB, although its spurious count does not rise there (`1/17` against `2/17` clean; on the rest history these are also the amplitude counts), and the identification fails at 100 dB (ranks are medians over the three seeds; the census uses the first 12 columns of the first seed's union):
  - `140 dB` ($10^{-7}$): `rank@1e-6 = 14`, `lev29 = 0.946`, `res(g) = 0.231`, rest $\tau = 0.7755$, `1/17` spurious.
  - `120 dB` ($10^{-6}$): `rank@1e-6 = 14`, `lev29 = 0.883`, `res(g) = 0.341`, rest $\tau = 0.7143$, `5/17` spurious (`0/2` realAp).
  - `110 dB`: `rank@1e-6 = 18`, `lev29 = 0.491`, `res(g) = 0.713`.
  - `100 dB` ($10^{-5}$): `rank@1e-6 = 26`, `lev29 = 0.372`, `res(g) = 0.793`, rest $\tau = 0.0204$, `13/17` spurious.
  - `80 dB` ($10^{-4}$): `rank@1e-6 = 40`, `lev29 = 0.256`, rest $\tau = 0.0408$, `7/17` spurious.
- **Blind non-census releases (`blind_low6` modes 1–6 tracking 1–4; `blind_imp21` impulse at mass 21 tracking 1–4):**
  - `blind_low6` recovers `rank@1e-6 = 12`, `lev29 = 0.992`, `res(g) = 0.088`, `res(Kg) = 0.264`, `max_angle_to_U12a = 4.99 deg`, and rest $\tau = 0.7755$ (`6/17` spurious).
  - `blind_imp21` recovers `lev29 = 0.992`, `res(g) = 0.089`, `res(Kg) = 0.271`, and rest $\tau = 0.7551$ (`6/17` spurious). Both leave fewer rest spurious records than `MD12`/`CB12`/`MC12` (`7–11/17`) without census input; the census-informed release gives `2/17`.

---

## Experiment 1C — Exact DOP853 Continuation & Physical $|\mu| = 1$ Stability (`results_1c_exact_continuation.json`)

- **At $2.05\,\omega_1$ (`Part A`, exact multi-branch continuations with `19/19` grid coverage across 12/13 stored models):**
  - Strictly at the physical Floquet boundary $|\mu| = 1$, agreement with `FULL`'s P1 stability (`agree19` across the 19 $A\ge 50$ grid points; `agree200` on 200 log-spaced points) separates the low- and high-spurious groups of bases (an association across bases; amplitude by amplitude, 25 of 59 spurious amplitude instances fall where a stable P1 was lost, see the paper):
    - **Low-spurious (`5–13/85`):** `KRY12b` (`0.947`, `1/11` spurious-unstable), `LP12` (`0.947`, `1/11`), `U12a` (`0.895`, `1/11`), `KRY12a` (`0.895`, `2/11`) — failing points are localized `PD` / `fold` shifts.
    - **High-spurious (`23–55/85`):** `MDu84` (`0.737`, `3/11`), `POD12` (`0.632`, `4/11`), `CB12` (`0.579`, `5/11`), `MC12` (`0.474`, `8/11`), `MD12` (`0.421`, `7/11`), `MT12` (`0.421`, `6/11`), `MDu40` (`0.421`, `8/11`), `SOD12` (`0.375`, `6/10` on `16/19` covered).
  - `MDu84` (`30` spurious) has high shape leverage, and its P1 branch loses stability across 3 `FULL`-stable grid points (and differs on `16.5%` of the 200-point $A\ge 50$ range vs `11.0%` for `U12a`).
- **Key transfer checks (`Part B`, census-seeded + projected-`FULL` shooting, zero `HB7`):**
  - **`POD12` at $1.03\,\omega_2$ (`0` spurious):** Converged at `18/19` amplitudes; at the `17` amplitudes covered by both it agrees with `FULL` on stability at all `17` (`agree = 1.000`), directly contrasting `MC12` (`6/14` spurious PD/fold instabilities, `agree = 0.571`).
  - **`SHB12` (`M10U2`) at $1.03\,\omega_3$ (`28` spurious):** Shooting finds a **local `PD` instability** (`2/5` `FULL`-stable grid points unstable, `agree = 0.600`).
