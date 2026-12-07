# Stage 2 Summary: Second Physical Structure Verification

## 1. Branch A Diagnostic: Clamped–Clamped FE Euler–Bernoulli Beam ($N=22$, $\bm{M}\neq\bm{I}$)
- **Model (`beam_common.py`, `calibrate_fe_beam.py`, `calibrate_fe_beam_modal.py`):** 12 Hermite elements ($N=22$ unconstrained transverse/rotational DOFs), consistent non-diagonal mass matrix, quadratic–cubic grounded spring ($k_2=0.4,\,k_3=1.0$) at node 8, harmonic forcing at node 5.
- **Spectrum ($k^4$ separation):** $\hat{\omega}_{1..8} = [1.0000,\,2.7568,\,5.4064,\,8.9444,\,13.3819,\,18.7381,\,25.0433,\,32.3380]$.
- **Regime-gate outcome:** Under both Rayleigh damping ($P=8$, $A\in[1,4000]$, `calibration_probe.json`) and uniform modal damping ($\zeta=0.01$, $P\in\{5,6\}$, $A\in[5,20000]$, `calibration_modal_probe.json`), `MT` and `MD` at low order ($P=5\text{--}8$) already spanned the static flexibility and low-band driven response (`MT8`/`MD8` produced $0\text{--}1$ spurious `CH`/`QP` mismatches across the 20-amplitude sweeps), while dropping below the driven frequency at `Om_105w4` broke `M3F3` (dropping mode 4 at $\hat{\omega}_4=8.9444$ when $\Omega = 1.05\,\hat{\omega}_4$). This confirms the predicted $k^4$ stiffness-separation boundary of the closure mechanism and triggered the pre-planned pivot to Branch B.

## 2. Branch B Full Benchmark: 2D Q1 FE Square Membrane ($N=36$, $\bm{M}\neq\bm{I}$)
- **Model (`membrane_common.py`, `run_membrane_benchmark.py`, protocol SHA-256 `390c4015cf93...`):**
  - $7\times 7$ bilinear Q1 finite-element square membrane on $[0,1]^2$ with homogeneous Dirichlet boundary ($6\times 6=36$ interior DOFs), consistent non-diagonal mass ($\|\bm{M}_{\mathrm{phys}}-\operatorname{diag}(\bm{M}_{\mathrm{phys}})\|_{\mathrm{F}}/\|\bm{M}_{\mathrm{phys}}\|_{\mathrm{F}} = 0.4240$), grounded quadratic–cubic spring ($k_2=0.4,\,k_3=1.0$) at node $(4,5)$ with local linear stiffness $k_{\mathrm{loc}} = (\bm{g}^{\mathsf{T}}\bm{K}^{-1}\bm{g})^{-1} = 13.8341$, and harmonic point forcing $\bm{b}$ at node $(2,3)$ at $\Omega = 1.85\,\hat{\omega}_1 = 1.8500$.
  - First 10 dimensionless frequencies exhibit dense 2D spectral clustering and exact degenerate pairs: $\hat{\omega}_{1..10} = [1.0000,\,1.6131,\,1.6131,\,2.0504,\,2.3714,\,2.3714,\,2.6881,\,2.6881,\,3.2012,\,3.2517]$.
  - **Two damping regimes:** Case **M1** (Rayleigh proportional damping, $\zeta_1=\zeta_3=0.01$) and Case **M2** (M1 plus a localized non-proportional dashpot at node $(2,5)$ with $\hat{c}_d=1.174$; modal off-diagonal coupling $0.4512$ across the first 12 modes and $0.7902$ across all 36 modes).
  - **Census design:** 25 amplitudes $A\in[10,\,6000]$ (log-spaced; strong-forcing subset $A_{\mathrm{hi}}\ge 100$ covers $j=9..24$, 48 records across `rest`, `up`, `down`), 12 models (`FULL` + 11 equal-order $P=12$ ROMs), $1800$ records total; `0` `NaN`/`Inf`.
  - **Empirical free-decay protocol (`U12`, `POD12`):** Single-mode unrotated releases of the lowest 8 FE modes ($E_{\mathrm{mode}}=2000$, $100$ fundamental periods, $12$ windows per mode); union SVD rank@$10^{-6}$ rises from `14` (M1) to `22` (M2).

### Summary Census Results (`results_stage2.json`)
- **M1 (Rayleigh damping, $n_{\mathrm{scored}}=71$; strong-forcing FULL: $33\,\mathrm{P1}, 3\,\mathrm{P2}, 3\,\mathrm{P3}, 5\,\mathrm{CH}, 4\,\mathrm{UND}$; $n_{\mathrm{hp,hi}}=39$, $n_{\mathrm{realAp}}=5$):**
  - `M10F2`: $\tau=0.8732$, $\tau_{\mathrm{hi}}=0.7955$, spurious $4/39$ ($\mathrm{CH}=4$), `realAp` $2/5$, `medErr` $0.1800$, $\mathrm{res}(\bm{g})=0.000$, $\mathrm{res}(\bm{K}\bm{g})=0.156$. (**Best overall $\tau$ and lowest spurious count.**)
  - `BR12_so`: $\tau=0.8028$, $\tau_{\mathrm{hi}}=0.6818$, spurious $6/39$, `realAp` $2/5$, `medErr` $0.4368$, $\mathrm{res}(\bm{g})=0.309$.
  - `POD12`: $\tau=0.7817$, $\tau_{\mathrm{hi}}=0.6477$, spurious $11/39$, `medErr` $0.1798$.
  - `FP12`: $\tau=0.7746$, $\tau_{\mathrm{hi}}=0.6364$, spurious $8/39$, `medErr` $0.1802$, $\mathrm{res}(\bm{g})=0.056$.
  - `U12`: $\tau=0.7606$, $\tau_{\mathrm{hi}}=0.6136$, spurious $12/39$, `medErr` $0.1690$, $\mathrm{res}(\bm{g})=0.206$.
  - `M9F3`: $\tau=0.7394$, $\tau_{\mathrm{hi}}=0.5795$, spurious $9/39$, `medErr` $0.1839$, $\mathrm{res}(\bm{g})=0.000$, $\mathrm{res}(\bm{K}\bm{g})=0.000$.
  - `BR12_fo`: $\tau=0.7324$, $\tau_{\mathrm{hi}}=0.5682$, spurious $6/39$, `medErr` $0.4561$.
  - `CB12`: $\tau=0.7042$, $\tau_{\mathrm{hi}}=0.5227$, spurious $21/39$ ($\mathrm{CH}=9$), `medErr` $0.1590$, $\mathrm{res}(\bm{g})=0.447$. (**Highest spurious count.**)
  - `M10S2`: $\tau=0.6479$, $\tau_{\mathrm{hi}}=0.4318$, spurious $16/39$, `medErr` $0.0234$, $\mathrm{res}(\bm{g})=0.399$.
  - `MD12`: $\tau=0.6338$, $\tau_{\mathrm{hi}}=0.4091$, spurious $12/39$, `medErr` $0.1605$, $\mathrm{res}(\bm{g})=0.353$.
  - `MT12`: $\tau=0.4930$, $\tau_{\mathrm{hi}}=0.1818$, spurious $7/39$, `medErr` $0.1568$, $\mathrm{res}(\bm{g})=0.925$. (**High-amplitude collapse.**)

- **M2 (Non-proportional dashpot at $(2,5)$, $n_{\mathrm{scored}}=75$; strong-forcing FULL: $36\,\mathrm{P1}, 6\,\mathrm{P3}, 3\,\mathrm{P7}, 3\,\mathrm{CH}$; $n_{\mathrm{hp,hi}}=45$, $n_{\mathrm{realAp}}=3$):**
  - `M10F2`: $\tau=0.9467$, $\tau_{\mathrm{hi}}=0.9167$, spurious $3/45$ ($\mathrm{CH}=3$), `realAp` $3/3$, `medErr` $0.1790$. (**Best overall $\tau$, lowest spurious count, perfect `realAp`.**)
  - `M9F3`: $\tau=0.8800$, $\tau_{\mathrm{hi}}=0.8125$, spurious $6/45$, `realAp` $3/3$, `medErr` $0.1831$.
  - `POD12`: $\tau=0.8000$, $\tau_{\mathrm{hi}}=0.6875$, spurious $9/45$, `medErr` $0.1734$, $\mathrm{res}(\bm{g})=0.364$.
  - `BR12_fo`: $\tau=0.7867$, $\tau_{\mathrm{hi}}=0.6667$, spurious $10/45$, `medErr` $0.4481$, $\mathrm{res}(\bm{g})=0.352$.
  - `FP12`: $\tau=0.7733$, $\tau_{\mathrm{hi}}=0.6458$, spurious $12/45$, `medErr` $0.1789$.
  - `MD12`: $\tau=0.7600$, $\tau_{\mathrm{hi}}=0.6250$, spurious $9/45$, `realAp` $2/3$, `medErr` $0.1596$.
  - `M10S2`: $\tau=0.7467$, $\tau_{\mathrm{hi}}=0.6042$, spurious $14/45$, `realAp` $3/3$, `medErr` $0.0303$.
  - `U12`: $\tau=0.7200$, $\tau_{\mathrm{hi}}=0.5625$, spurious $6/45$, `medErr` $0.1808$, $\mathrm{res}(\bm{g})=0.248$.
  - `CB12`: $\tau=0.7200$, $\tau_{\mathrm{hi}}=0.5625$, spurious $18/45$ ($\mathrm{CH}=12$), `realAp` $3/3$, `medErr` $0.1588$. (**Highest spurious count.**)
  - `MT12`: $\tau=0.4933$, $\tau_{\mathrm{hi}}=0.2083$, spurious $7/45$, `medErr` $0.1564$. (**High-amplitude collapse.**)
  - `BR12_so`: $\tau=0.4533$, $\tau_{\mathrm{lo}}=0.1111$, $\tau_{\mathrm{hi}}=0.6458$, spurious $11/45$, `medErr` $0.3653$. (**Degrades at low amplitude under strong localized non-proportional damping.**)

## 3. Degenerate-Mode Nodal Diagnostic (`results_stage2_g_aligned_diagnostic.json`)
- When the free-decay release on the 2D square membrane was restricted to a 5-mode combination of the **$\bm{g}$-active rotated eigenmodes** (`[0, 1, 3, 4, 6]`), proportional Rayleigh damping (`M1`) left the $\bm{g}$-nodal degenerate partner of $(\hat{\omega}_2=\hat{\omega}_3=1.6131)$ completely unexcited. Under forcing at $(2,3)$, `FULL` placed $56.4\% + 12.6\%$ of steady linear energy into the degenerate pair, so both free-decay bases failed the pointwise orbit-distance tolerance (`STATE_TOL = 0.50`, `j=0` projection error $0.681$ and $0.683$; $\tau=0.0845$ for `U12`, $\tau=0.0634$ for `POD12`). Localized non-proportional damping (`M2`) coupled the degenerate twins during decay (`rank_1e6` increased from $17$ to $25$) and restored low-amplitude tracking, while `U12`'s contact residual worsened to $\mathrm{res}(\bm{g})=0.659$. Separating individual unrotated eigenmode releases (Sect. 2 above) removes this nodal blind spot, while highlighting a genuine 2D symmetry requirement for free-decay identification.
