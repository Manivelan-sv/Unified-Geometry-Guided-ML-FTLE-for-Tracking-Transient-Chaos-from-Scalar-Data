<div align="center">

<h1>Unified Geometry-Guided Machine Learning<br>for Finite-Time Lyapunov Exponents</h1>

<p><strong>Equation-free estimation of transient chaos and finite-time instability from scalar time series</strong></p>

<p>
  <a href="https://doi.org/10.1007/s11071-026-13252-7">
    <img src="https://img.shields.io/badge/Nonlinear_Dynamics-114(24)%2C_1331_(2026)-0F4C81?style=for-the-badge&logo=springer&logoColor=white" alt="Nonlinear Dynamics">
  </a>
  <a href="https://doi.org/10.5281/ZENODO.20415543">
    <img src="https://img.shields.io/badge/Zenodo-Archive-1682D4?style=for-the-badge&logo=zenodo&logoColor=white" alt="Zenodo Archive">
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/DOI-10.1007%2Fs11071--026--13252--7-1E293B?style=flat-square" alt="DOI">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/License-MIT-0D9488?style=flat-square" alt="MIT License">
</p>

<p>
  <a href="#pipeline">Pipeline</a> &bull;
  <a href="#methods">Methods</a> &bull;
  <a href="#benchmark-datasets">Datasets</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#reproducing-the-figures">Figures</a> &bull;
  <a href="#repository-structure">Structure</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

> **S. V. Manivelan, A. Velichko, and I. Manimehan**, _"Unified geometry-guided machine learning for finite-time Lyapunov exponents estimation from scalar data,"_ **Nonlinear Dynamics** **114**(24), 1331 (2026).

---

<table align="center" width="100%">
  <tr>
    <td align="center" width="25%">
      <h3>Equation-Free</h3>
      <sub>Operates solely on a univariate scalar observable <code>x(t)</code> — no governing equations required.</sub>
    </td>
    <td align="center" width="25%">
      <h3>Dual-Branch</h3>
      <sub>Fuses local <i>k</i>-NN forecast divergence with global Poincaré attractor morphology via PLSR.</sub>
    </td>
    <td align="center" width="25%">
      <h3>4 Geometric Metrics</h3>
      <sub>Supports <code>JSD</code>, <code>SSIM</code>, <code>HDF</code>, and <code>IOU</code> for gradual and abrupt regime shifts.</sub>
    </td>
    <td align="center" width="25%">
      <h3>Noise-Resilient</h3>
      <sub>Spatial binning acts as a topological regularizer under AWGN down to moderate SNRs (~20 dB).</sub>
    </td>
  </tr>
</table>

---

## Pipeline

The framework pairs two complementary, equation-free branches from a single sliding-window scalar observable. The predictive branch provides the quantitative instability scale, the geometric branch encodes macroscopic phase-space reorganization, and a 1-component PLSR bridge fuses them—while the analytical QR-FTLE reference is strictly held out for independent validation.

<div align="center">
  <img src="Fig_1.png" alt="Unified Geometry-Guided ML-FTLE Workflow (Fig. 1)" width="100%">
  <p><sub><b>Fig. 1.</b> Algorithmic workflow combining predictive ML-FTLE (<i>k</i>-NN forecast divergence) and geometry-guided Poincaré-FTLE (PLSR projection) with held-out QR-FTLE validation.</sub></p>
</div>

---

## Methods

<table>
  <tr>
    <th width="50%" align="left">Predictive ML-FTLE &mdash; <code>core/ml_ftle.py</code></th>
    <th width="50%" align="left">Geometry-Guided Poincaré-FTLE &mdash; <code>core/poincare_ftle.py</code></th>
  </tr>
  <tr>
    <td valign="top">
      Measures local chaotic divergence from out-of-sample, inverse-distance weighted <i>k</i>-NN forecast errors across horizons <code>h ∈ [1, H_max]</code>. Extracts <code>λ̂_ML</code> as the OLS slope of <code>ln[GMAE(h)]</code> vs. <code>h·Δt</code>.
      <br><br>
      <b>Key API</b>
      <ul>
        <li><code>robust_scale(x)</code> &mdash; zero-median, IQR scaling (std fallback)</li>
        <li><code>embed_for_ml(x, m, tau, h)</code> &mdash; delay-coordinate embedding</li>
        <li><code>ftle_for_window(x, dt, ...)</code> &mdash; returns <code>(slope, 0.0, 0.0, meta)</code></li>
      </ul>
    </td>
    <td valign="top">
      Maps each window to a 2-D lagged binary Poincaré occupancy grid, selects a compact basis of dissimilar attractors via greedy max-min, and projects the normalized closeness matrix onto <code>λ̂_ML</code> using 1-component PLSR (optional OLS/GBR via <code>_fit_calibrator</code>).
      <br><br>
      <b>Key API</b>
      <ul>
        <li><code>run_phase1_2(dataset_dir, P)</code> &mdash; grids, basis &amp; closeness matrix</li>
        <li><code>run_phase3_plsr(dataset_dir, recalc, t, lam)</code> &mdash; <code>pc1</code> &amp; <code>λ̂_geo^(μ)</code></li>
        <li><code>poincare_proxy_series(...)</code> &mdash; in-memory sweep runner</li>
      </ul>
    </td>
  </tr>
</table>

### Dissimilarity Metrics ($\mu$)

|   Metric   | Full Name                   | Structural Property Captured                    | Best Suited For                                                                         |
| :--------: | :-------------------------- | :---------------------------------------------- | :-------------------------------------------------------------------------------------- |
| **`JSD`**  | Jensen–Shannon Divergence   | Distributional shift in occupancy histograms    | General density changes                                                                 |
| **`SSIM`** | Structural Similarity Index | Local structural and density pattern similarity | Gradual damping ($\mathcal{D}_1$) & abrupt collapses ($\mathcal{D}_2$, $\mathcal{D}_4$) |
| **`HDF`**  | Hausdorff Distance          | Worst-case boundary separation of occupied sets | Abrupt chaos-to-periodic transitions ($\mathcal{D}_3$)                                  |
| **`IOU`**  | Intersection over Union     | Occupied-pixel overlap fraction                 | Gradual phase-space contraction ($\mathcal{D}_1$)                                       |

---

## Benchmark Datasets

Four synthetic transient-chaos benchmarks ($\mathcal{D}_1$–$\mathcal{D}_4$, Appendix A) are evaluated using the scalar observable $x(t)$:

|       Dataset       | Governing System                  | Parameters & Initial Conditions $(x_0, y_0, z_0)$               | Dynamical Transition                          |
| :-----------------: | :-------------------------------- | :-------------------------------------------------------------- | :-------------------------------------------- |
| **$\mathcal{D}_1$** | Memcapacitive oscillator (Eq. A1) | $a=1,\; b=1.3,\; c=0.435,\; d=0.1,\; e=0$;\; $(0.1, -1.5, 0)$   | Gradual damping: chaos → fixed point          |
| **$\mathcal{D}_2$** | Memcapacitive oscillator (Eq. A1) | $a=1,\; b=1.3,\; c=1.5,\; d=0.1,\; e=0.27$;\; $(-0.2, 3, 2)$    | Abrupt collapse: chaos → fixed point          |
| **$\mathcal{D}_3$** | Memcapacitive oscillator (Eq. A1) | $a=1,\; b=1.3,\; c=2.7505,\; d=0.1,\; e=0$;\; $(0.1, 0.1, 0.1)$ | Transition: chaos → periodic orbit            |
| **$\mathcal{D}_4$** | Lorenz system (Eq. A2)            | $\sigma=10.0,\; \rho=23.64,\; \beta=8/3$;\; $(0.0, 10.0, 10.0)$ | Abrupt collapse: transient chaos → stationary |

> [!TIP]
> `parameters/data_1.py`–`data_3.py` provide ready-to-run configs for the memcapacitive oscillator ($\mathcal{D}_1$–$\mathcal{D}_3$). Saved runs for Figs. 5 and 8–13 reference `data_5` for the Lorenz system ($\mathcal{D}_4$) and legacy IDs `data_2`–`data_4` for $\mathcal{D}_1$–$\mathcal{D}_3$. Place custom CSVs at `data/<dataset>/csv_mkg/ode_trajectory.csv` to run on your own time series.

---

## Quick Start

Requires **Python 3.9+** (notebooks were executed on Python 3.11.9).

```bash
git clone https://github.com/Manivelan-sv/Unified-Geometry-Guided-ML-FTLE-for-Tracking-Transient-Chaos-from-Scalar-Data.git
cd Unified-Geometry-Guided-ML-FTLE-for-Tracking-Transient-Chaos-from-Scalar-Data
pip install numpy scipy pandas matplotlib scikit-learn scikit-image
```

<details>
<summary><b>Optional dependency</b> &mdash; adaptive delay/dimension selection (Lorenz notebook)</summary>

<br>

To run DMI/FNN estimation of $\tau$ and $m$ inside [FIg_4_Lorenz_ML_FTLE.ipynb](FIg_4_Lorenz_ML_FTLE.ipynb):

```bash
pip install nolitsa
```

</details>

---

## Reproducing the Figures

Execute the notebooks sequentially. Hyperparameters are discovered automatically from `parameters/`, and all evaluations score proxies against `qr_ftle.csv` on their common time-aligned overlap using **Spearman $\rho$** (monotonic tracking) and **MCC** (binary chaotic/non-chaotic classification).

| Step  | Notebook                                                                               | Generated Artifacts & Paper Target                                                           |
| :---: | :------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------- |
| **1** | [QR_FTLE.ipynb](QR_FTLE.ipynb)                                                         | `ode_trajectory.csv`, `qr_ftle.csv` (analytical reference)                                   |
| **2** | [Fig_2_ml_ftle_composite_explainer.ipynb](Fig_2_ml_ftle_composite_explainer.ipynb)     | **Fig. 2** &mdash; ML-FTLE mechanics ($\mathcal{D}_1$) & `ml_ftle.csv`                       |
| **3** | [Fig_3_5_ML_FTLE.ipynb](Fig_3_5_ML_FTLE.ipynb)                                         | **Figs. 3–4** &mdash; abrupt ($\mathcal{D}_2$) & periodic ($\mathcal{D}_3$) transitions      |
| **4** | [FIg_4_Lorenz_ML_FTLE.ipynb](FIg_4_Lorenz_ML_FTLE.ipynb)                               | **Fig. 5** &mdash; Lorenz system ($\mathcal{D}_4$)                                           |
| **5** | [Fig_6_7_Composite_Basis_Attractors.ipynb](Fig_6_7_Composite_Basis_Attractors.ipynb)   | **Figs. 6–7** &mdash; basis attractors & PLSR proxy ($\mathcal{D}_1$, SSIM)                  |
| **6** | [Fig_8_9_Quantitative_Performance.ipynb](Fig_8_9_Quantitative_Performance.ipynb)       | **Figs. 8–9 & Table 1** &mdash; quantitative benchmark ($\rho$, MCC, MAE, RMSE, Bias, $R^2$) |
| **7** | [Fig_10_ML_FTLE_Hyperparameter.ipynb](Fig_10_ML_FTLE_Hyperparameter.ipynb)             | **Fig. 10** &mdash; ML-FTLE sensitivity ($W$, $k$, $H_{\max}$)                               |
| **8** | [Fig_11_Poincare_FTLE_hyperparameter.ipynb](Fig_11_Poincare_FTLE_hyperparameter.ipynb) | **Fig. 11** &mdash; Poincaré-FTLE sensitivity ($W$, $B$, $N_{\mathrm{rep}}$)                 |
| **9** | [Fig_12_Noise_Robustnes.ipynb](Fig_12_Noise_Robustnes.ipynb)                           | **Figs. 12–13** &mdash; AWGN noise robustness ($\rho$, MCC)                                  |

---

## Repository Structure

```text
.
├── core/
│   ├── ml_ftle.py                              # ML-FTLE estimator (scaling, embedding, k-NN GMAE slope)
│   └── poincare_ftle.py                        # Poincaré-FTLE pipeline (Phase 1–3, PLSR/OLS calibration)
│
├── parameters/
│   ├── __init__.py                             # Dynamic loader (discover_all_params, load_dataset_params)
│   ├── data_1.py                               # Dataset D₁ (memcapacitive oscillator)
│   ├── data_2.py                               # Dataset D₂ (memcapacitive oscillator)
│   └── data_3.py                               # Dataset D₃ (memcapacitive oscillator)
│
├── QR_FTLE.ipynb                               # Analytical QR-Benettin reference generation
├── Fig_2_ml_ftle_composite_explainer.ipynb     # Fig. 2
├── Fig_3_5_ML_FTLE.ipynb                       # Figs. 3–4
├── FIg_4_Lorenz_ML_FTLE.ipynb                  # Fig. 5
├── Fig_6_7_Composite_Basis_Attractors.ipynb    # Figs. 6–7
├── Fig_8_9_Quantitative_Performance.ipynb      # Figs. 8–9 & Table 1
├── Fig_10_ML_FTLE_Hyperparameter.ipynb         # Fig. 10
├── Fig_11_Poincare_FTLE_hyperparameter.ipynb   # Fig. 11
└── Fig_12_Noise_Robustnes.ipynb                # Figs. 12–13
```

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{Manivelan2026,
  title   = {Unified geometry-guided machine learning for finite-time Lyapunov exponents estimation from scalar data},
  author  = {Manivelan, S. V. and Velichko, Andrei and Manimehan, I.},
  journal = {Nonlinear Dynamics},
  volume  = {114},
  number  = {24},
  pages   = {1331},
  year    = {2026},
  issn    = {1573-269X},
  doi     = {10.1007/s11071-026-13252-7},
  url     = {https://doi.org/10.1007/s11071-026-13252-7}
}
```

---

## License & Contact

<div align="center">

Distributed under the **[MIT License](LICENSE)**.

Questions, bugs, or dataset requests? Open a [GitHub Issue](https://github.com/Manivelan-sv/Unified-Geometry-Guided-ML-FTLE-for-Tracking-Transient-Chaos-from-Scalar-Data/issues) or email [manivelan.saminathan@gmail.com](mailto:manivelan.saminathan@gmail.com).

</div>
