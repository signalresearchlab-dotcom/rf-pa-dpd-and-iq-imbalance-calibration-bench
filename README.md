# RF Power Amplifier Memory-Polynomial DPD & Widely-Linear I/Q Calibration Bench

Industrial Python RF transceiver linearization and impairment-forensics bench combining **Widely-Linear I/Q + DC Offset Calibration** and **Indirect Learning Architecture (ILA) Memory-Polynomial Digital Pre-Distortion (`K=5, M=3`)** for `20 MSPS` `64-QAM OFDM` waveforms.

## Diagnostic Visualizations
![AM-AM and AM-PM Linearization](plots/01_pa_am_am_am_pm_linearization.png)
![ACLR Spectral Regrowth Suppression](plots/02_aclr_spectral_regrowth_suppression.png)
![64-QAM Constellation Lock](plots/03_64qam_constellation_iq_dpd_lock.png)
![EVM Convergence Sweep](plots/04_nmse_and_evm_convergence_sweep.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m dpd_bench --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/ofdm_64qam_pa_nonlinear_20msps.cf32` (`complex64`, `20 MSPS`, 96-symbol `64-QAM OFDM` capture under PA + I/Q distortion)
- **Audit Report & SHA-256:** `reports/dpd_calibration_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/rf-pa-dpd-and-iq-imbalance-calibration-bench/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
