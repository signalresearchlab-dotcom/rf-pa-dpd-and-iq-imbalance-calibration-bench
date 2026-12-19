import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dpd_bench.models import sha256_file
from dpd_bench.pipeline import run_calibration_benchmark

def main():
    ref = run_calibration_benchmark(rms_drive=0.44, seed=2026)
    iq_path = Path("data/ofdm_64qam_pa_nonlinear_20msps.cf32")
    ref["y_raw"].astype(np.complex64).tofile(iq_path)

    x_mag = np.abs(ref["x_clean"][:2500])
    y_raw_mag = np.abs(ref["y_raw"][:2500])
    y_lin_mag = np.abs(ref["y_linearized"][:2500])
    ph_raw = np.degrees(np.angle(ref["y_raw"][:2500] * np.conj(ref["x_clean"][:2500])))
    ph_lin = np.degrees(np.angle(ref["y_linearized"][:2500] * np.conj(ref["x_clean"][:2500])))
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=140)
    ax[0].scatter(x_mag, y_raw_mag, s=5, alpha=0.35, color="#d62728", label="Raw Nonlinear PA + I/Q")
    ax[0].scatter(x_mag, y_lin_mag, s=5, alpha=0.35, color="#1f77b4", label="Linearized (I/Q + MP-DPD)")
    ax[0].plot([0, 1.4], [0, 1.4], "k--", lw=1.0, label="Ideal Linear Gain")
    ax[0].set_title("PA AM-AM Compression & Linearization")
    ax[0].legend(); ax[0].grid(True, alpha=0.3)
    ax[1].scatter(x_mag, ph_raw, s=5, alpha=0.35, color="#d62728", label="Raw PA AM-PM Twist")
    ax[1].scatter(x_mag, ph_lin, s=5, alpha=0.35, color="#2ca02c", label="DPD Phase-Flat Response")
    ax[1].axhline(0, color="k", ls="--", lw=1.0); ax[1].set_ylim(-25, 15)
    ax[1].set_title("PA AM-PM Phase Compensation")
    ax[1].legend(); ax[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("plots/01_pa_am_am_am_pm_linearization.png"); plt.close()

    fs, n_fft = 20_000_000.0, 16384
    win = np.blackman(n_fft)
    fk = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs)) / 1e6
    psd_clean = 20.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(ref["x_clean"][:n_fft] * win))) + 1e-12)
    psd_raw = 20.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(ref["y_raw"][:n_fft] * win))) + 1e-12)
    psd_dpd = 20.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(ref["y_linearized"][:n_fft] * win))) + 1e-12)
    pk = np.max(psd_clean)
    plt.figure(figsize=(8.6, 4.3), dpi=140)
    plt.plot(fk, psd_raw - pk, lw=1.0, color="#d62728", label=f"Uncompensated PA+IQ (ACLR={ref['aclr_raw']['aclr_worst_dbc']:.1f} dBc)")
    plt.plot(fk, psd_dpd - pk, lw=1.1, color="#1f77b4", label=f"I/Q + MP-DPD Linearized (ACLR={ref['aclr_dpd']['aclr_worst_dbc']:.1f} dBc)")
    plt.plot(fk, psd_clean - pk, lw=0.9, color="black", ls="--", alpha=0.6, label="Ideal Clean 64-QAM OFDM")
    plt.ylim(-85, 5); plt.xlim(-10, 10); plt.grid(True, alpha=0.3)
    plt.title(f"64-QAM OFDM Spectral Regrowth Suppression (+{ref['aclr_improvement_db']:.1f} dB ACLR Gain)")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/02_aclr_spectral_regrowth_suppression.png"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=140)
    qr, qd = ref["qam_raw"][:2500], ref["qam_dpd"][:2500]
    ax[0].scatter(qr.real, qr.imag, s=6, alpha=0.45, color="#d62728")
    ax[0].set_title(f"Uncompensated PA + I/Q (EVM={ref['evm_raw_pct']:.2f}%)")
    ax[1].scatter(qd.real, qd.imag, s=6, alpha=0.55, color="#1f77b4")
    ax[1].set_title(f"Widely-Linear I/Q + MP-DPD (EVM={ref['evm_dpd_linearized_pct']:.2f}%)")
    for a in ax:
        a.axhline(0, color="gray", lw=0.7); a.axvline(0, color="gray", lw=0.7)
        a.set_xlim(-1.45, 1.45); a.set_ylim(-1.45, 1.45); a.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("plots/03_64qam_constellation_iq_dpd_lock.png"); plt.close()

    drives = [0.24, 0.30, 0.36, 0.42, 0.46, 0.50]
    ev_raw, ev_iq, ev_dpd = [], [], []
    for d in drives:
        r = run_calibration_benchmark(rms_drive=d, seed=2026)
        ev_raw.append(r["evm_raw_pct"])
        ev_iq.append(r["evm_iq_only_pct"])
        ev_dpd.append(r["evm_dpd_linearized_pct"])
    plt.figure(figsize=(8.0, 4.4), dpi=140)
    plt.plot(drives, ev_raw, "o--", color="#d62728", label="Raw Nonlinear PA + I/Q Imbalance")
    plt.plot(drives, ev_iq, "^-", color="#ff7f0e", label="Widely-Linear I/Q Calibration Only")
    plt.plot(drives, ev_dpd, "s-", lw=2.1, color="#1f77b4", label="Widely-Linear I/Q + Memory-Polynomial DPD")
    plt.axhline(2.5, color="green", ls=":", lw=1.2, label="3GPP 64-QAM EVM Limit (~2.5%)")
    plt.grid(True, alpha=0.35); plt.title("Transceiver Linearization Sweep Across PA Compression Region")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/04_nmse_and_evm_convergence_sweep.png"); plt.close()

    rep = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "sample_rate_hz": fs,
        "reference_run": {k: v for k, v in ref.items() if not hasattr(v, "shape")},
        "hardware_status": "NOT_EXECUTED (synthetic 20 MSPS complex64 64-QAM OFDM transceiver benchmark)",
    }
    Path("reports/dpd_calibration_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep["reference_run"], indent=2))

if __name__ == "__main__":
    main()
