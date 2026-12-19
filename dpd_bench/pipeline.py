from __future__ import annotations
import math
import numpy as np
from dpd_bench.models import (
    apply_dpd, apply_pa_memory_model, apply_tx_iq_imbalance,
    calibrate_widely_linear_iq, measure_aclr_db, train_ila_memory_poly_dpd,
)

def generate_64qam_ofdm_waveform(
    num_symbols: int = 96, n_fft: int = 256, cp_len: int = 32,
    active_subcarriers: int = 52, rms_drive: float = 0.44, seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed)
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float64) / math.sqrt(42.0)
    half = active_subcarriers // 2
    bins = np.concatenate([np.arange(-half, 0), np.arange(1, half + 1)]) % n_fft
    w_len = 8
    taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(w_len) / float(w_len)))
    win = np.ones(n_fft + cp_len + w_len, dtype=np.float64)
    win[:w_len] = taper
    win[-w_len:] = taper[::-1]
    sym_step = n_fft + cp_len
    wave = np.zeros(num_symbols * sym_step + w_len, dtype=np.complex128)
    ref_qam = []
    for i in range(num_symbols):
        qam = rng.choice(levels, size=len(bins)) + 1j * rng.choice(levels, size=len(bins))
        ref_qam.append(qam)
        grid = np.zeros(n_fft, dtype=np.complex128)
        grid[bins] = qam
        td = np.fft.ifft(grid) * math.sqrt(float(n_fft))
        ext = np.concatenate([td[-cp_len:], td, td[:w_len]]) * win
        wave[i * sym_step : i * sym_step + len(ext)] += ext
    wave = wave[: num_symbols * sym_step + 4]
    wave *= rms_drive / max(float(np.sqrt(np.mean(np.abs(wave) ** 2))), 1e-20)
    return {"wave": wave, "ref_qam": np.concatenate(ref_qam), "bins": bins, "n_fft": n_fft, "cp_len": cp_len, "num_symbols": num_symbols, "rms_drive": rms_drive}

def demodulate_ofdm_evm(wave: np.ndarray, meta: dict) -> tuple[np.ndarray, float]:
    n_fft, cp_len, n_sym, bins = meta["n_fft"], meta["cp_len"], meta["num_symbols"], meta["bins"]
    sym_len = n_fft + cp_len
    rx_qam = [np.fft.fft(wave[i * sym_len + cp_len : (i + 1) * sym_len])[bins] / math.sqrt(float(n_fft)) for i in range(n_sym)]
    rx_vec, ref_vec = np.concatenate(rx_qam), meta["ref_qam"]
    g_est = np.vdot(ref_vec, rx_vec) / max(float(np.vdot(ref_vec, ref_vec).real), 1e-20)
    rx_norm = rx_vec / g_est
    evm_pct = 100.0 * math.sqrt(float(np.mean(np.abs(rx_norm - ref_vec) ** 2)) / float(np.mean(np.abs(ref_vec) ** 2)))
    return rx_norm, round(evm_pct, 3)

def run_calibration_benchmark(rms_drive: float = 0.44, seed: int = 2026) -> dict:
    meta = generate_64qam_ofdm_waveform(rms_drive=rms_drive, seed=seed)
    x_clean = meta["wave"]
    rng = np.random.default_rng(seed + 1)
    noise = (rng.normal(0.0, 0.0025, len(x_clean)) + 1j * rng.normal(0.0, 0.0025, len(x_clean))) / math.sqrt(2.0)
    y_raw = apply_pa_memory_model(apply_tx_iq_imbalance(x_clean)) + noise
    y_iq_cal, iq_stats = calibrate_widely_linear_iq(y_raw, x_clean)
    w_dpd = train_ila_memory_poly_dpd(x_clean, y_iq_cal, order_k=5, memory_m=3, ridge=1e-4)
    x_dpd1 = apply_dpd(x_clean, w_dpd, order_k=5, memory_m=3)
    y_dpd1_iq, _ = calibrate_widely_linear_iq(apply_pa_memory_model(apply_tx_iq_imbalance(x_dpd1)) + noise, x_clean)
    w_dpd2 = train_ila_memory_poly_dpd(x_dpd1, y_dpd1_iq, order_k=5, memory_m=3, ridge=1e-4)
    x_dpd2 = apply_dpd(x_clean, w_dpd2, order_k=5, memory_m=3)
    y_linearized, _ = calibrate_widely_linear_iq(apply_pa_memory_model(apply_tx_iq_imbalance(x_dpd2)) + noise, x_clean)
    qam_raw, evm_raw = demodulate_ofdm_evm(y_raw, meta)
    _, evm_iq = demodulate_ofdm_evm(y_iq_cal, meta)
    qam_dpd, evm_dpd = demodulate_ofdm_evm(y_linearized, meta)
    aclr_raw, aclr_dpd = measure_aclr_db(y_raw), measure_aclr_db(y_linearized)
    def nmse_db(y_sig: np.ndarray) -> float:
        g = np.vdot(x_clean, y_sig) / max(float(np.vdot(x_clean, x_clean).real), 1e-20)
        return round(10.0 * math.log10(max(float(np.mean(np.abs((y_sig / g) - x_clean) ** 2) / np.mean(np.abs(x_clean) ** 2)), 1e-20)), 2)
    return {
        "rms_drive": rms_drive, "iq_calibration": iq_stats, "evm_raw_pct": evm_raw,
        "evm_iq_only_pct": evm_iq, "evm_dpd_linearized_pct": evm_dpd,
        "nmse_raw_db": nmse_db(y_raw), "nmse_dpd_db": nmse_db(y_linearized),
        "aclr_raw": aclr_raw, "aclr_dpd": aclr_dpd,
        "aclr_improvement_db": round(aclr_raw["aclr_worst_dbc"] - aclr_dpd["aclr_worst_dbc"], 2),
        "x_clean": x_clean, "y_raw": y_raw, "y_linearized": y_linearized, "qam_raw": qam_raw, "qam_dpd": qam_dpd,
    }
