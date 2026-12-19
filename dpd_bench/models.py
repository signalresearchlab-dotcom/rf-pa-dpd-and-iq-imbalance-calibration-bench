from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

def memory_poly_design_matrix(x: np.ndarray, order_k: int = 5, memory_m: int = 3) -> np.ndarray:
    u = np.asarray(x, dtype=np.complex128).reshape(-1)
    n = len(u)
    cols = []
    for m in range(memory_m):
        u_del = np.zeros(n, dtype=np.complex128)
        if m == 0:
            u_del[:] = u
        else:
            u_del[m:] = u[:-m]
        mag = np.abs(u_del)
        for k in range(1, order_k + 1, 2):
            cols.append(u_del * (mag ** (k - 1)))
    return np.column_stack(cols)

def apply_pa_memory_model(x: np.ndarray) -> np.ndarray:
    phi = memory_poly_design_matrix(x, order_k=5, memory_m=3)
    w_pa = np.array([
        1.00 + 0.00j, -0.24 - 0.14j,  0.07 + 0.05j,
        0.12 - 0.06j, -0.05 + 0.03j,  0.015 - 0.01j,
        -0.04 + 0.02j, 0.02 - 0.01j, -0.005 + 0.004j,
    ], dtype=np.complex128)
    return phi @ w_pa

def apply_tx_iq_imbalance(x: np.ndarray, gain_imb_db: float = 1.2, phase_imb_deg: float = 6.5, dc_offset: complex = 0.015 - 0.012j) -> np.ndarray:
    u = np.asarray(x, dtype=np.complex128)
    g = 10.0 ** (gain_imb_db / 20.0)
    phi = math.radians(phase_imb_deg)
    alpha = 0.5 * (1.0 + g * np.exp(1j * phi))
    beta = 0.5 * (1.0 - g * np.exp(-1j * phi))
    return alpha * u + beta * np.conj(u) + dc_offset

def calibrate_widely_linear_iq(rx_ref: np.ndarray, tx_clean: np.ndarray, reg: float = 1e-6) -> tuple[np.ndarray, dict]:
    y = np.asarray(rx_ref, dtype=np.complex128).reshape(-1)
    d = np.asarray(tx_clean, dtype=np.complex128).reshape(-1)
    A = np.column_stack([y, np.conj(y), np.ones(len(y), dtype=np.complex128)])
    gram = A.conj().T @ A + reg * np.eye(3, dtype=np.complex128)
    w = np.linalg.solve(gram, A.conj().T @ d)
    y_eq = A @ w
    irr_before_db = -10.0 * math.log10(max(float(np.mean(np.abs(y - d) ** 2)) / float(np.mean(np.abs(d) ** 2)), 1e-20))
    irr_after_db = -10.0 * math.log10(max(float(np.mean(np.abs(y_eq - d) ** 2)) / float(np.mean(np.abs(d) ** 2)), 1e-20))
    return y_eq, {"iq_suppression_before_db": round(irr_before_db, 2), "iq_suppression_after_db": round(irr_after_db, 2), "dc_removed": True}

def train_ila_memory_poly_dpd(pa_in: np.ndarray, pa_out: np.ndarray, order_k: int = 5, memory_m: int = 3, ridge: float = 1e-4) -> np.ndarray:
    u = np.asarray(pa_in, dtype=np.complex128).reshape(-1)
    y = np.asarray(pa_out, dtype=np.complex128).reshape(-1)
    g0 = np.vdot(u, y) / max(float(np.vdot(u, u).real), 1e-20)
    phi_y = memory_poly_design_matrix(y / g0, order_k=order_k, memory_m=memory_m)
    gram = phi_y.conj().T @ phi_y + ridge * np.eye(phi_y.shape[1], dtype=np.complex128)
    return np.linalg.solve(gram, phi_y.conj().T @ u)

def apply_dpd(x: np.ndarray, w_dpd: np.ndarray, order_k: int = 5, memory_m: int = 3) -> np.ndarray:
    return memory_poly_design_matrix(x, order_k=order_k, memory_m=memory_m) @ w_dpd

def measure_aclr_db(iq: np.ndarray, fs: float = 20_000_000.0, main_bw: float = 4_000_000.0, adj_offset: float = 5_200_000.0) -> dict:
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    n_fft = int(2 ** math.ceil(math.log2(len(x))))
    psd = np.abs(np.fft.fftshift(np.fft.fft(x * np.blackman(len(x)), n=n_fft))) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))
    def band_pwr(fc: float, bw: float) -> float:
        return max(float(np.sum(psd[np.abs(freqs - fc) <= (bw / 2.0)])), 1e-30)
    p_main = band_pwr(0.0, main_bw)
    aclr_l = 10.0 * math.log10(band_pwr(-adj_offset, 1_500_000.0) / p_main)
    aclr_u = 10.0 * math.log10(band_pwr(+adj_offset, 1_500_000.0) / p_main)
    return {"aclr_lower_dbc": round(aclr_l, 2), "aclr_upper_dbc": round(aclr_u, 2), "aclr_worst_dbc": round(max(aclr_l, aclr_u), 2)}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
