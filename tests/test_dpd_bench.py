import json, subprocess, sys
import numpy as np
import pytest
from dpd_bench.models import apply_tx_iq_imbalance, calibrate_widely_linear_iq, measure_aclr_db, memory_poly_design_matrix
from dpd_bench.pipeline import run_calibration_benchmark

def test_memory_poly_basis_shape():
    assert memory_poly_design_matrix(np.ones(128, dtype=np.complex128), order_k=5, memory_m=3).shape == (128, 9)

def test_widely_linear_iq_and_dc_cancellation():
    rng = np.random.default_rng(11)
    x = (rng.normal(size=4096) + 1j * rng.normal(size=4096)) * 0.3
    y_cal, stats = calibrate_widely_linear_iq(apply_tx_iq_imbalance(x, 1.5, 8.0, 0.03 - 0.02j), x)
    assert stats["iq_suppression_after_db"] > 60.0 and abs(complex(np.mean(y_cal - x))) < 1e-5

def test_aclr_measurement_clean_tone():
    t = np.arange(8192) / 20_000_000.0
    assert measure_aclr_db(0.5 * np.exp(1j * 2 * np.pi * 200_000.0 * t))["aclr_worst_dbc"] < -65.0

def test_64qam_ofdm_dpd_and_iq_linearization():
    res = run_calibration_benchmark(rms_drive=0.44, seed=2026)
    assert res["evm_dpd_linearized_pct"] < 1.5 and res["nmse_dpd_db"] < -34.0 and res["aclr_improvement_db"] > 5.0

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "dpd_bench", "--self-test"], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout)["evm_dpd_linearized_pct"] < 1.5
