from __future__ import annotations
import argparse, json
from dpd_bench.pipeline import run_calibration_benchmark

def main() -> int:
    ap = argparse.ArgumentParser(description="RF PA Memory-Polynomial DPD & I/Q Imbalance Calibration Bench CLI")
    ap.add_argument("--drive", type=float, default=0.44)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    res = run_calibration_benchmark(rms_drive=args.drive)
    print(json.dumps({k: v for k, v in res.items() if not hasattr(v, "shape")}, indent=2))
    return 0 if (res["evm_dpd_linearized_pct"] < 1.5 and res["aclr_improvement_db"] > 5.0) else 1

if __name__ == "__main__":
    raise SystemExit(main())
