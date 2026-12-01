"""One convention check: one shared core, and the same parameter values everywhere.

1. The shared core files (config, channel, pilots, estimators, metrics) exist ONLY in code/Part2_Spatial_Correlation_MIMO/main_work.
   A second copy anywhere else in code/ could be edited separately and silently change results.
2. Member 1's standalone package keeps its own parameter values (siso_ofdm.CFG and SEED); they must equal
   code/Part2_Spatial_Correlation_MIMO/main_work/config.py, otherwise the members' results would no longer be comparable.

Exits with 1 if anything differs. Changes nothing.   Run:  python commands/check_shared_copies.py
"""
import importlib.util
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1] / "code"
SHARED = ["config.py", "channel.py", "pilots.py", "estimators.py", "metrics.py"]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ok = True
print("1. Shared core files outside code/Part2_Spatial_Correlation_MIMO/main_work:")
copies = [p for p in CODE.rglob("*.py") if p.name in SHARED and p.parent != CODE / "Part2_Spatial_Correlation_MIMO" / "main_work"
          and "__pycache__" not in p.parts]
for p in copies:
    print("   EXTRA COPY:", p.relative_to(CODE))
ok &= not copies
print("   none" if not copies else "   -> delete the copies and import from code/Part2_Spatial_Correlation_MIMO/main_work")

print("2. Member 1's parameter values vs code/Part2_Spatial_Correlation_MIMO/main_work/config.py:")
shared = load("shared_config", CODE / "Part2_Spatial_Correlation_MIMO" / "main_work" / "config.py")
m1 = load("siso_ofdm", CODE / "Part1_Frequency_Correlation_SISO" / "siso_ofdm.py")
for key in ["K", "L", "Ts", "tau", "D", "pilot_value", "snr_db", "n_seeds", "n_test", "train_sizes"]:
    same = abs(complex(m1.CFG[key]) - complex(shared.CFG[key])) < 1e-15 if not isinstance(shared.CFG[key], list) \
        else list(m1.CFG[key]) == list(shared.CFG[key])
    ok &= same
    print(f"   {'same' if same else 'DIFFERS':8s} {key}: {m1.CFG[key]!r} vs {shared.CFG[key]!r}")
for m1_key, shared_name in [("test", "SEED_TEST"), ("train", "SEED_TRAIN"), ("noise", "SEED_NOISE"),
                            ("train_noise", "SEED_TRAIN_NOISE")]:
    same = m1.SEED[m1_key] == getattr(shared, shared_name)
    ok &= same
    print(f"   {'same' if same else 'DIFFERS':8s} seed {m1_key}: {m1.SEED[m1_key]} vs {getattr(shared, shared_name)}")

print("\nONE CONVENTION: OK" if ok else "\nDIFFERENCES FOUND: fix before submitting")
sys.exit(0 if ok else 1)
