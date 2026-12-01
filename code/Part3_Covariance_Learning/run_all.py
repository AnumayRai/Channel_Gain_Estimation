"""Run everything for Member 3: unit tests, the three experiments, the independent checks and the cross-check.

Run from member3/:  python run_all.py        (also writes results/run_log.txt)
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [["-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:anyio"],
         ["experiments/exp_learned_nmse_vs_snr.py"],
         ["experiments/exp_training_size.py"],
         ["experiments/exp_mismatch.py"],
         ["verify.py"],
         ["crosscheck.py"]]


def main():
    log, failed = [], []
    for step in STEPS:
        r = subprocess.run([sys.executable, "-B", *step], cwd=HERE, capture_output=True, text=True)
        text = f"\n=============== python {' '.join(step)}\n{r.stdout}{r.stderr}"
        print(text)
        log.append(text)
        if r.returncode:
            failed.append(" ".join(step))
    end = "EVERYTHING PASSED" if not failed else f"FAILED: {failed}"
    print(end)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "run_log.txt").write_text("".join(log) + "\n" + end + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
