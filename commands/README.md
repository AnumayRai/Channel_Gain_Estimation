# Commands

Double-click a `.bat` file (Windows) or run it from a terminal; each changes to the right folder itself.
Add `--no-pause` to skip the final "press any key".

| Script | What it does |
|---|---|
| `run_tests.bat` | runs the unit tests of all three member folders, then the convention check |
| `run_main_experiments.bat` | re-runs every experiment of all three members; plots and data go to each `results/` folder |
| `run_paper_reproductions.bat` | re-runs the paper reproductions in `papers/paper_reproduction/` |
| `check_shared_copies.py` | convention check: the shared core exists only once, and every member uses the same parameter values |

All runs use fixed seeds, so results are identical every time.
