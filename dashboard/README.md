# Experiment dashboard

A local web front end for the known-candidate audits. Use it to tune the JSON configs, launch runs, follow progress with elapsed time and ETA, and watch detection AUC update as each trajectory is scored.

```bash
.venv/bin/python dashboard/server.py   # then open http://127.0.0.1:8790
```

- **Holdout calibration** runs `gaussproof.canary_holdout`. **Participation rate q** runs `gaussproof.canary_q_sensitivity` against a completed holdout run, which is used as its source.
- The form fields are the keys of `configs/canary_holdout.json` and `configs/canary_q_sensitivity.json`. Each launch saves the edited config to `runs/dashboard/_configs/<name>.json`. Output goes to `runs/dashboard/<name>`, and the server refuses a name that already exists, so no other run directory is ever written.
- `probe.py` runs the experiment module without changes. It wraps `run_sequence` and the scoring function only to report their arguments and results, so seeds and outputs are the same as a direct run.
- Completed runs anywhere under `runs/` open read-only and show their `summary.csv` results.
- The only dependency is the Python standard library. The server listens on 127.0.0.1 only. Set `PORT` to use a different port.
