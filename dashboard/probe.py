"""Run an experiment module unchanged, emitting per-trajectory scores for the dashboard.

Usage: python -u dashboard/probe.py holdout|q_sensitivity <module args...>

Only wraps functions the module already calls (run_sequence and its scoring
function) to observe their arguments and return values. Results, seeds and
outputs are identical to running the module directly.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaussproof import canary_holdout, canary_q_sensitivity  # noqa: E402

TAG = "@@GP "


def emit(**event):
    print(TAG + json.dumps(event), flush=True)


def instrument(module, score_name, describe):
    last = {}
    run_sequence, score = module.run_sequence, getattr(module, score_name)

    def wrapped_run(*args, **kwargs):
        # run_sequence(initial, x, labels, population, background, canary, cfg, sigma, seed, probability)
        last.update(candidate=int(args[5]), label=int(args[9] > 0))
        return run_sequence(*args, **kwargs)

    def wrapped_score(*args, **kwargs):
        result = score(*args, **kwargs)
        emit(type="trajectory", **last, **describe(args, result))
        return result

    module.run_sequence, module.__dict__[score_name] = wrapped_run, wrapped_score


def holdout_fields(args, result):
    # scores(run, sigma, batch_size)
    keys = ["sequence_llr", "sequence_projection", "max_llr", "last_llr"]
    return dict(sigma=float(args[1]), **{k: float(result[k]) for k in keys})


def q_fields(args, result):
    # prefix_scores(run, sigma, clip, batch_size, probability, lengths)
    return dict(q=float(args[4]), prefixes=[
        {k: float(v) for k, v in row.items()} for row in result])


if __name__ == "__main__":
    kind, sys.argv = sys.argv[1], [sys.argv[0]] + sys.argv[2:]
    module = {"holdout": canary_holdout, "q_sensitivity": canary_q_sensitivity}[kind]
    if kind == "holdout":
        instrument(module, "scores", holdout_fields)
    else:
        instrument(module, "prefix_scores", q_fields)
    emit(type="start")
    module.main()
    emit(type="done")
