import contextlib
import io
import json
import types
import unittest


class DashboardProbeTests(unittest.TestCase):
    def test_instrumentation_passes_results_through_and_emits_scores(self):
        from dashboard import probe
        calls = []
        module = types.SimpleNamespace(
            run_sequence=lambda *args: calls.append(args) or {"run": len(calls)},
            scores=lambda run, sigma, batch: {"sequence_llr": 1.5, "sequence_projection": .2,
                                              "max_llr": .3, "last_llr": .4, "run": run})
        probe.instrument(module, "scores", probe.holdout_fields)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run = module.run_sequence(None, None, None, None, None, 7, {}, 4.0, 1, 0.5)
            result = module.scores(run, 4.0, 8)
        self.assertEqual(run, {"run": 1})
        self.assertEqual(result["run"], run)
        event = json.loads(out.getvalue().removeprefix(probe.TAG))
        self.assertEqual((event["candidate"], event["label"], event["sigma"]), (7, 1, 4.0))
        self.assertEqual(event["sequence_llr"], 1.5)

    def test_trajectory_totals_match_experiment_loops(self):
        from dashboard.server import default_config, total_trajectories
        self.assertEqual(total_trajectories("holdout", default_config("holdout")), 576)
        self.assertEqual(total_trajectories("q_sensitivity", default_config("q_sensitivity")), 480)


if __name__ == "__main__":
    unittest.main()
