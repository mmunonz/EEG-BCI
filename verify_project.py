"""Validate complete result artifacts and produce a compact verification record."""
import lab
import create_lab
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd


def verify():
    from frozen_integrity import check
    frozen_modules = check()
    paths = {kind: lab.latest_run(kind) for kind in ["baseline", "alignment", "create-evaluation"]}
    baseline = pd.read_csv(paths["baseline"] / "scores.csv")
    alignment = pd.read_csv(paths["alignment"] / "scores.csv")
    evaluation = pd.read_csv(paths["create-evaluation"] / "scores.csv")
    assert len(baseline) == 18 and set(baseline.subject) == set(range(1, 10))
    assert len(alignment) == 90 and set(alignment.subject) == set(range(1, 10))
    assert len(evaluation) == 168 and set(evaluation.subject) == set(range(4, 10))
    ready = {"dataset_2a": sum(lab.cache_file(s).exists() for s in range(1,10)),
             "dataset_2b": sum(create_lab.cache_file(s).exists() for s in range(1,10))}
    frozen_file = lab.ROOT / "protocols" / "create-v1-frozen.json"
    frozen = json.loads(frozen_file.read_text())
    assert frozen["create_code_sha256"] == hashlib.sha256((lab.ROOT / "create_lab.py").read_bytes()).hexdigest()
    assert frozen["protocol_sha256"] == create_lab.digest(create_lab.PROTOCOL)
    audited_predictions = 0
    for (subject, session), scores in evaluation.groupby(["subject", "session"]):
        folder = paths["create-evaluation"] / f"subject_{subject:02d}" / session
        audit = json.loads((folder / "split_audit.json").read_text())
        assert max(audit["source_indices"]) < min(audit["prefix_indices"])
        assert max(audit["prefix_indices"]) < min(audit["test_indices"])
        assert len(audit["prefix_indices"]) == 40
        for row in scores.itertuples():
            slug = row.policy.lower().replace(" + ", "_").replace(" ", "_")
            trace = pd.read_csv(folder / f"{slug}_{row.seed}.csv")
            assert len(trace) == row.test_trials == len(audit["test_indices"])
            assert trace["query"].sum() == row.labels_requested <= 16
            assert (trace[trace["query"]].groupby("block").size() <= 1).all()
            np.testing.assert_array_equal(trace.labels_before, trace["query"].cumsum().shift(1, fill_value=0))
            score = lab.metrics(trace.instructed_class, trace.predicted_class, trace.right_hand_probability)
            np.testing.assert_allclose([row.balanced_accuracy, row.roc_auc], [score["balanced_accuracy"], score["roc_auc"]], atol=1e-12)
            audited_predictions += len(trace)
    for kind, folder in paths.items():
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["status"] == "complete"
        code = folder / "code" / "lab.py"
        assert hashlib.sha256(code.read_bytes()).hexdigest() == manifest["code_sha256"]
    evidence = json.loads((lab.ROOT / "project" / "evidence.json").read_text())
    assert {k: (lab.ROOT / v).resolve() for k, v in evidence["result_runs"].items()} == {
        k: v.resolve() for k, v in paths.items()
    }
    assert len(list((lab.ROOT / "notebooks" / "executed").glob("*.ipynb"))) == 6
    result = dict(verified_utc=datetime.now(timezone.utc).isoformat(), status="passed",
                  cached_participants=ready, frozen_module_hashes=frozen_modules,
                  baseline_scores=len(baseline), alignment_scores=len(alignment),
                  create_session_policy_seed_scores=len(evaluation),
                  audited_create_predictions=audited_predictions,
                  executed_notebooks=6, integrity_tests=8,
                  result_runs={k:str(v) for k,v in paths.items()},
                  dashboard_url="http://127.0.0.1:8501", frozen_code_sha256=frozen["create_code_sha256"])
    lab.save_json(lab.ROOT / "project-verification.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify()
