"""Prequential, recorded-EEG recalibration experiment; never a live BCI claim."""
import lab  # Configure all storage before importing the EEG stack.
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_004
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits

PROTOCOL = {
    "version": 1, "dataset": "BNCI2014_004 / BCI Competition IV 2b",
    "development_subjects": [1, 2, 3], "evaluation_subjects": [4, 5, 6, 7, 8, 9],
    "channels": ["C3", "Cz", "C4"], "band_hz": [8, 30], "butterworth_order": 4,
    "filter": "causal scipy.signal.sosfilt, zero state at each MOABB raw run",
    "epoch_seconds_after_cue": [0.5, 3.5], "prefix_trials": 40,
    "source": "all strictly earlier sessions of the same participant; no target labels from other policies",
    "targets": "sessions 2 through 5 in chronological order; reset learner and budget each session",
    "alignment": "each source session separately; target reference fixed to first 40 unlabelled trials",
    "decoder": "three aligned log-variance features, LDA(lsqr, shrinkage=auto)",
    "budget_cap": 16, "query_spacing": "at most one label in each of 16 consecutive test blocks",
    "drift_window": 8, "drift_threshold_candidates": [0.5, 1.0, 2.0],
    "confidence_threshold_candidates": [0.60, 0.75], "random_seeds": [17, 43, 91],
    "selection": "max mean development-participant balanced accuracy minus 0.1 * labels/test_trials; ties use fewer labels then earlier candidate",
    "primary_outcome": "balanced accuracy, equal session then participant weighting",
    "secondary_outcome": "ROC-AUC and actual labels requested; random seeds averaged within session",
    "label_oracle": "known instructed labels hidden until after prediction and query decision; all test trials scored",
    "artifacts": "retain all valid windows, no additional artifact rejection; no EOG features",
    "scope": "offline replay with causal added software filter, not a live or clinical validation",
}
POLICIES = ["No queries", "Periodic", "Random", "Confidence", "Drift + confidence"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cache_file(subject):
    return lab.CACHE / f"create_2b_subject_{int(subject):02d}_causal_v1.npz"


def causal_filter(signal, sfreq):
    """Each output sample depends only on present and earlier input samples."""
    sos = butter(PROTOCOL["butterworth_order"], PROTOCOL["band_hz"], btype="bandpass", fs=sfreq, output="sos")
    return sosfilt(sos, signal, axis=-1)


def load_subject(subject):
    file = cache_file(subject)
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            return {key: z[key].copy() for key in z.files}
    dataset = BNCI2014_004()
    recordings = dataset.get_data(subjects=[int(subject)])[int(subject)]
    chunks, labels, sessions, runs, samples = [], [], [], [], []
    audit = []
    for session, session_runs in sorted(recordings.items()):
        for run, raw in sorted(session_runs.items()):
            sfreq = float(raw.info["sfreq"])
            if sfreq != 250:
                raise ValueError(f"Unexpected sampling rate {sfreq}")
            # get_data() has already moved class annotations to cue onset using
            # dataset.interval. Adding that 3-second offset a second time is wrong.
            events, _ = mne.events_from_annotations(raw, event_id=dataset.event_id, verbose=False)
            signal = raw.get_data(picks=PROTOCOL["channels"]) * 1e6
            filtered = causal_filter(signal, sfreq)
            count = 0
            for event, _, code in events:
                start = int(event - raw.first_samp + round(0.5 * sfreq))
                stop = int(event - raw.first_samp + round(3.5 * sfreq)) + 1
                if start < 0 or stop > filtered.shape[-1]:
                    raise ValueError("Incomplete trial; inspect event mapping before evaluation.")
                epoch = filtered[:, start:stop].copy()
                epoch -= epoch.mean(axis=-1, keepdims=True)
                if not np.isfinite(epoch).all():
                    raise ValueError("Non-finite EEG; inspect recording before evaluation.")
                chunks.append(epoch)
                labels.append(int(code == dataset.event_id["right_hand"]))
                sessions.append(session)
                runs.append(run)
                samples.append(int(event))
                count += 1
            audit.append(dict(session=session, run=run, trials=count, channels=PROTOCOL["channels"], sfreq=sfreq))
    data = dict(X=np.asarray(chunks), y=np.asarray(labels, dtype=int),
                session=np.asarray(sessions, dtype=str), run=np.asarray(runs, dtype=str),
                event_sample=np.asarray(samples), channels=np.asarray(PROTOCOL["channels"], dtype=str))
    if len(np.unique(data["session"])) != 5 or data["X"].shape[1:] != (3, 751):
        raise ValueError("Expected five sessions and three channels × 751 samples.")
    np.savez_compressed(file, **data)
    lab.save_json(file.with_suffix(".json"), {"subject": int(subject), "raw_run_audit": audit,
        "preprocessing": PROTOCOL, "cue_mapping": "MOABB class annotations already include interval[0] offset",
        "cache_sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    return data


def features(X):
    return np.log(np.maximum(np.var(X, axis=-1, ddof=1), 1e-12))


def shift_score(X):
    """Distance of recent aligned covariance from the prefix's identity reference."""
    eigenvalues = np.linalg.eigvalsh(lab.mean_covariance(X))
    return float(np.linalg.norm(np.log(np.maximum(eigenvalues, 1e-10))))


def prepare_session(data, target_session):
    names = sorted(np.unique(data["session"]))
    position = names.index(target_session)
    if position == 0:
        raise ValueError("The first session is source only.")
    source_indices, source_X = [], []
    for session in names[:position]:
        index = np.flatnonzero(data["session"] == session)
        source_indices.extend(index.tolist())
        source_X.append(lab.apply_alignment(data["X"][index], lab.alignment_matrix(data["X"][index])))
    target = np.flatnonzero(data["session"] == target_session)
    prefix, test = target[:PROTOCOL["prefix_trials"]], target[PROTOCOL["prefix_trials"]:]
    assert not set(source_indices) & set(target)
    assert not set(prefix) & set(test)
    target_A = lab.alignment_matrix(data["X"][prefix])
    aligned_prefix = lab.apply_alignment(data["X"][prefix], target_A)
    aligned_test = lab.apply_alignment(data["X"][test], target_A)
    return dict(source_F=features(np.concatenate(source_X)), source_y=data["y"][source_indices],
                test_F=features(aligned_test), test_y=data["y"][test], prefix_X=aligned_prefix,
                test_X=aligned_test, source_indices=source_indices, prefix_indices=prefix.tolist(),
                test_indices=test.tolist(), target_session=target_session)


def simulate(session, policy, confidence=0.75, drift=1.0, seed=17):
    """Predict, choose whether to ask, reveal if asked, then refit for later trials."""
    train_F, train_y = session["source_F"].copy(), session["source_y"].copy()
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(train_F, train_y)
    n = len(session["test_F"])
    blocks = np.array_split(np.arange(n), PROTOCOL["budget_cap"])
    block_id = {int(t): b for b, block in enumerate(blocks) for t in block}
    periodic = {int(block[-1]) for block in blocks if len(block)}
    rng = np.random.default_rng(seed)
    random_queries = {int(rng.choice(block)) for block in blocks if len(block)}
    used_blocks = set()
    records = []
    recent = list(session["prefix_X"][-PROTOCOL["drift_window"]:])
    queried = 0
    for t, feature in enumerate(session["test_F"]):
        start = time.perf_counter()
        probability = float(model.predict_proba(feature[None])[0, 1])
        prediction = int(probability >= 0.5)
        confidence_value = max(probability, 1 - probability)
        recent.append(session["test_X"][t])
        recent = recent[-PROTOCOL["drift_window"]:]
        distance = shift_score(np.asarray(recent))
        block = block_id[t]
        eligible = block not in used_blocks and queried < PROTOCOL["budget_cap"]
        trigger = {
            "No queries": False, "Periodic": t in periodic, "Random": t in random_queries,
            "Confidence": confidence_value < confidence,
            "Drift + confidence": distance > drift and confidence_value < confidence,
        }[policy]
        query = bool(eligible and trigger)
        # Ground truth is accessed only after prediction AND query decision.
        truth = int(session["test_y"][t])
        records.append(dict(trial=t + 1, data_index=session["test_indices"][t],
            predicted_class=prediction, right_hand_probability=probability,
            confidence=confidence_value, covariance_shift=distance, query=query,
            labels_before=queried, block=block + 1, instructed_class=truth,
            correct=prediction == truth, prediction_ms=(time.perf_counter() - start) * 1000))
        if query:
            used_blocks.add(block)
            queried += 1
            train_F = np.concatenate([train_F, feature[None]])
            train_y = np.append(train_y, truth)
            model.fit(train_F, train_y)
    table = pd.DataFrame(records)
    score = dict(policy=policy, seed=seed, test_trials=n, labels_requested=queried,
                 query_fraction=queried / n, confidence_threshold=confidence, drift_threshold=drift,
                 **lab.metrics(table.instructed_class, table.predicted_class, table.right_hand_probability))
    return score, table


def predeclare():
    folder = lab.ROOT / "protocols"
    folder.mkdir(exist_ok=True)
    path = folder / "create-v1.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["protocol"] != PROTOCOL:
            raise ValueError("Protocol changed: create a new version instead of silently overwriting.")
    else:
        lab.save_json(path, {"declared_utc": datetime.now(timezone.utc).isoformat(),
                             "protocol_sha256": digest(PROTOCOL), "protocol": PROTOCOL})
    return path


def run_development(progress=print):
    predeclare()
    frozen = lab.ROOT / "protocols" / "create-v1-frozen.json"
    if frozen.exists():
        raise ValueError("Settings already frozen. Use saved results, or explicitly create a new exploratory version.")
    out, manifest = lab.new_run("create-development", [1, 2, 3], {"protocol": PROTOCOL,
        "preprocessing": "causal 8–30Hz, cue+0.5–3.5s, three EEG channels",
        "create_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    candidates = [("Confidence", c, 1.0) for c in PROTOCOL["confidence_threshold_candidates"]]
    candidates += [("Drift + confidence", c, d) for c in PROTOCOL["confidence_threshold_candidates"]
                   for d in PROTOCOL["drift_threshold_candidates"]]
    rows = []
    try:
        with threadpool_limits(limits=2):
            for subject in [1, 2, 3]:
                progress(f"Development participant {subject}: causal EEG replay")
                data = load_subject(subject)
                for target in sorted(np.unique(data["session"]))[1:]:
                    session = prepare_session(data, target)
                    for policy, c, d in candidates:
                        score, _ = simulate(session, policy, c, d)
                        rows.append(dict(subject=subject, session=target, **score))
                pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        out, table = lab.finish_run(out, manifest, rows)
        means = table.groupby(["policy", "confidence_threshold", "drift_threshold", "subject"])[["balanced_accuracy", "query_fraction", "labels_requested"]].mean()
        means = means.groupby(level=[0, 1, 2]).mean().reset_index()
        means["selection_utility"] = means.balanced_accuracy - 0.1 * means.query_fraction
        means.to_csv(out / "candidate_summary.csv", index=False)
        selected = {}
        for policy in ["Confidence", "Drift + confidence"]:
            best = means[means.policy == policy].sort_values(["selection_utility", "labels_requested"], ascending=[False, True], kind="stable").iloc[0]
            selected[policy] = dict(confidence=float(best.confidence_threshold), drift=float(best.drift_threshold))
        lab.save_json(frozen, {"frozen_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": digest(PROTOCOL), "create_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "development_run": str(out), "selected": selected,
            "statement": "Frozen before any evaluation-participant scores were computed; internal split, not external preregistration."})
        return out, table
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        lab.save_json(out / "manifest.json", manifest)
        raise


def run_evaluation(progress=print):
    frozen_file = lab.ROOT / "protocols" / "create-v1-frozen.json"
    frozen = json.loads(frozen_file.read_text())
    if frozen["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("Frozen protocol mismatch.")
    if frozen["create_code_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Code changed after freeze. Preserve the original and declare a new version.")
    out, manifest = lab.new_run("create-evaluation", [4, 5, 6, 7, 8, 9], {
        "preprocessing": "causal 8–30Hz, cue+0.5–3.5s, three EEG channels",
        "protocol": PROTOCOL, "frozen": frozen, "create_code_sha256": frozen["create_code_sha256"],
        "frozen_file_sha256": hashlib.sha256(frozen_file.read_bytes()).hexdigest()})
    rows = []
    try:
        with threadpool_limits(limits=2):
            for subject in PROTOCOL["evaluation_subjects"]:
                progress(f"Held-out participant {subject}: evaluating frozen query policies")
                data = load_subject(subject)
                for target in sorted(np.unique(data["session"]))[1:]:
                    session = prepare_session(data, target)
                    folder = out / f"subject_{subject:02d}" / target
                    folder.mkdir(parents=True)
                    lab.save_json(folder / "split_audit.json", {k: session[k] for k in
                        ["source_indices", "prefix_indices", "test_indices", "target_session"]})
                    for policy in POLICIES:
                        setting = frozen["selected"].get(policy, dict(confidence=0.75, drift=1.0))
                        seeds = PROTOCOL["random_seeds"] if policy == "Random" else [17]
                        for seed in seeds:
                            score, predictions = simulate(session, policy, seed=seed, **setting)
                            slug = policy.lower().replace(" + ", "_").replace(" ", "_")
                            predictions.to_csv(folder / f"{slug}_{seed}.csv", index=False)
                            rows.append(dict(subject=subject, session=target, **score))
                pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        out, table = lab.finish_run(out, manifest, rows)
        session_mean = table.groupby(["subject", "session", "policy"])[["balanced_accuracy", "roc_auc", "labels_requested", "query_fraction"]].mean()
        participant_mean = session_mean.groupby(level=[0, 2]).mean().reset_index()
        participant_mean.to_csv(out / "participant_summary.csv", index=False)
        participant_mean.groupby("policy").mean(numeric_only=True).drop(columns="subject").to_csv(out / "policy_summary.csv")
        return out, table
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        lab.save_json(out / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "develop", "evaluate", "predeclare"])
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    args = parser.parse_args()
    if args.mode == "prepare":
        for subject in args.subjects:
            print(f"Preparing causal dataset 2b: participant {subject}", flush=True)
            data = load_subject(subject)
            print(data["X"].shape, np.unique(data["session"], return_counts=True), flush=True)
    elif args.mode == "predeclare":
        print(predeclare())
    else:
        function = run_development if args.mode == "develop" else run_evaluation
        folder, scores = function(progress=lambda message: print(message, flush=True))
        print(scores.groupby("policy")[["balanced_accuracy", "labels_requested"]].mean().to_string())
        print("Saved:", folder)
