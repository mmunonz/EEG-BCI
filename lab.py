"""Recorded-EEG experiments. All model fitting is confined to declared data."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
for key, value in {
    "MNE_DATA": ROOT / "data",
    "MNE_DATASETS_BNCI_PATH": ROOT / "data",
    "MOABB_RESULTS": ROOT / "results" / "official_cache",
    "MPLCONFIGDIR": ROOT / ".config" / "matplotlib",
    "JUPYTER_CONFIG_DIR": ROOT / ".config" / "jupyter",
    "JUPYTER_DATA_DIR": ROOT / ".config" / "jupyter-data",
    "JUPYTER_RUNTIME_DIR": ROOT / ".config" / "jupyter-runtime",
}.items():
    os.environ[key] = str(value)
    Path(value).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import platform
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import moabb
import numpy as np
import pandas as pd
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery

mne.set_log_level("ERROR")
moabb.set_log_level("error")
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
for directory in (CACHE, RESULTS):
    directory.mkdir(exist_ok=True)

PROFILES = {
    "build": dict(fmin=8.0, fmax=30.0, tmin=0.5, tmax=3.5),
    "iterate": dict(fmin=8.0, fmax=30.0, tmin=0.5, tmax=3.5),
}
CLASS_NAMES = ["left_hand", "right_hand"]


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in
                         ("moabb", "mne", "numpy", "scipy", "pandas", "scikit-learn", "pyriemann")}}


def cache_file(subject):
    return CACHE / f"subject_{int(subject):02d}_8-30Hz_0.5-3.5s.npz"


def load_subject(subject, profile="build"):
    """Return chronological left/right trials, in microvolts, and their metadata."""
    subject = int(subject)
    if subject not in range(1, 10):
        raise ValueError("Choose a participant from 1 to 9.")
    file = cache_file(subject)
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            return {key: z[key].copy() for key in z.files}
    paradigm = LeftRightImagery(**PROFILES[profile])
    dataset = BNCI2014_001()
    epochs, labels, metadata = paradigm.get_data(dataset, subjects=[subject], return_epochs=True)
    X = epochs.get_data(copy=True) * 1e6
    # Mean-centering is per trial, uses no other trials, and is shared by all methods.
    X -= X.mean(axis=-1, keepdims=True)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite EEG values: inspect the downloaded recordings.")
    labels = np.asarray(labels, dtype=str)
    if set(labels) != set(CLASS_NAMES):
        raise ValueError(f"Unexpected task labels: {set(labels)}")
    data = dict(X=X, y=(labels == "right_hand").astype(np.int64),
                labels=labels, session=np.asarray(metadata.session, dtype=str),
                run=np.asarray(metadata.run, dtype=str),
                channels=np.asarray(epochs.ch_names, dtype=str), times=epochs.times.copy(),
                sfreq=np.asarray(epochs.info["sfreq"]),
                event_sample=epochs.events[:, 0].copy())
    if X.shape[1] != 22 or len(np.unique(data["session"])) != 2:
        raise ValueError("Expected 22 EEG channels and two recording sessions.")
    np.savez_compressed(file, **data)
    save_json(file.with_suffix(".json"), {
        "subject": subject, "shape": X.shape, "units": "microvolts",
        "preprocessing": PROFILES[profile], "classes": CLASS_NAMES,
        "artifact_policy": "MOABB dataset default: retain trials; no extra artifact rejection",
        "sessions": np.unique(data["session"]).tolist(),
        "library_environment": environment(),
    })
    return data


def split_days(data):
    sessions = sorted(np.unique(data["session"]))
    # MOABB prefixes session identifiers in chronological order; expected 0train / 1test.
    if not (sessions[0].startswith("0") and sessions[1].startswith("1")):
        raise ValueError(f"Verify chronological session mapping before proceeding: {sessions}")
    source = np.flatnonzero(data["session"] == sessions[0])
    target = np.flatnonzero(data["session"] == sessions[1])
    assert not set(source) & set(target)
    return source, target, sessions


def pipelines():
    return {
        "CSP + LDA": make_pipeline(CSP(n_components=8), LinearDiscriminantAnalysis()),
        "Covariance + tangent space + LR": make_pipeline(
            Covariances(), TangentSpace(tsupdate=False),
            LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)),
    }


def metrics(y, prediction, probability):
    return {"roc_auc": float(roc_auc_score(y, probability)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction))}


def new_run(kind, subjects, extra=None):
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out = RESULTS / kind / name
    out.mkdir(parents=True)
    manifest = dict(kind=kind, subjects=list(subjects), status="running",
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    preprocessing=PROFILES["build"], environment=environment(),
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    seed=42, artifact_policy="retain all trials returned by MOABB; no extra rejection")
    manifest.update(extra or {})
    # Preserve the actual experiment code alongside each new run, not just a hash.
    code = out / "code"
    code.mkdir()
    for name in ["lab.py", "create_lab.py", "requirements-lock.txt"]:
        source_file = ROOT / name
        if source_file.exists():
            (code / name).write_bytes(source_file.read_bytes())
    save_json(out / "manifest.json", manifest)
    return out, manifest


def finish_run(out, manifest, rows):
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.csv", index=False)
    manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    save_json(out / "manifest.json", manifest)
    save_json(out.parent / "latest.json", {"path": str(out)})
    return out, table


def diagnostic_plots(data, source, out):
    channels = data["channels"].tolist()
    chosen = [channels.index(c) for c in ["C3", "Cz", "C4"] if c in channels] or [0, 1, 2]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    for offset, channel in enumerate(chosen):
        signal = data["X"][source[0], channel]
        axes[0].plot(data["times"], signal + offset * 25, label=channels[channel])
        f, p = welch(data["X"][source, channel], fs=float(data["sfreq"]), nperseg=250, axis=-1)
        axes[1].semilogy(f, p.mean(axis=0), label=channels[channel])
    axes[0].set(xlabel="Seconds after imagery cue", ylabel="µV, offset for visibility",
                title="An actual recorded trial (8–30 Hz filtered)")
    axes[1].set(xlim=(0, 45), xlabel="Frequency (Hz)", ylabel="Power (µV²/Hz)",
                title="First-day mean power spectrum after filtering")
    for ax in axes:
        ax.legend()
    fig.savefig(out / "eeg_and_spectrum.png", dpi=160)
    plt.close(fig)


def run_baseline(subjects=(1, 2), progress=lambda message: None):
    subjects = list(subjects)
    out, manifest = new_run("baseline", subjects, {
        "purpose": "Forward-day extension of the official MOABB workflow; not an exact reproduction",
        "split": "earlier session trains; later session tests; no target adaptation",
        "differences_from_official": "8–30 Hz, 0.5–3.5 s; per-trial centering; forward only; LR max_iter=1000",
    })
    rows = []
    try:
        with threadpool_limits(limits=2):
            for subject in subjects:
                progress(f"Participant {subject}: loading real EEG")
                data = load_subject(subject)
                source, target, sessions = split_days(data)
                folder = out / f"subject_{subject:02d}"
                folder.mkdir()
                diagnostic_plots(data, source, folder)
                save_json(folder / "data_audit.json", {
                    "train_session": sessions[0], "test_session": sessions[1],
                    "train_trials": len(source), "test_trials": len(target),
                    "train_class_counts": np.bincount(data["y"][source], minlength=2).tolist(),
                    "test_class_counts": np.bincount(data["y"][target], minlength=2).tolist(),
                    "channels": data["channels"].tolist(),
                    "all_training_indices": source.tolist(), "all_test_indices": target.tolist(),
                })
                for name, model in pipelines().items():
                    progress(f"Participant {subject}: fitting {name} on day 1")
                    start = time.perf_counter()
                    model.fit(data["X"][source], data["y"][source])
                    probability = model.predict_proba(data["X"][target])[:, 1]
                    prediction = model.predict(data["X"][target])
                    row = dict(subject=subject, pipeline=name, train_session=sessions[0],
                               test_session=sessions[1], train_trials=len(source), test_trials=len(target),
                               seconds=time.perf_counter() - start,
                               **metrics(data["y"][target], prediction, probability))
                    rows.append(row)
                    slug = "csp_lda" if name == "CSP + LDA" else "covariance_lr"
                    pd.DataFrame(dict(trial=np.arange(len(target)), data_index=target,
                                      instructed_task=data["labels"][target], predicted_class=prediction,
                                      predicted_task=np.asarray(CLASS_NAMES)[prediction],
                                      right_hand_probability=probability)).to_csv(folder / f"{slug}_predictions.csv", index=False)
                    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
                    ConfusionMatrixDisplay(confusion_matrix(data["y"][target], prediction),
                                           display_labels=["Left", "Right"]).plot(ax=ax, colorbar=False)
                    ax.set_title(f"Participant {subject} · {name}\nDay 1 → day 2")
                    fig.savefig(folder / f"{slug}_confusion.png", dpi=150)
                    plt.close(fig)
                    if slug == "csp_lda":
                        # These are spatial patterns, not the learned spatial filter weights.
                        info = mne.create_info(data["channels"].tolist(), float(data["sfreq"]), "eeg")
                        info.set_montage("standard_1020", on_missing="warn")
                        fig = model[0].plot_patterns(info, components=list(range(4)), show=False)
                        fig.savefig(folder / "csp_patterns.png", dpi=150, bbox_inches="tight")
                        plt.close(fig)
                pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        return finish_run(out, manifest, rows)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        save_json(out / "manifest.json", manifest)
        raise


def mean_covariance(X):
    centered = X - X.mean(axis=-1, keepdims=True)
    return np.einsum("nct,ndt->cd", centered, centered) / (len(X) * (X.shape[-1] - 1))


def alignment_matrix(X):
    reference = mean_covariance(X)
    eigenvalues, eigenvectors = np.linalg.eigh(reference)
    # Relative floor handles nearly singular references without changing scale arbitrarily.
    floor = max(float(eigenvalues.max()) * 1e-10, np.finfo(float).tiny)
    return (eigenvectors * np.maximum(eigenvalues, floor) ** -0.5) @ eigenvectors.T


def apply_alignment(X, matrix):
    return np.einsum("cd,ndt->nct", matrix, X)


def run_alignment(subjects=(1,), progress=lambda message: None):
    subjects = list(subjects)
    budgets = [0, 4, 8, 16, 32]
    out, manifest = new_run("alignment", subjects, {
        "status_note": "Exploratory offline adaptation; not live closed-loop validation",
        "prefix_trials": 40, "target_label_budgets": budgets,
        "split": "first 40 target left/right trials are prefix; all later trials are fixed test set",
        "alignment": "source reference: source only; target reference: unlabelled prefix only",
        "numerical_policy": "eigenvalue floor at 1e-10 of maximum eigenvalue",
        "model_selection": "fixed settings, no hyperparameter search on target/test trials",
    })
    rows = []
    try:
        with threadpool_limits(limits=2):
            for subject in subjects:
                progress(f"Participant {subject}: preparing prefix-only adaptation")
                data = load_subject(subject, "iterate")
                source, target, sessions = split_days(data)
                prefix, test = target[:40], target[40:]
                if len(test) < 20:
                    raise ValueError("Too few future trials after the adaptation prefix.")
                source_X, prefix_X, test_X = (data["X"][i] for i in (source, prefix, test))
                source_A, target_A = alignment_matrix(source_X), alignment_matrix(prefix_X)
                aligned_source = apply_alignment(source_X, source_A)
                aligned_prefix = apply_alignment(prefix_X, target_A)
                aligned_test = apply_alignment(test_X, target_A)
                audit = {"source_indices": source.tolist(), "prefix_indices": prefix.tolist(),
                         "test_indices": test.tolist(), "target_reference_indices": prefix.tolist(),
                         "source_alignment_max_identity_error": float(np.max(np.abs(mean_covariance(aligned_source) - np.eye(22)))),
                         "target_alignment_max_identity_error": float(np.max(np.abs(mean_covariance(aligned_prefix) - np.eye(22)))),
                         "label_indices": {str(b): prefix[:b].tolist() for b in budgets}}
                assert not set(prefix) & set(test) and not set(source) & set(test)
                save_json(out / f"subject_{subject:02d}_split_audit.json", audit)
                for budget in budgets:
                    for aligned in (False, True):
                        progress(f"Participant {subject}: {budget} target labels · {'EA' if aligned else 'unaligned'}")
                        sx, px, tx = (aligned_source, aligned_prefix, aligned_test) if aligned else (source_X, prefix_X, test_X)
                        training_X = np.concatenate([sx, px[:budget]])
                        training_y = np.concatenate([data["y"][source], data["y"][prefix[:budget]]])
                        model = pipelines()["CSP + LDA"]
                        model.fit(training_X, training_y)
                        prediction = model.predict(tx)
                        probability = model.predict_proba(tx)[:, 1]
                        rows.append(dict(subject=subject, method="EA + CSP + LDA" if aligned else "CSP + LDA",
                                         target_labels=budget, unlabelled_prefix=40, test_trials=len(test),
                                         **metrics(data["y"][test], prediction, probability)))
                pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        return finish_run(out, manifest, rows)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        save_json(out / "manifest.json", manifest)
        raise


def latest_run(kind):
    pointer = RESULTS / kind / "latest.json"
    return Path(json.loads(pointer.read_text())["path"]) if pointer.exists() else None


def prepare(subjects):
    for subject in subjects:
        print(f"Preparing participant {subject}/9", flush=True)
        data = load_subject(subject)
        print(f"  Ready: {data['X'].shape}, sessions {np.unique(data['session'])}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "baseline", "alignment"])
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.subjects)
    else:
        function = run_baseline if args.mode == "baseline" else run_alignment
        directory, scores = function(args.subjects, progress=lambda s: print(s, flush=True))
        print(scores.to_string(index=False))
        print(f"Saved to: {directory}")
