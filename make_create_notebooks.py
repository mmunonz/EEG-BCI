"""Add hands-on Create and evidence-review notebooks without altering earlier ones."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
bootstrap = '''from pathlib import Path
import sys
from IPython.display import display
ROOT = next(folder for folder in (Path.cwd(), *Path.cwd().parents) if (folder / "lab.py").is_file())
sys.path.insert(0, str(ROOT))
import lab
import create_lab as create
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
print("Project:", ROOT)'''


def write(name, cells):
    book = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text) for kind,text in cells])
    book.metadata.kernelspec = dict(display_name="BCI Focus Lab", language="python", name="bci-focus")
    nbf.write(book, ROOT / "notebooks" / name)


write("04_Create_recalibration_adviser.ipynb", [
    ("md", "# Create: when should a decoder ask for another label?\n\nUse a development participant to inspect the prototype. The frozen held-out results are separate. This is public recorded EEG, a completed trial window, and a perfect label oracle—not a live BCI or a measurement of human effort.\n\nThe added filter is causal. All policies use the same prefix, features and classifier. Prediction happens before a requested label can affect the model."),
    ("code", bootstrap),
    ("code", '''data = create.load_subject(1)  # Development participant, not a fresh holdout.
print("Trials × channels × samples:", data["X"].shape)
print("Sessions and counts:", np.unique(data["session"], return_counts=True))
session = create.prepare_session(data, "1train")
print("Source / unlabelled prefix / scored trials:", len(session["source_indices"]), len(session["prefix_indices"]), len(session["test_indices"]))'''),
    ("md", "## Compare the frozen policies on this development example\n\nThe settings below were selected before held-out scoring. Do not tune them against participants 4–9 and call the result an untouched evaluation. Random uses three seeds in the full evaluation; this example uses one."),
    ("code", '''import json
frozen = json.loads((ROOT / "protocols" / "create-v1-frozen.json").read_text())
scores, decisions = [], {}
for policy in create.POLICIES:
    settings = frozen["selected"].get(policy, dict(confidence=0.75, drift=1.0))
    score, trace = create.simulate(session, policy, **settings)
    scores.append(score)
    decisions[policy] = trace
pd.DataFrame(scores)[["policy", "balanced_accuracy", "roc_auc", "labels_requested"]]'''),
    ("code", '''trace = decisions["Drift + confidence"]
display(trace[["trial", "predicted_class", "confidence", "covariance_shift", "labels_before", "query", "instructed_class"]].head(20))
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(trace.trial, trace.covariance_shift)
asked = trace[trace["query"]]
ax.scatter(asked.trial, asked.covariance_shift, color="tomato", label="Request after prediction")
ax.axhline(frozen["selected"]["Drift + confidence"]["drift"], linestyle="--", color="gray")
ax.set(xlabel="Scored trial", ylabel="Covariance shift")
ax.legend()
display(fig)
plt.close(fig)'''),
    ("md", "## Try to break the time boundary\n\nThe experiment below changes future EEG features, covariances and labels. Predictions before the intervention must remain identical. This checks information access; it does not establish that a physical headset behaves like these recordings."),
    ("code", '''altered = dict(session)
for key in ["test_X", "test_F", "test_y"]:
    altered[key] = session[key].copy()
altered["test_X"][30:] *= 20
altered["test_F"][30:] += 5
altered["test_y"][30:] = 1 - altered["test_y"][30:]
settings = frozen["selected"]["Drift + confidence"]
_, original = create.simulate(session, "Drift + confidence", **settings)
_, changed = create.simulate(altered, "Drift + confidence", **settings)
np.testing.assert_array_equal(original.right_hand_probability[:30], changed.right_hand_probability[:30])
print("Earlier predictions are unchanged.")'''),
    ("md", "## Explain it yourself\n\n1. Why is the 40-trial prefix not free?\n2. Why does a request affect later predictions rather than the current one?\n3. What does a covariance shift indicate, and what does it fail to establish?\n4. Is periodic querying using the same *actual* number of labels as the trigger?\n5. What happens if labels are delayed or wrong?\n6. All earlier sessions are assumed labelled. How does that limit a claim about long-term calibration effort?\n\nChange the development example to another development participant or target session. Keep the original held-out results and frozen protocol intact."),
])

write("05_Audit_the_complete_project.ipynb", [
    ("md", "# Audit the whole project\n\nRead the saved evidence before repeating experiments. No model settings are selected here. Aggregation uses people as the independent unit; it does not inflate the sample size with trials, sessions or random seeds."),
    ("code", bootstrap),
    ("code", '''paths = {kind: lab.latest_run(kind) for kind in ["baseline", "alignment", "create-evaluation"]}
for kind, path in paths.items():
    print(kind, path)
baseline = pd.read_csv(paths["baseline"] / "scores.csv")
display(baseline.groupby("pipeline")[["balanced_accuracy", "roc_auc"]].mean())
display(baseline[["subject", "pipeline", "balanced_accuracy", "roc_auc"]])'''),
    ("code", '''alignment = pd.read_csv(paths["alignment"] / "scores.csv")
display(alignment.groupby(["target_labels", "method"])[["balanced_accuracy", "roc_auc"]].mean())
paired = alignment.pivot(index=["subject", "target_labels"], columns="method", values="balanced_accuracy")
paired["EA_change"] = paired["EA + CSP + LDA"] - paired["CSP + LDA"]
display(paired)'''),
    ("code", '''people = pd.read_csv(paths["create-evaluation"] / "participant_summary.csv")
display(people.groupby("policy")[["balanced_accuracy", "roc_auc", "labels_requested"]].mean())
display(people.pivot(index="subject", columns="policy", values="balanced_accuracy"))'''),
    ("code", '''import hashlib, json
frozen_path = ROOT / "protocols" / "create-v1-frozen.json"
frozen = json.loads(frozen_path.read_text())
assert frozen["protocol_sha256"] == create.digest(create.PROTOCOL)
assert frozen["create_code_sha256"] == hashlib.sha256((ROOT / "create_lab.py").read_bytes()).hexdigest()
print("Frozen protocol and current experiment-code hashes match.")
print("Frozen settings:", frozen["selected"])
manifest = json.loads((paths["create-evaluation"] / "manifest.json").read_text())
expected = manifest.get("portable_frozen_file_sha256", manifest["frozen_file_sha256"])
assert expected == hashlib.sha256(frozen_path.read_bytes()).hexdigest()
assert set(manifest["subjects"]).isdisjoint(create.PROTOCOL["development_subjects"])
print("The evaluation references the same frozen settings and disjoint participants.")'''),
    ("md", "## Claims checklist\n\n- Cross-session transfer varies by participant: supported by Build.\n- The baseline proves a measured overnight decline: not established without a matched within-day reference.\n- EA always improves decoding: contradicted by this Iterate.\n- Every Create prediction precedes its own requested-label update: checkable in the code, trace and integrity tests.\n- Fewer revealed labels prove fewer human calibration minutes: not established by a label oracle.\n- Six held-out participants are enough to establish general clinical usefulness: not supported.\n\nRead project/research-report.html, then use the plots and saved results to write your Build article. You still need to understand the methods, record your own demonstration and obtain real reviewer/expert feedback."),
])
print("Created Create and project-audit notebooks.")
