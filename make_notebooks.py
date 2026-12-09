from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parent
folder = root / "notebooks"
folder.mkdir(exist_ok=True)


def notebook(name, cells):
    book = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text)
                                    for kind, text in cells])
    book.metadata.kernelspec = dict(display_name="BCI Focus Lab", language="python", name="bci-focus")
    nbf.write(book, folder / name)


bootstrap = '''from pathlib import Path
import sys
from IPython.display import display
ROOT = next(folder for folder in (Path.cwd(), *Path.cwd().parents) if (folder / "lab.py").is_file())
sys.path.insert(0, str(ROOT))
import lab
print("Workspace:", lab.ROOT)
lab.environment()'''

notebook("01_Explore_real_EEG.ipynb", [
    ("md", "# Explore real EEG\n\nStart here. These are public recordings from BCI Competition IV dataset 2a. A participant followed cues to imagine movements. The labels identify the instructed task. No new EEG is being recorded.\n\nRun each cell in order using Shift + Enter."),
    ("code", bootstrap),
    ("code", '''data = lab.load_subject(1)
source, target, sessions = lab.split_days(data)
print("Array: trials × channels × time samples:", data["X"].shape)
print("Channel names:", data["channels"])
print("Sessions:", sessions)
print("Trials per day:", len(source), len(target))'''),
    ("md", "## Plot a trial\n\nThe signals have already been filtered to 8–30 Hz and cropped to 0.5–3.5 seconds after the imagery cue. Each trial is mean-centred. Offsets separate the displayed channels."),
    ("code", '''import matplotlib.pyplot as plt
channels = data["channels"].tolist()
trial = source[0]
fig, ax = plt.subplots(figsize=(10, 4))
for offset, channel in enumerate(["C3", "Cz", "C4"]):
    ax.plot(data["times"], data["X"][trial, channels.index(channel)] + offset * 30, label=channel)
ax.set(xlabel="Seconds after cue", ylabel="EEG (µV, offset)", title=data["labels"][trial])
ax.legend()
display(fig)
plt.close(fig)'''),
    ("md", "## Questions to answer\n\n1. Which dimension represents electrodes?\n2. How many left/right trials are available on each day?\n3. Why is the instructed task different from an unrestricted description of what someone was thinking?\n4. How does filtering change what is visible?"),
])

notebook("02_Build_forward_day_baseline.ipynb", [
    ("md", "# Build: yesterday → tomorrow\n\nA forward-day extension of the official MOABB workflow. First reproduce the preserved official example if you want its exact default protocol. This notebook uses explicitly declared 8–30 Hz, 0.5–3.5-second epochs, per-trial mean centering, forward direction only, and LR max_iter=1000.\n\nTrain on the earlier session and evaluate on the later session. ROC-AUC and balanced accuracy are reported separately."),
    ("code", bootstrap),
    ("code", "subjects = [1, 2]  # Change to list(range(1, 10)) after checking the workflow.\nrun_folder, scores = lab.run_baseline(subjects, progress=print)\nscores"),
    ("code", '''from IPython.display import display, Image
display(Image(filename=str(run_folder / "subject_01" / "csp_lda_confusion.png")))
display(Image(filename=str(run_folder / "subject_01" / "csp_patterns.png")))'''),
    ("md", "## Explain your result\n\nDescribe both participants, including the weaker result. Inspect the saved split audit and manifest. Do not call ROC-AUC 'accuracy' or describe these results as live cursor control. CSP sensor patterns and spatial filter weights are different objects.\n\nAll runs are saved separately under results/baseline/."),
])

notebook("03_Iterate_prefix_only_alignment.ipynb", [
    ("md", "# Iterate: alignment and calibration budgets\n\nExploratory offline experiment. Reserve the first 40 day-2 left/right trials as an adaptation prefix; use the remaining trials as one fixed test set. Estimate the target alignment reference from the unlabelled prefix only. Compare 0, 4, 8, 16, and 32 chronological prefix labels.\n\nThe zero-target-label condition still has labelled source data and an unlabelled target prefix. Both methods use identical label indices and future test trials. Filtering is offline, so this does not establish live-streaming causality or latency."),
    ("code", bootstrap),
    ("code", "subjects = [1]  # Begin with one participant; keep every outcome.\nrun_folder, scores = lab.run_alignment(subjects, progress=print)\nscores"),
    ("code", '''import matplotlib.pyplot as plt
for subject in scores.subject.unique():
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, group in scores[scores.subject == subject].groupby("method"):
        ax.plot(group.target_labels, group.balanced_accuracy, "o-", label=method)
    ax.axhline(0.5, color="gray", linestyle="--")
    ax.set(xlabel="New-day labelled prefix trials", ylabel="Balanced accuracy", ylim=(0, 1), title=f"Participant {subject}")
    ax.legend()
    display(fig)
    plt.close(fig)'''),
    ("md", "## Questions for your write-up\n\nWho benefits and who does not? Does the benefit change with label budget? Are the covariance references estimated accurately? Why can matching average covariance fail to match classes?\n\nThese results do not measure total calibration time, live user benefit, or clinical effectiveness. Avoid treating trials from one participant as independent people. The replay app is a starting tool, not a validated recalibration adviser."),
])

notebook("00_Official_MOABB_reproduction.ipynb", [
    ("md", "# Reproduce the official MOABB example\n\nThe original downloaded source is preserved unchanged under reference/. Its source URL, SHA-256, and licence attribution are recorded there. This wrapper configures local storage and executes that source for the example's two participants and both held-out-session directions.\n\nKeep this result separate from the chronological Build experiment. Training on a later session to predict an earlier session does not represent transfer to tomorrow."),
    ("code", bootstrap),
    ("code", '''import runpy
from pathlib import Path
import os
os.chdir(ROOT)
namespace = runpy.run_path(str(ROOT / "reference" / "plot_cross_session_motor_imagery.py"), run_name="__main__")
official_results = namespace["results"]
official_folder = ROOT / "results" / "official_reproduction"
official_folder.mkdir(exist_ok=True)
official_results.to_csv(official_folder / "scores.csv", index=False)
lab.save_json(official_folder / "environment.json", lab.environment())
official_results'''),
    ("md", "Compare these results with the published example while allowing for library/version differences. Original defaults and both session directions are retained. Do not combine these scores with the forward-only experiment as if they used identical protocols."),
])
print("Created four learning notebooks.")
