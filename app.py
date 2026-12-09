"""Local dashboard for the BCI Focus research project."""
import json
from pathlib import Path
import lab  # Configure the local Matplotlib cache before importing pyplot.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import create_lab

st.set_page_config(page_title="BCI Focus Lab", page_icon="🧠", layout="wide")
st.title("BCI Focus Lab")
st.markdown("### Can yesterday’s EEG decoder work tomorrow?")
st.caption("Real public EEG · Recorded-data experiments · No headset required")

with st.sidebar:
    st.header("Your research workspace")
    ready = [s for s in range(1, 10) if lab.cache_file(s).exists()]
    st.metric("Participants ready offline", f"{len(ready)} / 9")
    st.write("**Dataset:** BCI Competition IV 2a")
    st.write("**Task:** left vs right hand imagery")
    st.write("**Signal:** 22 EEG channels")
    ready_2b = sum(create_lab.cache_file(s).exists() for s in range(1, 10))
    st.metric("Create participants ready", f"{ready_2b} / 9")
    st.info("Build → Iterate → Create. Start with the results already saved, then replay individual decisions.")
    st.caption("All data and results stay in Documents → Codex → BCI Focus Lab.")
    st.link_button("Dataset description", "https://www.bbci.de/competition/iv/desc_2a.pdf")
    st.link_button("Official MOABB example", "https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html")


@st.cache_data(max_entries=2, show_spinner=False)
def subject_data(subject):
    return lab.load_subject(subject)


start, explore, experiments, replay, results, create, portfolio = st.tabs(
    ["Start here", "Explore EEG", "Run experiments", "Replay predictions", "Results", "Create adviser", "Project materials"])

with start:
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Your complete local project")
        st.write("Train a decoder on a participant’s first recording day. Evaluate it on that same person’s second day.")
        st.markdown("""
1. Open **Explore EEG** to understand a recorded trial.
2. Open **Results** for the completed nine-participant Build and Iterate experiments.
3. Open **Create adviser** for the recalibration prototype and held-out evaluation.
4. Open **Project materials** for the report, article drafts and video walkthrough.
""")
        if len(ready) == 9:
            st.success("All nine participants are downloaded and prepared. The core experiments can run offline.")
        else:
            st.info("Prepared participants work offline. An internet connection is needed for any participant not cached yet.")
        st.write("**Research question:** when should a decoder ask for new labels, and does a covariance-shift signal help?")
    with right:
        st.subheader("What this can establish")
        st.write("Whether a decoding method transfers between two existing recording sessions, and which participants benefit.")
        st.write("The replay uses stored EEG and predictions. It does not measure live cursor control, user feedback, comfort, or clinical benefit.")
        st.caption("A disappointing score is a valid result. There is no target score to engineer toward.")
        current = lab.latest_run("baseline")
        if current:
            st.success("A verified baseline run is available in Results.")

with explore:
    st.subheader("Look inside one recorded trial")
    s = st.selectbox("Participant", list(range(1, 10)), key="explore_subject")
    if s in ready:
        data = subject_data(s)
        source, target, sessions = lab.split_days(data)
        day = st.radio("Recording day", ["Day 1 — training", "Day 2 — testing"], horizontal=True)
        indices = source if day.startswith("Day 1") else target
        trial = st.slider("Trial within this day", 1, len(indices), 1)
        index = indices[trial - 1]
        channels = data["channels"].tolist()
        selected = st.multiselect("Channels to display", channels,
                                  default=[c for c in ["C3", "Cz", "C4"] if c in channels])
        if selected:
            fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
            for offset, channel in enumerate(selected):
                ax.plot(data["times"], data["X"][index, channels.index(channel)] + offset * 30, label=channel)
            ax.set(xlabel="Seconds after imagery cue", ylabel="EEG (µV, offset for visibility)")
            ax.legend(ncol=min(len(selected), 5))
            st.pyplot(fig)
            plt.close(fig)
        st.write(f"**Instructed task:** {data['labels'][index].replace('_', ' ')} · **Run:** {data['run'][index]}")
        a, b, c = st.columns(3)
        a.metric("Day 1 trials", len(source))
        b.metric("Day 2 trials", len(target))
        c.metric("Sampling rate", f"{float(data['sfreq']):.0f} Hz")
        st.caption("Displayed data are filtered to 8–30 Hz and cropped to 0.5–3.5 seconds after the cue. These are processed EEG voltages, not direct images of thoughts.")
        with st.expander("Channels and class counts"):
            st.write(channels)
            st.dataframe(pd.crosstab(data["session"], data["labels"]), width="stretch")
    else:
        st.info("This participant needs downloading first. Run a baseline with internet access to prepare it.")

with experiments:
    st.subheader("Choose your experiment")
    subjects = st.multiselect("Participants to run", list(range(1, 10)), default=[1, 2], key="run_subjects")
    st.markdown("**Baseline:** CSP + LDA versus covariance → tangent space → logistic regression.")
    st.write("Both models train on day 1 and test on day 2. The later session is held out from model fitting.")
    st.caption("This is a forward-day extension of the MOABB example with declared preprocessing changes. The original official example is preserved in the notebooks folder.")
    if st.button("Run baseline", type="primary", disabled=not subjects):
        status = st.empty()
        try:
            with st.spinner("Running the baseline on recorded EEG…"):
                out, table = lab.run_baseline(subjects, progress=status.write)
            status.success("Baseline complete. Results were saved in a new run folder.")
            st.dataframe(table, width="stretch")
            st.session_state["last_run"] = str(out)
        except Exception as error:
            st.error(f"The run stopped: {error}")
            st.caption("Earlier results are preserved. Check the failed run’s manifest for details.")
    st.divider()
    st.markdown("**Alignment experiment:** how many new-day labels are needed?")
    st.write("Reserve the first 40 day-2 trials for adaptation. Compare 0, 4, 8, 16, and 32 target labels, with and without Euclidean alignment, on the same remaining trials.")
    st.caption("Zero target labels still uses labelled day-1 data and 40 unlabelled day-2 prefix trials. Prefix size stays fixed. All results are exploratory offline analyses.")
    if st.button("Run alignment comparison", disabled=not subjects):
        status = st.empty()
        try:
            with st.spinner("Comparing calibration budgets…"):
                out, table = lab.run_alignment(subjects, progress=status.write)
            status.success("Alignment comparison complete. Open Results to inspect each participant.")
            st.dataframe(table, width="stretch")
            st.session_state["last_run"] = str(out)
        except Exception as error:
            st.error(f"The run stopped: {error}")
    with st.expander("Experiment rules and limits"):
        st.markdown("""
- Filtering: 8–30 Hz; epoch: 0.5–3.5 seconds after imagery cue; per-trial mean removed.
- All 22 EEG channels; no extra artifact rejection beyond the retained MOABB trials.
- Fixed model settings; no target-test tuning. Tangent-space reference is fitted on training data.
- ROC-AUC measures ranking; balanced accuracy measures class prediction. They are different metrics.
- Alignment references use source trials and the target prefix independently. Future test trials never enter reference estimation or fitting.
- EEG filtering is performed offline. This does not establish the latency or causality of a live streaming implementation.
- All runs preserve configurations, package versions, split indices, and participant results.
""")

with replay:
    st.subheader("Replay a decoder’s saved decisions")
    run = lab.latest_run("baseline")
    if not run:
        st.info("Run a baseline first. Its saved predictions will appear here.")
    else:
        audit = json.loads((run / "manifest.json").read_text())
        person = st.selectbox("Replay participant", audit["subjects"])
        method = st.radio("Decoder", ["CSP + LDA", "Covariance + tangent space + LR"], horizontal=True)
        slug = "csp_lda" if method == "CSP + LDA" else "covariance_lr"
        predictions = pd.read_csv(run / f"subject_{person:02d}" / f"{slug}_predictions.csv")
        position = st.slider("Day-2 trial", 1, len(predictions), 1, key=f"replay_{person}_{slug}_{run.name}")
        record = predictions.iloc[position - 1]
        a, b = st.columns(2)
        a.metric("Decoder prediction", record.predicted_task.replace("_", " "))
        b.metric("Model’s right-hand probability estimate", f"{record.right_hand_probability:.1%}")
        st.caption("Probability estimates have not been separately calibrated. Playback displays saved decisions from a fixed model.")
        if st.checkbox("Reveal the instructed task and score this trial"):
            correct = record.predicted_task == record.instructed_task
            st.write(f"**Instructed task:** {record.instructed_task.replace('_', ' ')}")
            (st.success if correct else st.warning)("Correct prediction" if correct else "Incorrect prediction — inspect the signal and compare other trials")
        if person in ready:
            data = subject_data(person)
            channels = data["channels"].tolist()
            fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
            for offset, channel in enumerate([c for c in ["C3", "Cz", "C4"] if c in channels]):
                ax.plot(data["times"], data["X"][int(record.data_index), channels.index(channel)] + offset * 30, label=channel)
            ax.set(xlabel="Seconds after imagery cue", ylabel="EEG (µV, offset for visibility)")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Saved decisions are ready to replay. To see this participant’s EEG traces, prepare dataset 2a as shown in the README.")
        st.caption("Recorded-data replay. Changing the trial slider does not collect new EEG or control a live device.")

with results:
    st.subheader("Saved experiment runs")
    kind = st.radio("Experiment", ["baseline", "alignment"], horizontal=True)
    manifests = sorted((lab.RESULTS / kind).glob("*/manifest.json"), reverse=True)
    if not manifests:
        st.info("No runs yet. Start in Run experiments.")
    else:
        chosen = st.selectbox("Run", [p.parent.name for p in manifests])
        folder = lab.RESULTS / kind / chosen
        manifest = json.loads((folder / "manifest.json").read_text())
        st.write(f"**Status:** {manifest['status']} · **Participants:** {', '.join(map(str, manifest['subjects']))}")
        score_path = folder / "scores.csv"
        if score_path.exists():
            table = pd.read_csv(score_path)
            st.dataframe(table, width="stretch")
            st.download_button("Download results CSV", score_path.read_bytes(), f"{kind}-{chosen}.csv", "text/csv")
            if kind == "baseline":
                fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
                for name, group in table.groupby("pipeline"):
                    ax.plot(group.subject, group.roc_auc, "o-", label=name)
                ax.axhline(0.5, color="gray", linestyle="--", label="Chance expectation")
                ax.set(xlabel="Participant", ylabel="ROC-AUC", ylim=(0, 1), title="Day 1 → day 2, per participant")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
                person = st.selectbox("Inspect participant figures", table.subject.unique())
                for name in ["eeg_and_spectrum.png", "csp_patterns.png", "csp_lda_confusion.png", "covariance_lr_confusion.png"]:
                    path = folder / f"subject_{person:02d}" / name
                    if path.exists():
                        st.image(str(path))
            else:
                person = st.selectbox("Inspect participant curve", table.subject.unique())
                fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
                for name, group in table[table.subject == person].groupby("method"):
                    ax.plot(group.target_labels, group.balanced_accuracy, "o-", label=name)
                ax.axhline(0.5, color="gray", linestyle="--")
                ax.set(xlabel="Labelled day-2 prefix trials", ylabel="Balanced accuracy", ylim=(0, 1), title=f"Participant {person} · same future test trials")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
        with st.expander("Saved protocol and environment"):
            st.json(manifest)
        st.caption(f"Saved folder: {folder}")

with create:
    st.subheader("When should a decoder ask for recalibration?")
    st.write("A recorded-EEG prototype using dataset 2b: three EEG channels, five chronological sessions. The added software filter is causal. Each decision uses a completed 3-second EEG window and is saved before any requested label is revealed.")
    st.caption("This simulates access to known cue labels. It does not measure the effort of collecting new calibration trials from a person. Every policy receives the same 40-trial unlabelled prefix and may ask for at most 16 later labels per session.")
    run = lab.latest_run("create-evaluation")
    frozen_path = lab.ROOT / "protocols" / "create-v1-frozen.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        st.success("Settings selected on participants 1–3 and frozen before evaluating participants 4–9.")
        with st.expander("Frozen settings and evaluation rules"):
            st.json(frozen)
            st.write("All earlier sessions are assumed to have labelled historical data. The label cap applies separately to each target session, not to the full five-session history. Periodic and random request 16 labels; triggered policies may use fewer. Compare actual label counts alongside performance.")
        if st.button("Repeat frozen Create evaluation", disabled=ready_2b < 9):
            status = st.empty()
            try:
                from frozen_integrity import check
                check()
                with st.spinner("Replaying the frozen policies; keeping the previous run…"):
                    run, _ = create_lab.run_evaluation(progress=status.write)
                st.success("Evaluation saved in a new run folder.")
            except Exception as error:
                st.error(str(error))
        if ready_2b < 9:
            st.caption("You can inspect saved decisions below. Prepare dataset 2b using the README before repeating the experiment.")
    if run and (run / "participant_summary.csv").exists():
        summary = pd.read_csv(run / "policy_summary.csv")
        st.dataframe(summary, width="stretch", hide_index=True)
        st.caption("Means give equal weight to participants and then sessions. Three random seeds are averaged within each session. Balanced accuracy and ROC-AUC are separate metrics.")
        person = st.selectbox("Create participant", [4, 5, 6, 7, 8, 9], key="create_person")
        target = st.selectbox("Target recording session", ["1train", "2train", "3test", "4test"])
        policy = st.selectbox("Query policy", create_lab.POLICIES, index=4)
        seed = st.selectbox("Random seed", [17, 43, 91]) if policy == "Random" else 17
        slug = policy.lower().replace(" + ", "_").replace(" ", "_")
        path = run / f"subject_{person:02d}" / target / f"{slug}_{seed}.csv"
        decisions = pd.read_csv(path)
        trial = st.slider("Decision to inspect", 1, len(decisions), 1, key="create_trial")
        row = decisions.iloc[trial - 1]
        a, b, c = st.columns(3)
        a.metric("Prediction", "Right hand" if row.predicted_class else "Left hand")
        b.metric("Labels available before prediction", int(row.labels_before))
        c.metric("Ask for this label?", "Yes" if row["query"] else "No")
        st.write(f"Covariance shift: **{row.covariance_shift:.3f}** · model confidence estimate: **{row.confidence:.1%}**")
        st.caption("Confidence is a model estimate, not a calibrated guarantee of correctness. Covariance shift measures a change in signal statistics, not proof of decoder failure.")
        if st.checkbox("Reveal this decision’s instructed task", key="create_reveal"):
            st.write("Instructed task: **" + ("right hand" if row.instructed_class else "left hand") + "**")
            (st.success if row.correct else st.warning)("Correct" if row.correct else "Incorrect")
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), constrained_layout=True)
        shown = decisions.iloc[:trial]
        axes[0].plot(shown.trial, shown.covariance_shift, color="#157f79")
        queried = shown[shown["query"]]
        axes[0].scatter(queried.trial, queried.covariance_shift, color="#c36436", label="Label requested after prediction", zorder=5)
        axes[0].set(ylabel="Covariance shift", title="Decisions available up to this point")
        axes[0].legend()
        axes[1].plot(shown.trial, shown.correct.expanding().mean(), color="#304f7f")
        axes[1].set(xlabel="Scored trial after the prefix", ylabel="Cumulative raw accuracy", ylim=(0, 1))
        st.pyplot(fig)
        plt.close(fig)
        st.caption("The cumulative curve is descriptive raw accuracy; the summary table reports balanced accuracy. Queried trials remain in the score. The graph uses saved completed-run decisions.")
        st.download_button("Download these decisions", path.read_bytes(), path.name, "text/csv")
    else:
        st.info("The Create evaluation is being prepared. Reopen this tab when the run finishes.")

with portfolio:
    st.subheader("Your research and presentation materials")
    report_dir = lab.ROOT / "project"
    status_file = report_dir / "project-summary.json"
    if status_file.exists():
        summary = json.loads(status_file.read_text())
        st.write(summary["overview"])
        st.dataframe(pd.DataFrame(summary["stages"]), hide_index=True, width="stretch")
        for title, file in [("Full project report", "research-report.html"),
                            ("Iterate article draft", "iterate-article.html"),
                            ("Create article draft", "create-article.html"),
                            ("Demo script and learning checklist", "demo-and-learning.html")]:
            path = report_dir / file
            if path.exists():
                st.download_button(title, path.read_bytes(), file, "text/html", key=file)
        for file in ["build-results.png", "iterate-results.png", "create-results.png"]:
            if (report_dir / file).exists():
                st.image(str(report_dir / file))
        st.caption("Article drafts describe the measured results. Read and revise them in your own voice before sharing. Your own demo recording and expert feedback still need your participation.")
    else:
        st.info("Project reports are being generated from the completed experiment results.")
    st.markdown("**Learning notebooks:** open the folder’s **Open Notebooks.command**, then work through notebooks 00–05.")
    st.link_button("Your published Learn article", "https://mmunonz.substack.com/p/why-a-bci-trained-today-can-fail")
