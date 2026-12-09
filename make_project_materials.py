"""Produce self-contained project documents and figures from actual saved results."""
import lab
import base64
from datetime import datetime, timezone
from html import escape
import json
import shutil
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = lab.ROOT / "project"
SOURCES = [
    ("Brunner et al. — original dataset 2a description", "https://www.bbci.de/competition/iv/desc_2a.pdf"),
    ("Leeb et al. — original dataset 2b description", "https://www.bbci.de/competition/iv/desc_2b.pdf"),
    ("Jayaram & Barachant (2018) — MOABB", "https://doi.org/10.1088/1741-2552/aadea0"),
    ("He & Wu (2020) — Euclidean alignment", "https://doi.org/10.1109/TBME.2019.2913914"),
    ("Official MOABB cross-session example", "https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html"),
    ("SciPy — causal SOS filter implementation", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html"),
    ("scikit-learn — LDA and shrinkage", "https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html"),
]
CSS = """body{margin:0;background:#f5f3ed;color:#192b35;font:18px/1.7 Georgia,serif}main{max-width:850px;margin:55px auto;padding:40px;background:white;border-radius:12px}h1,h2,h3,nav,.meta{font-family:system-ui,sans-serif;line-height:1.2}h1{font-size:42px;letter-spacing:-1.5px}h2{margin-top:45px}a{color:#087d78}img{max-width:100%;height:auto}figure{margin:32px 0}figcaption,.meta{font:14px/1.5 system-ui,sans-serif;color:#52646c}table{border-collapse:collapse;width:100%;font:14px/1.5 system-ui,sans-serif;display:block;overflow:auto}td,th{padding:10px;border-bottom:1px solid #dce2e0;text-align:left}blockquote,.note{margin:25px 0;padding:18px;border-left:4px solid #16837a;background:#eff8f5}code{font-size:14px;overflow-wrap:anywhere}li{margin-bottom:9px}@media(max-width:700px){main{margin:0;padding:22px}h1{font-size:32px}}@media print{body{background:white}main{margin:0;padding:10px}a{color:inherit}}"""


def image(name, alt, caption):
    path = OUT / name
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{escape(alt)}"><figcaption>{caption}</figcaption></figure>'


def refs(indices=range(7)):
    return '<h2>Sources</h2><ol>' + ''.join(f'<li><a href="{SOURCES[i][1]}">{SOURCES[i][0]}</a></li>' for i in indices) + '</ol>'


def document(filename, title, subtitle, body, draft=False):
    status = "Article draft · review in your own voice before sharing" if draft else "Local research project · 8 December 2026"
    html = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style><main><p class="meta">Martín Muñoz · TKS Focus · {status}</p><h1>{title}</h1><p>{subtitle}</p>{body}</main></html>'
    (OUT / filename).write_text(html)


def table_html(frame):
    return frame.to_html(index=False, float_format=lambda x: f"{x:.3f}", border=0)


def figure_save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build():
    OUT.mkdir(exist_ok=True)
    paths = {kind: lab.latest_run(kind) for kind in ["baseline", "alignment", "create-evaluation"]}
    if not all(paths.values()):
        raise ValueError("Complete Build, Iterate and Create evaluation before generating final materials.")
    b = pd.read_csv(paths["baseline"] / "scores.csv")
    a = pd.read_csv(paths["alignment"] / "scores.csv")
    c = pd.read_csv(paths["create-evaluation"] / "participant_summary.csv")
    if set(b.subject) != set(range(1, 10)) or set(a.subject) != set(range(1, 10)) or set(c.subject) != set(range(4, 10)):
        raise ValueError("Full-project reports require all nine Build/Iterate participants and all six Create holdout participants.")
    means_b = b.groupby("pipeline")[["roc_auc", "balanced_accuracy"]].mean()
    means_a = a.groupby(["target_labels", "method"])[["roc_auc", "balanced_accuracy"]].mean().reset_index()
    means_c = c.groupby("policy")[["roc_auc", "balanced_accuracy", "labels_requested", "query_fraction"]].mean()
    paired = c.pivot(index="subject", columns="policy", values="balanced_accuracy")
    delta = paired["Drift + confidence"] - paired["Periodic"]
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(delta.to_numpy(), size=(10000, len(delta)), replace=True).mean(axis=1)
    ci = np.quantile(bootstrap, [0.025, 0.975])
    policy_order = ["No queries", "Periodic", "Random", "Confidence", "Drift + confidence"]
    means_c = means_c.loc[policy_order]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    for name, group in b.groupby("pipeline"):
        ax.plot(group.subject, group.balanced_accuracy, "o-", label=name)
    ax.axhline(0.5, color="#999999", linestyle="--")
    ax.set(xlabel="Participant", ylabel="Balanced accuracy", ylim=(0.4, 1.02), title="Build · train on the earlier day, test on the later day")
    ax.legend(loc="lower right")
    figure_save(fig, "build-results.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for name, group in means_a.groupby("method"):
        axes[0].plot(group.target_labels, group.balanced_accuracy, "o-", label=name)
    axes[0].set(xlabel="Labelled target-prefix trials", ylabel="Mean balanced accuracy", title="Iterate · nine participants; one fixed test set", ylim=(0.5, 0.95))
    axes[0].legend()
    p = a[a.target_labels == 32].pivot(index="subject", columns="method", values="balanced_accuracy")
    axes[1].bar(p.index, (p["EA + CSP + LDA"] - p["CSP + LDA"]) * 100, color="#16837a")
    axes[1].axhline(0, color="#333333", lw=1)
    axes[1].set(xlabel="Participant", ylabel="EA change (percentage points)", title="32 labels · individual effects")
    figure_save(fig, "iterate-results.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for subject, group in c.groupby("subject"):
        series = group.set_index("policy").loc[policy_order]
        axes[0].plot(range(5), series.balanced_accuracy, "o-", alpha=.55, label=f"P{subject}")
    axes[0].plot(range(5), means_c.balanced_accuracy, "ko-", lw=2.5, label="Mean")
    axes[0].set_xticks(range(5), ["None", "Periodic", "Random", "Confidence", "Drift +\nconfidence"], rotation=25)
    axes[0].set(ylabel="Balanced accuracy", title="Create · six held-out participants", ylim=(0.35, 1.02))
    axes[0].legend(ncol=3, fontsize=9)
    for name, row in means_c.iterrows():
        axes[1].scatter(row.labels_requested, row.balanced_accuracy, s=90)
        offset = (-95, -19) if name == "Random" else (5, 7)
        axes[1].annotate(name, (row.labels_requested, row.balanced_accuracy), xytext=offset, textcoords="offset points", fontsize=9)
    axes[1].set(xlabel="Mean labels requested per target session", ylabel="Mean balanced accuracy", title="Compare the cost alongside the score", xlim=(-1, 22))
    figure_save(fig, "create-results.png")
    fig, ax = plt.subplots(figsize=(11, 3.2), constrained_layout=True)
    ax.axis("off")
    boxes = [(0.01, "Recorded EEG\ncausal 8–30 Hz"), (.215, "Fixed prefix reference\n3 log-variance features"), (.42, "Predict this trial\nlabel still hidden"), (.625, "Check shift + confidence\nwithin label cap"), (.83, "Reveal if requested\nupdate next prediction")]
    for x, text in boxes:
        ax.text(x + .082, .55, text, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=.8", facecolor="#edf5f2", edgecolor="#16837a"), transform=ax.transAxes)
        if x < .8:
            ax.annotate("", xy=(x + .205, .55), xytext=(x + .177, .55), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#192b35"))
    ax.text(.5, .13, "Score every prediction, including trials whose labels are requested afterwards.", ha="center", transform=ax.transAxes)
    figure_save(fig, "adviser-schematic.png")
    bfig = image("build-results.png", "Balanced accuracy for each of nine participants with two decoders", "Actual saved forward-day results. One point per participant and decoder; line segments guide the eye.")
    afig = image("iterate-results.png", "Calibration-budget curves and individual alignment effects at 32 labels", "Both methods use the same 40-trial adaptation prefix and the same 104 later test trials per participant. All nine participants are retained.")
    cfig = image("create-results.png", "Participant-level query-policy scores and accuracy versus requested labels", "Held-out participants 4–9. Sessions are averaged within each participant; random seeds are averaged within each session. Triggered policies may request fewer labels than the cap. The right panel uses a zoomed vertical scale to show the small mean differences.")
    schematic = image("adviser-schematic.png", "EEG to features to prediction to label request to later model update", "Processing order in the Create prototype. This is an explanatory diagram of the implementation.")
    lda_ba = means_b.loc["CSP + LDA", "balanced_accuracy"]
    rg_ba = means_b.loc["Covariance + tangent space + LR", "balanced_accuracy"]
    dba = means_c.loc["Drift + confidence", "balanced_accuracy"]
    pba = means_c.loc["Periodic", "balanced_accuracy"]
    dlabels = means_c.loc["Drift + confidence", "labels_requested"]
    adelta = a[a.target_labels == 32].groupby("method").balanced_accuracy.mean().diff().iloc[-1]
    limits = '''<h2>What these experiments cannot establish</h2><ul>
    <li>These are stored cued motor-imagery recordings, not free thought reading, new participants or a live control experiment.</li>
    <li>Build and Iterate use offline filtering. Create adds a causal software filter, but the original acquisition system and the replay are still not a new end-to-end live BCI.</li>
    <li>The 40-trial prefix is an acquisition cost even though its labels are hidden. Fewer label reveals do not establish minutes saved or less human effort.</li>
    <li>Create assumes all earlier sessions have labelled historical data and resets each target-session simulation. Its cap of 16 is not a lifetime calibration budget.</li>
    <li>The periodic comparator asks at each block's end, including the last scored trial, whose label cannot help a later scored prediction in that session. Other periodic timing choices could change this comparison.</li>
    <li>Dataset 2b changes feedback conditions across sessions. Session shift cannot be attributed only to electrode movement.</li>
    <li>Artifacts are retained. Good scores can partly reflect unwanted signal structure; no clinical or safety claim follows.</li>
    <li>Only six people are in the Create holdout. Thresholds, architecture and conclusions may not generalize. The holdout is an internal participant split in one dataset.</li>
    <li>Euclidean alignment and active querying are established ideas. The contribution here is their inspectable implementation and comparison in a student project, not invention of those methods.</li></ul>'''
    iterate_body = f'''<p>Whitening a signal sounds like a clean fix: make recordings from different days look more alike, then reuse the decoder. The numbers here make that story less comfortable.</p>
    <p>With 32 labelled new-session prefix trials, adding Euclidean alignment changed mean balanced accuracy by <strong>{adelta * 100:+.2f} percentage points</strong> compared with the same CSP + LDA pipeline without alignment. In this setting, matching average covariance did not reliably improve classification.</p>
    <h2>A comparison with a fixed test set</h2><p>This experiment used the same nine dataset-2a participants as the Build. For each person, the earlier session supplied 144 labelled left/right trials. The first 40 trials from the later session formed a fixed adaptation prefix. The remaining 104 trials formed the test set for every method and every budget.</p>
    <p>The label budgets were 0, 4, 8, 16 and 32, always taking the first trials chronologically from that prefix. A budget of zero still includes labelled earlier-session data and 40 unlabelled new-session trials. It is not a decoder trained without labels, and the prefix is not free.</p>
    <h2>What alignment actually changes</h2><p>For a set of trials, the algorithm averages their covariance matrices to obtain a reference R. It transforms each EEG matrix X into R<sup>−1/2</sup>X. In plain terms, it rescales and mixes channels so the average covariance of the reference data becomes approximately the identity matrix.</p>
    <p>The source reference uses source trials only. The target reference uses the 40-trial unlabelled prefix only. Test trials never enter either estimate. The implementation checks the identity result numerically and saves all split indices. This follows the basic Euclidean-alignment idea from <a href="{SOURCES[3][1]}">He and Wu</a>, adapted here to this within-person, cross-session comparison.</p>
    <p>Both aligned and unaligned versions use CSP + LDA with the same settings and permitted labelled examples. This keeps the comparison focused on the extra alignment transform.</p>{afig}
    <h2>The whole curve matters</h2>{table_html(means_a)}
    <p>The mean effect near zero labels was small. At larger budgets, the aligned pipeline performed worse on average. Individual participants did not all respond in the same direction. The results are exploratory: a participant-1 pilot had already been examined before this full nine-person extension, so this is not a fresh confirmatory holdout.</p>
    <h2>Why a reasonable idea can lose</h2><p>Whitening aligns an average statistical summary. Classification depends on how the two classes differ. Equal average covariance does not guarantee that the class-specific patterns line up, or that a noisy prefix provides a useful reference. These are possible explanations to investigate, not mechanisms established by this result.</p>
    <p>A short prefix, a fixed frequency band and retained artifacts may all matter. Trying many alternatives and reporting only the winner would turn the test set into a tuning set. This version therefore keeps the declared settings and the disappointing scores.</p>
    <h2>The next question became more specific</h2><p>Instead of assuming adaptation always helps, the Create asks when to request a new label. A covariance-shift signal might help identify a change, but it still needs to beat a simple schedule. The next prototype tests that claim against periodic, random and confidence-only querying.</p>
    <p>All Iterate filtering is offline. Prefix-only fitting protects the model boundary; it does not by itself establish the timing or signal values of a live causal filter.</p>{refs([0,3,4])}'''
    document("iterate-article.html", "I aligned EEG across days. The decoder did not reliably improve.", "Iterate · a fixed-prefix comparison across calibration budgets", iterate_body, draft=True)
    winner_text = "higher" if delta.mean() > 0 else "lower"
    create_body = f'''<p>If an EEG decoder is uncertain, should it ask for another labelled example? It is tempting to say yes whenever the signal changes. That is a testable idea, and a regular schedule is a surprisingly important comparison.</p>
    <p>In the held-out evaluation here, the drift-and-confidence policy reached <strong>{dba:.1%} balanced accuracy</strong>, while requesting an average of <strong>{dlabels:.2f} labels per target session</strong>. Periodic querying reached <strong>{pba:.1%}</strong> with 16 requests. The difference was {abs(delta.mean()) * 100:.2f} percentage points {winner_text} for the drift policy. These are different label costs, so neither number alone establishes a better system.</p>
    <p>The essential comparison is also the simplest one: asking for no labels at all reached {means_c.loc['No queries', 'balanced_accuracy']:.1%}. The drift trigger made only {round(dlabels * 24)} requests across 24 target sessions and changed balanced accuracy by {(dba - means_c.loc['No queries', 'balanced_accuracy']) * 100:+.2f} percentage points. It mostly stayed quiet. This version does not show clear added value from the detector over leaving the decoder alone.</p>
    <h2>The prototype</h2><p>The Create is a local recalibration adviser, built around public recorded EEG rather than a headset. It predicts left- versus right-hand imagery, tracks a simple signal-shift score and decides whether to reveal that trial’s known task label. If it asks, the label is used to update the decoder for later trials.</p>{schematic}
    <p>For this stage, the project uses dataset 2b, whose three EEG channels make a small inspectable decoder possible. Participants 1–3 supplied development data; settings were frozen before scoring participants 4–9. This is an internal participant holdout, not an independent clinical validation.</p>
    <h2>Prediction has to happen first</h2><p>The added filter is a causal 8–30 Hz Butterworth filter, implemented with SciPy’s second-order sections. Unlike a forward-backward filter, its output at a sample does not depend on later input samples. A test changes the future raw signal and checks that the earlier filtered samples stay identical.</p>
    <p>Each prediction waits until the EEG window from 0.5 to 3.5 seconds after the cue has ended. There are no claims of an instantaneous response. The 40-trial unlabelled prefix defines a fixed target whitening reference. Three log-variance features then feed a shrinkage LDA classifier. Each earlier source session has its own alignment reference.</p>
    <p>The model predicts, the policy decides whether to ask, and only then is the current label made available. Every trial stays in the score, even if its label was requested. Tests check that flipping the current hidden label cannot change its own prediction, and that changing future trials cannot change earlier decisions.</p>
    <h2>What makes it ask?</h2><p>The drift score measures how far the covariance of the latest eight aligned trials is from the prefix reference. It is the Euclidean norm of the logarithms of that covariance’s eigenvalues. A large score means the recent channel statistics differ from the reference; it does not prove that the decoder is wrong.</p>
    <p>The combined policy asks only when the drift score exceeds its threshold and the model’s estimated confidence is below its threshold. Confidence is the larger of its two class probabilities, without a separate probability-calibration step.</p>
    <p>The test sequence is divided into 16 consecutive blocks. A policy may request at most one label in each block. Periodic querying asks at the end of every block. Random querying chooses a point in each block using a fixed seed; three seeds are evaluated. Confidence-only and drift-plus-confidence policies may leave blocks unused.</p>
    <p>This periodic schedule includes a request on the last scored trial. That label cannot improve another scored prediction in the same session. Earlier periodic timing is an untested alternative; the result applies to this declared schedule.</p>
    <h2>A small development split, then frozen choices</h2><p>Candidate drift thresholds were 0.5, 1 and 2. Confidence thresholds were 0.60 and 0.75. The selected settings maximized development balanced accuracy minus 0.1 times the requested-label fraction. That penalty is an explicit project design choice, not a measured human cost.</p>
    <p>The frozen file records the development run, timestamp, protocol hash and experiment-code hash. The evaluation refuses silently changed experiment code. It selects confidence 0.60 for confidence-only querying, and confidence 0.75 with drift threshold 1.0 for the combined policy.</p>{cfig}
    <h2>Results, including the simpler alternatives</h2>{table_html(means_c.reset_index())}
    <p>Scores first average random seeds within a session, then sessions within a person, then the six people. This prevents hundreds of correlated trials from being described as hundreds of independent participants.</p>
    <p>The paired drift-minus-periodic mean difference was {delta.mean() * 100:+.2f} percentage points. A descriptive participant-resampling 95% bootstrap interval was [{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}] percentage points. With six people, that interval is imprecise and does not resolve general usefulness.</p>
    <h2>The part the label budget leaves out</h2><p>These labels already exist in a cued dataset. Revealing one after a prediction simulates a label oracle. It does not reproduce asking a person to perform an additional calibration trial. All earlier sessions are assumed to be labelled history, and each target session resets the learner and request budget.</p>
    <p>The prefix still consumes 40 recorded trials. Dataset 2b also changes feedback conditions between sessions. A covariance change might reflect task conditions, artifacts or other factors; this experiment cannot identify the cause.</p>
    <h2>What was built, and what remains open</h2><p>The useful output is an inspectable prototype: every query and prediction is logged, simpler policies are included, hidden-label boundaries are tested and negative results remain visible. The next version should use more participants, report a label-cost frontier across several caps, and test feedback from a person instead of a perfect oracle. Any new policy choices need a new development/evaluation split.</p>{refs([1,2,3,5,6])}'''
    document("create-article.html", "When should an EEG decoder ask for another label?", "Create · a recalibration adviser tested against simple querying schedules", create_body, draft=True)
    evidence = dict(generated_utc=datetime.now(timezone.utc).isoformat(), result_runs={k: str(v) for k,v in paths.items()},
                    baseline=means_b.reset_index().to_dict("records"), alignment=means_a.to_dict("records"),
                    create=means_c.reset_index().to_dict("records"),
                    drift_minus_periodic=dict(mean=float(delta.mean()), bootstrap_95_ci=ci.tolist(), participants=6, resamples=10000, seed=42))
    lab.save_json(OUT / "evidence.json", evidence)
    lab.save_json(OUT / "sources.json", [{"title":t,"url":u,"checked_date":"2026-12-08"} for t,u in SOURCES])
    stages = [dict(stage="Learn", status="Published article", remaining="Explain it in your own words; record your demo"),
              dict(stage="Build", status="Official workflow + nine-person forward-day extension executed", remaining="Review article and explain one success and one failure"),
              dict(stage="Iterate", status="90 participant/method/budget scores saved", remaining="Explain why alignment can hurt"),
              dict(stage="Create", status="Frozen evaluation: six people, four target sessions each", remaining="Review trade-offs; obtain real expert feedback")]
    lab.save_json(OUT / "project-summary.json", {"overview":"The local research software, experiments and draft materials are ready. Your own understanding, recordings and expert feedback are still part of completing TKS Focus.", "stages":stages})
    report = f'''<div class="note"><strong>Start here:</strong> double-click <code>Start BCI Lab.command</code> in the project folder. Open Results, Create adviser and Project materials. No headset is needed; both datasets are cached.</div>
    <h2>One question through four stages</h2><p>How reliably does a motor-imagery decoder transfer to another recording session, and when should it ask for a new label?</p>{table_html(pd.DataFrame(stages))}
    <h2>Build: establish the baseline</h2><p>The preserved official MOABB example is separate from the chronological extension. The extension trains on the earlier session and scores the later one for all nine dataset-2a participants. Mean balanced accuracy: CSP + LDA {lda_ba:.1%}; covariance + tangent space + LR {rg_ba:.1%}.</p>{bfig}
    <h2>Iterate: test a plausible improvement</h2><p>The first 40 target trials are an adaptation prefix; all 104 later trials are held fixed. Both methods use the same 0/4/8/16/32 chronological prefix labels. At 32 labels, EA changed mean balanced accuracy by {adelta * 100:+.2f} percentage points. The full nine-person extension is exploratory, after an earlier participant-1 pilot.</p>{afig}
    <h2>Create: test when to ask</h2><p>Dataset 2b is analysed with a separate causal added filter and a three-feature decoder. Development participants: 1–3. Held-out participants: 4–9. Five query policies, four chronological target sessions per person, and three random seeds for the random comparator.</p>{schematic}{cfig}{table_html(means_c.reset_index())}
    <p>Primary comparison, drift + confidence minus periodic: {delta.mean() * 100:+.2f} percentage points; descriptive paired participant bootstrap interval [{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}]. Actual labels requested differ. No claim of clinical efficacy or calibration time saved follows.</p>
    <p>The drift policy requests only {round(dlabels * 24)} labels across 24 target sessions. Its balanced accuracy is close to the no-query policy ({means_c.loc['No queries', 'balanced_accuracy']:.1%}); this prototype does not demonstrate clear added value from the detector.</p>
    <h2>What is reproducible</h2><ul><li>All nine people in each public dataset are cached locally.</li><li>New runs preserve results and save manifests, experiment code, package versions and split indices. Existing runs are never overwritten.</li><li>Create settings and code hashes were frozen before held-out scoring. Repeat evaluations use those same settings.</li><li>Integrity tests cover causal filtering, source/prefix/test separation, hidden labels, future perturbation, query ordering, budgets and random seeds.</li><li>Notebook 04 explains and replays the Create. Notebook 05 audits the final evidence.</li></ul>{limits}
    <h2>Your remaining work</h2><p>Use the learning checklist and record the demo yourself. Write your Build article from the saved evidence, collect feedback from the relevant TKS reviewers and experts, and confirm your actual cohort deadlines. </p>
    <h2>Exact evidence locations</h2><ul>''' + ''.join(f'<li>{escape(k)}: <code>{escape(str(v))}</code></li>' for k,v in paths.items()) + f'''</ul><p>The machine-readable <code>evidence.json</code> records these exact runs and aggregate values.</p>{refs()}'''
    document("research-report.html", "BCI Focus: the complete local research project", "A working Build, Iterate and Create, with results that can be inspected and repeated.", report)
    learning = f'''<h2>First 45 minutes</h2><ol><li><strong>0–10 min:</strong> Explore EEG. Explain the three dimensions of a trial array and what the instructed label means.</li><li><strong>10–20 min:</strong> Results → baseline. Compare participants 2 and 8. Describe why the overall mean hides this difference.</li><li><strong>20–30 min:</strong> Results → alignment. Explain the prefix, test set and label budget. Identify a participant whose score gets worse with EA.</li><li><strong>30–40 min:</strong> Create adviser. Move through several trials with and without requests. Explain why the current label can only affect later predictions.</li><li><strong>40–45 min:</strong> Read the summary table and list three claims you can defend and three claims these experiments do not support.</li></ol>
    <h2>Build video · about 2½ minutes</h2><p><strong>0:00–0:25:</strong> “This project asks how a motor-imagery decoder trained on an earlier recording day performs on a later day. I am using public recorded EEG, so I can test the software without a headset.”</p><p><strong>0:25–1:00:</strong> Show Explore EEG. Explain 22 channels, a three-second window, instructed left/right labels, the 8–30 Hz band and why source and target sessions stay separate.</p><p><strong>1:00–1:45:</strong> Show the participant plot. “The CSP pipeline averages {lda_ba:.1%} balanced accuracy, but participants 2 and 8 behave very differently. Balanced accuracy averages class recall; ROC-AUC is a ranking metric.”</p><p><strong>1:45–2:30:</strong> Show a confusion matrix and a failed saved prediction. Explain that the official reproduction and your forward-day extension have different settings, and that the baseline alone does not measure an overnight drop.</p>
    <h2>Iterate video · about 2½ minutes</h2><p><strong>0:00–0:35:</strong> State the hypothesis: aligning average covariance may help transfer. Credit He and Wu’s EA method.</p><p><strong>0:35–1:15:</strong> Draw 144 source trials, a separate 40-trial target prefix, and 104 fixed test trials. Explain 0/4/8/16/32 labels within the prefix.</p><p><strong>1:15–2:00:</strong> Show the entire budget curve, including worse outcomes. “At 32 labels the average EA difference is {adelta * 100:+.2f} percentage points. I cannot claim that matching average covariance matches the two classes.”</p><p><strong>2:00–2:30:</strong> Show the split audit. Explain why test trials cannot estimate the reference, and why offline filtering still limits a live-streaming claim.</p>
    <h2>Create video · about 3 minutes</h2><p><strong>0:00–0:35:</strong> “My prototype asks when a decoder should request another label. It compares a drift-and-confidence trigger with no queries, periodic, random and confidence-only policies.”</p><p><strong>0:35–1:15:</strong> Show the schematic. Explain causal filtering, the completed trial window, three log-variance features and the fixed prefix reference.</p><p><strong>1:15–2:00:</strong> Replay a query. Prediction comes first; label reveal comes afterwards. Show the labels-before counter, the cap of 16 and an unqueried decision.</p><p><strong>2:00–2:35:</strong> Show frozen settings and held-out scores. “Thresholds came from participants 1–3; participants 4–9 were held out. The drift policy scores {dba:.1%}, requesting {dlabels:.2f} labels per session on average. Periodic scores {pba:.1%} with 16 labels.”</p><p><strong>2:35–3:00:</strong> Explain the perfect label oracle, the labelled historical-source assumption and why fewer label reveals do not prove less human calibration time.</p>
    <h2>Questions you should answer without reading a script</h2><ol><li>How does CSP differ from an electrode signal or a spatial pattern?</li><li>What does a covariance matrix summarize, and what does it leave out?</li><li>Why can whitening hurt a classifier?</li><li>Where can target labels enter each stage?</li><li>What changes if labels are delayed or occasionally wrong?</li><li>Why is confidence not the same as knowing the prediction is correct?</li><li>Why are 24 target sessions still only six held-out people?</li><li>Why are the 40 unlabelled prefix trials a real cost?</li><li>Which method would you choose if labels cost much more, and which actual evidence supports that choice?</li><li>What can you personally explain, edit and rerun?</li></ol>
    <h2>Feedback questions to bring to reviewers</h2><ul><li>Does the label-oracle simulation answer a useful calibration question, or should the next version simulate extra prompted trials?</li><li>Is the source-history assumption appropriate for the intended use?</li><li>What better comparator or artifact check would you add?</li><li>Does the participant-level evidence support the wording in the article?</li></ul><p>AI assisted the implementation and drafting. Review and understand the methods before presenting the work as your project. No expert review, TKS certification or personal learning outcome is implied by the completed software.</p>'''
    document("demo-and-learning.html", "Explain, demonstrate and defend your BCI project", "A short route from working software to a project you can discuss confidently.", learning)
    for filename in ["baseline-summary.csv", "alignment-summary.csv", "create-summary.csv"]:
        frame = {"baseline-summary.csv": means_b.reset_index(), "alignment-summary.csv": means_a,
                 "create-summary.csv": means_c.reset_index()}[filename]
        frame.to_csv(OUT / filename, index=False)
    shutil.copyfile(paths["create-evaluation"] / "participant_summary.csv", OUT / "create-participant-results.csv")
    document("index.html", "Your BCI Focus workspace", "The local experiments are complete. Start by understanding the results.",
        '<ul>' + ''.join(f'<li><a href="{file}">{title}</a></li>' for title,file in [
            ("Full research report", "research-report.html"),
            ("Iterate article draft", "iterate-article.html"), ("Create article draft", "create-article.html"),
            ("Demo script and learning checklist", "demo-and-learning.html")]) + '</ul><p>Open the dashboard using Start BCI Lab.command in the parent folder. The articles include their figures and sources and work as self-contained HTML files.</p>')
    print("Project materials ready:", OUT, flush=True)


if __name__ == "__main__":
    build()
