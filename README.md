# EEG BCI · Can yesterday’s decoder work today?

Martín Muñoz’s TKS Focus project uses public EEG recordings to test whether a motor imagery decoder can tell imagined left and right hand movements apart on a later recording day.

**[Open the live dashboard](https://mmunonz.github.io/EEG-BCI/)** · **[View results on GitHub](DASHBOARD.md)**

The live dashboard has participant filters and trial replay. For offline use, download the [interactive HTML file](docs/index.html) from GitHub and open it in your browser. Run `python make_dashboard.py` to refresh the exports after updating the project results.

| Stage | What to open |
| --- | --- |
| Learn | [Why a BCI Trained Today Can Fail Tomorrow](https://mmunonz.substack.com/p/why-a-bci-trained-today-can-fail) |
| Build | [Build article](project/build-article.md) · [Forward-day notebook](notebooks/executed/02_Build_forward_day_baseline.ipynb) · [Saved results](results/baseline/) |
| Iterate | [Alignment article](project/iterate-article.md) · [Alignment notebook](notebooks/executed/03_Iterate_prefix_only_alignment.ipynb) |
| Create | [Recalibration article](project/create-article.md) · [Policy results](project/create-summary.csv) · [Adviser notebook](notebooks/executed/04_Create_recalibration_adviser.ipynb) |

The Build averaged **77.5% balanced accuracy** with CSP + LDA across nine people. At 32 new-session labels, adding Euclidean alignment lowered the mean by **2.6 percentage points**. The Create’s drift trigger averaged **81.8%**, close to the no-query baseline, while requesting **0.42 labels per session**.

![Balanced accuracy on the later recording day for nine participants and two decoders](project/build-results.png)

## Run the dashboard locally

From the repository folder, create an environment with Python 3.13 and install the dependencies. The lock file records the Mac environment used for the saved results. On other platforms, use `requirements.txt` if a locked dependency is unavailable.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m streamlit run app.py
```

Open [BCI Focus Lab](http://127.0.0.1:8501). **Results**, **Replay predictions**, **Create adviser**, and **Project materials** load the saved experiment outputs immediately. Preparing recordings enables the EEG plots and new experiment runs. On macOS, you can also double-click **Start BCI Lab.command** after installing dependencies.

## Download the EEG and repeat the experiments

```sh
python lab.py prepare --subjects 1 2 3 4 5 6 7 8 9
python create_lab.py prepare
python run_project.py
```

The preparation commands download public datasets 2a and 2b through MOABB. The downloaded signals and caches stay local. Subsequent runs use those caches, save new result folders, and reuse the frozen Create settings. To check just the included result files, run `python verify_project.py`.

## Notebooks

To run the notebooks, register the kernel in the project’s Jupyter folder and launch JupyterLab from the repository root:

```sh
python -m ipykernel install --sys-prefix --name bci-focus --display-name "BCI Focus Lab"
python -m jupyterlab
```

On macOS, **Open Notebooks.command** also starts JupyterLab after that kernel setup. The saved outputs are in [notebooks/executed](notebooks/executed). Work through the notebooks in this order:

- **01_Explore_real_EEG.ipynb:** understand recordings and labels.
- **00_Official_MOABB_reproduction.ipynb:** run the preserved official workflow, including both session directions.
- **02_Build_forward_day_baseline.ipynb:** run the declared chronological extension.
- **03_Iterate_prefix_only_alignment.ipynb:** compare alignment at fixed label budgets.
- **04_Create_recalibration_adviser.ipynb:** inspect queries and test information boundaries on a development participant.
- **05_Audit_the_complete_project.ipynb:** check the saved final evidence and frozen settings.

The notebook kernel is named **BCI Focus Lab**. A first notebook launch may print a local sign-in link in its Terminal window; use that link if Jupyter asks for a token. Keep that Terminal window open while working. Stop Jupyter with Control+C when finished.

## Data and protocol

**Dataset:** BCI Competition IV 2a / BNCI2014_001: nine participants, two sessions on different days, 22 EEG channels. Only instructed left/right hand imagery trials are used. The labels describe the cue/task, not verified unrestricted thought content.

**Core experiment:** 8–30 Hz filtering, 0.5–3.5 seconds after cue, per-trial mean centering. Both CSP+LDA and covariance/tangent-space/logistic regression train on day 1, test on day 2. Eight CSP components; LR max_iter=1000. Learned spatial transforms and tangent-space references are fitted on permitted training data only. Both ROC-AUC and balanced accuracy are named separately.

**Artifacts:** MOABB's default retain/ignore setting is used; no additional artifact rejection. This is recorded explicitly and may matter when interpreting failures. It does not reproduce the original competition's artifact-processing submission protocol.

**Alignment comparison:** first 40 eligible day-2 trials form the fixed adaptation prefix. Target label budgets: 0, 4, 8, 16, 32, selected chronologically with identical indices for each method. Both methods use the same remaining day-2 test trials. EA independently whitens source recordings with their source reference and target recordings with the unlabelled prefix reference. Relative eigenvalue floor: 1e-10 of the maximum eigenvalue. The zero-target-label condition still uses labelled source trials. No hyperparameters are selected using the target test set.

Build and Iterate use MOABB’s offline filtering. The alignment experiment is exploratory and evaluates decoding performance on recorded trials. Measurements of live control, clinical outcomes and calibration time would require a different study.

## Create: a recalibration adviser

**Question:** does a covariance-shift-and-confidence trigger provide a useful trade-off between decoding performance and requested labels, compared with no queries, periodic, random and confidence-only policies?

**Dataset:** BCI Competition IV 2b / BNCI2014_004, nine participants and five sessions, using only the three bipolar EEG channels C3, Cz and C4. No EOG channels enter the classifier. The first two sessions lack the feedback present in the later three; this is broader session shift, not an isolated electrode-placement experiment.

**Processing:** causal 8–30 Hz Butterworth filter using SciPy `sosfilt`, initial zero state per raw run. MOABB class annotations are already shifted to cue onset; epochs run from 0.5–3.5 seconds after that cue. Each prediction waits for its completed window. Each earlier source session is aligned separately. The first 40 unlabelled target trials provide the fixed target reference. Three log-variance features enter shrinkage LDA. All earlier sessions are assumed to have fully labelled historical data; each target-session evaluation resets the learner and label budget.

**Query rules:** at most one label per consecutive block, with 16 blocks and a cap of 16 labels per target session. Periodic requests at each block's end. Random chooses a position within each block, using seeds 17, 43 and 91. Confidence and drift/confidence can leave blocks unused. Each prediction and query decision happens before its label is accessed. Requested labels update only later predictions, and every test trial remains scored. The last periodic request cannot improve another scored trial in that target session; request timing is part of this particular baseline design.

**Selection and evaluation:** participants 1–3 are development; participants 4–9 are held out. The candidate grid, cost penalty and selection rule are in `protocols/create-v1.json`. `create-v1-frozen.json` records the selected settings, timestamp and experiment-code hash before held-out scores. The evaluation refuses changed code or settings. New exploratory changes need a separately declared version, rather than overwriting this evidence. This is an internal holdout in one public dataset, not external preregistration or clinical validation.

**Metrics:** balanced accuracy is primary. ROC-AUC, actual label counts and label fractions are also reported. Random seeds are averaged within each session, then sessions within each person, then people. No trial-level claim of independent sample size. Fewer labels revealed from a stored cued dataset do not establish fewer human calibration minutes. The 40-trial prefix is still an acquisition cost.

**Integrity checks:** run `.venv/bin/python -m unittest test_research_integrity`. Checks cover causal filtering, disjoint chronological splits, whitening, future perturbations, unrevealed labels, prediction-before-reveal, query caps and reproducible random selection.

## Project documents

[Project materials](project/) include the research report, Iterate and Create write-ups, a dashboard walkthrough, summary CSVs and figures. Download the HTML files and open them in a browser to see the embedded figures and references. [Saved results](results/) include the official reproduction and the final Build, Iterate and Create runs.

## Folders

- `data/`: public raw recordings downloaded through MOABB's provider.
- `cache/`: prepared left/right epochs and metadata; all nine participants can run offline once prepared.
- `results/`: per-run scores, predictions, plots, split audits, settings, code hash and environment.
- `reference/`: unmodified official MOABB example and source provenance.
- `notebooks/`: learning notebooks.
- `protocols/`: predeclared Create rules and frozen settings.
- `project/`: report, write-ups, dashboard walkthrough, figures and summary evidence.
- `logs/`: local dashboard logs.
- `.venv/`: isolated installed libraries.

The dashboard binds only to 127.0.0.1 and Streamlit usage telemetry is disabled. Original dataset files are kept locally; link to the dataset source rather than redistributing recordings in a public GitHub repository.

## Sources

- [Original dataset description](https://www.bbci.de/competition/iv/desc_2a.pdf)
- [BNCI repository and dataset terms](https://bnci-horizon-2020.eu/database/data-sets)
- [MOABB cross-session example](https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html)
- [MOABB software and citation guide](https://moabb.neurotechx.com/docs/)
- [He and Wu: Euclidean alignment](https://doi.org/10.1109/TBME.2019.2913914)
- [Original dataset 2b description](https://www.bbci.de/competition/iv/desc_2b.pdf)
- [Jayaram and Barachant: MOABB paper](https://doi.org/10.1088/1741-2552/aadea0)

The reference example is authored by Alexandre Barachant and Sylvain Chevallier and distributed under BSD-3-Clause. Its original source header is preserved. Cite the dataset and MOABB when sharing scientific results. The workflow's exact downloaded files and checksums are in `reference/provenance.json`.

AI tools assisted with the software implementation and documentation.
