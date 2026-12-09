# When should an EEG decoder ask for another label?

Martín Muñoz · TKS Focus

Create · a recalibration adviser tested against simple querying schedules

If an EEG decoder is uncertain, should it ask for another labelled example? It is tempting to say yes whenever the signal changes. That is a testable idea, and a regular schedule is a surprisingly important comparison.

In the held-out evaluation here, the drift-and-confidence policy reached **81.8% balanced accuracy**, while requesting an average of **0.42 labels per target session**. Periodic querying reached **82.4%** with 16 requests. The difference was 0.55 percentage points lower for the drift policy. These are different label costs, so neither number alone establishes a better system.

The essential comparison is also the simplest one: asking for no labels at all reached 81.8%. The drift trigger made only 10 requests across 24 target sessions and changed balanced accuracy by +0.07 percentage points. It mostly stayed quiet. This version does not show clear added value from the detector over leaving the decoder alone.

## The prototype

The Create is a local recalibration adviser, built around public recorded EEG rather than a headset. It predicts left- versus right-hand imagery, tracks a simple signal-shift score and decides whether to reveal that trial’s known task label. If it asks, the label is used to update the decoder for later trials.

![EEG to features to prediction to label request to later model update](adviser-schematic.png)

*Processing order in the Create prototype. This is an explanatory diagram of the implementation.*

For this stage, the project uses dataset 2b, whose three EEG channels make a small inspectable decoder possible. Participants 1–3 supplied development data; settings were frozen before scoring participants 4–9. This is an internal participant holdout, not an independent clinical validation.

## Prediction has to happen first

The added filter is a causal 8–30 Hz Butterworth filter, implemented with SciPy’s second-order sections. Unlike a forward-backward filter, its output at a sample does not depend on later input samples. A test changes the future raw signal and checks that the earlier filtered samples stay identical.

Each prediction waits until the EEG window from 0.5 to 3.5 seconds after the cue has ended. There are no claims of an instantaneous response. The 40-trial unlabelled prefix defines a fixed target whitening reference. Three log-variance features then feed a shrinkage LDA classifier. Each earlier source session has its own alignment reference.

The model predicts, the policy decides whether to ask, and only then is the current label made available. Every trial stays in the score, even if its label was requested. Tests check that flipping the current hidden label cannot change its own prediction, and that changing future trials cannot change earlier decisions.

## What makes it ask?

The drift score measures how far the covariance of the latest eight aligned trials is from the prefix reference. It is the Euclidean norm of the logarithms of that covariance’s eigenvalues. A large score means the recent channel statistics differ from the reference; it does not prove that the decoder is wrong.

The combined policy asks only when the drift score exceeds its threshold and the model’s estimated confidence is below its threshold. Confidence is the larger of its two class probabilities, without a separate probability-calibration step.

The test sequence is divided into 16 consecutive blocks. A policy may request at most one label in each block. Periodic querying asks at the end of every block. Random querying chooses a point in each block using a fixed seed; three seeds are evaluated. Confidence-only and drift-plus-confidence policies may leave blocks unused.

This periodic schedule includes a request on the last scored trial. That label cannot improve another scored prediction in the same session. Earlier periodic timing is an untested alternative; the result applies to this declared schedule.

## A small development split, then frozen choices

Candidate drift thresholds were 0.5, 1 and 2. Confidence thresholds were 0.60 and 0.75. The selected settings maximized development balanced accuracy minus 0.1 times the requested-label fraction. That penalty is an explicit project design choice, not a measured human cost.

The frozen file records the development run, timestamp, protocol hash and experiment-code hash. The evaluation refuses silently changed experiment code. It selects confidence 0.60 for confidence-only querying, and confidence 0.75 with drift threshold 1.0 for the combined policy.

![Participant-level query-policy scores and accuracy versus requested labels](create-results.png)

*Held-out participants 4–9. Sessions are averaged within each participant; random seeds are averaged within each session. Triggered policies may request fewer labels than the cap. The right panel uses a zoomed vertical scale to show the small mean differences.*

## Results, including the simpler alternatives

| policy | roc_auc | balanced_accuracy | labels_requested | query_fraction |
| --- | --- | --- | --- | --- |
| No queries | 0.891 | 0.818 | 0.000 | 0.000 |
| Periodic | 0.891 | 0.824 | 16.000 | 0.147 |
| Random | 0.891 | 0.821 | 16.000 | 0.147 |
| Confidence | 0.891 | 0.821 | 11.042 | 0.104 |
| Drift + confidence | 0.891 | 0.818 | 0.417 | 0.004 |

Scores first average random seeds within a session, then sessions within a person, then the six people. This prevents hundreds of correlated trials from being described as hundreds of independent participants.

The paired drift-minus-periodic mean difference was -0.55 percentage points. A descriptive participant-resampling 95% bootstrap interval was [-1.04, -0.13] percentage points. With six people, that interval is imprecise and does not resolve general usefulness.

## The part the label budget leaves out

These labels already exist in a cued dataset. Revealing one after a prediction simulates a label oracle. It does not reproduce asking a person to perform an additional calibration trial. All earlier sessions are assumed to be labelled history, and each target session resets the learner and request budget.

The prefix still consumes 40 recorded trials. Dataset 2b also changes feedback conditions between sessions. A covariance change might reflect task conditions, artifacts or other factors; this experiment cannot identify the cause.

## What was built, and what remains open

The useful output is an inspectable prototype: every query and prediction is logged, simpler policies are included, hidden-label boundaries are tested and negative results remain visible. The next version should use more participants, report a label-cost frontier across several caps, and test feedback from a person instead of a perfect oracle. Any new policy choices need a new development/evaluation split.

## Sources

1. [Leeb et al. — original dataset 2b description](https://www.bbci.de/competition/iv/desc_2b.pdf)
2. [Jayaram & Barachant (2018) — MOABB](https://doi.org/10.1088/1741-2552/aadea0)
3. [He & Wu (2020) — Euclidean alignment](https://doi.org/10.1109/TBME.2019.2913914)
4. [SciPy — causal SOS filter implementation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html)
5. [scikit-learn — LDA and shrinkage](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html)
