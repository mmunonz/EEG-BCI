# I aligned EEG across days. The decoder did not reliably improve.

Martín Muñoz · TKS Focus

Iterate · a fixed-prefix comparison across calibration budgets

Whitening a signal sounds like a clean fix: make recordings from different days look more alike, then reuse the decoder. The numbers here make that story less comfortable.

With 32 labelled new-session prefix trials, adding Euclidean alignment changed mean balanced accuracy by **-2.58 percentage points** compared with the same CSP + LDA pipeline without alignment. In this setting, matching average covariance did not reliably improve classification.

## A comparison with a fixed test set

This experiment used the same nine dataset-2a participants as the Build. For each person, the earlier session supplied 144 labelled left/right trials. The first 40 trials from the later session formed a fixed adaptation prefix. The remaining 104 trials formed the test set for every method and every budget.

The label budgets were 0, 4, 8, 16 and 32, always taking the first trials chronologically from that prefix. A budget of zero still includes labelled earlier-session data and 40 unlabelled new-session trials. It is not a decoder trained without labels, and the prefix is not free.

## What alignment actually changes

For a set of trials, the algorithm averages their covariance matrices to obtain a reference R. It transforms each EEG matrix X into R<sup>−1/2</sup>X. In plain terms, it rescales and mixes channels so the average covariance of the reference data becomes approximately the identity matrix.

The source reference uses source trials only. The target reference uses the 40-trial unlabelled prefix only. Test trials never enter either estimate. The implementation checks the identity result numerically and saves all split indices. This follows the basic Euclidean-alignment idea from [He and Wu](https://doi.org/10.1109/TBME.2019.2913914), adapted here to this within-person, cross-session comparison.

Both aligned and unaligned versions use CSP + LDA with the same settings and permitted labelled examples. This keeps the comparison focused on the extra alignment transform.

![Calibration-budget curves and individual alignment effects at 32 labels](iterate-results.png)

*Both methods use the same 40-trial adaptation prefix and the same 104 later test trials per participant. All nine participants are retained.*

## The whole curve matters

| target_labels | method | roc_auc | balanced_accuracy |
| --- | --- | --- | --- |
| 0 | CSP + LDA | 0.828 | 0.756 |
| 0 | EA + CSP + LDA | 0.825 | 0.757 |
| 4 | CSP + LDA | 0.827 | 0.759 |
| 4 | EA + CSP + LDA | 0.823 | 0.760 |
| 8 | CSP + LDA | 0.831 | 0.763 |
| 8 | EA + CSP + LDA | 0.822 | 0.752 |
| 16 | CSP + LDA | 0.829 | 0.771 |
| 16 | EA + CSP + LDA | 0.821 | 0.748 |
| 32 | CSP + LDA | 0.840 | 0.792 |
| 32 | EA + CSP + LDA | 0.835 | 0.766 |

The mean effect near zero labels was small. At larger budgets, the aligned pipeline performed worse on average. Individual participants did not all respond in the same direction. The results are exploratory: a participant-1 pilot had already been examined before this full nine-person extension, so this is not a fresh confirmatory holdout.

## Why a reasonable idea can lose

Whitening aligns an average statistical summary. Classification depends on how the two classes differ. Equal average covariance does not guarantee that the class-specific patterns line up, or that a noisy prefix provides a useful reference. These are possible explanations to investigate, not mechanisms established by this result.

A short prefix, a fixed frequency band and retained artifacts may all matter. Trying many alternatives and reporting only the winner would turn the test set into a tuning set. This version therefore keeps the declared settings and the disappointing scores.

## The next question became more specific

Instead of assuming adaptation always helps, the Create asks when to request a new label. A covariance-shift signal might help identify a change, but it still needs to beat a simple schedule. The next prototype tests that claim against periodic, random and confidence-only querying.

All Iterate filtering is offline. Prefix-only fitting protects the model boundary; it does not by itself establish the timing or signal values of a live causal filter.

## Sources

1. [Brunner et al. — original dataset 2a description](https://www.bbci.de/competition/iv/desc_2a.pdf)
2. [He & Wu (2020) — Euclidean alignment](https://doi.org/10.1109/TBME.2019.2913914)
3. [Official MOABB cross-session example](https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html)
