# Can yesterday’s brain-signal decoder work today?


### I tested two EEG decoding pipelines across recording days. The average score hid how differently they worked for individual people.

![Motor and parietal cortex artwork](https://cdn-images-1.medium.com/max/1600/1*Zj-okJBbD8RnQst3VahAow.jpeg)

*Detail from Self Reflected, by Greg Dunn and Brian Edwards. [Artist gallery](https://www.gregadunn.com/self-reflected/self-reflected-gallery/).*

For one participant, my decoder correctly classified **139 out of 144 trials** from a later recording day.

For another, the same pipeline correctly classified **78 out of 144**.

That is 96.5% versus 54.2%. Same preprocessing. Same model settings. Same task.

The difference is what this Build investigates.

In my [Learn article](https://medium.com/@mmunonz/why-a-bci-trained-today-can-fail-tomorrow-3fff4e6b298d), I explored why brain–computer interfaces can struggle when recordings change between sessions. For my Build, I wanted to turn that question into an experiment I could inspect and repeat.

> How well can an EEG decoder trained on one recording day classify imagined movements on a later day, without recalibration?

## Building it without a headset

My school does not have a BCI headset, so I used public EEG recordings from BCI Competition IV dataset 2a.

The dataset contains recordings from nine participants across two sessions on different days. Participants followed cues to imagine movements. I used the left- and right-hand imagery trials, giving me 144 examples per participant per session. The recordings include 22 EEG channels sampled at 250 Hz. [Original dataset description](https://www.bbci.de/competition/iv/desc_2a.pdf).

Each example therefore has a known instructed task. The decoder’s job is to use the recorded EEG to predict which of those two tasks was prompted.

Public recordings let me build and evaluate the decoding software on my laptop. They also give the experiment a clear boundary. Every prediction comes from an existing recording.

![BCI processing and feedback schematic](https://cdn-images-1.medium.com/max/1600/1*p6PzyuFhxfJ34E39cZETgQ.png)

*Xiao and Fang (2021), Figure 1. The Build evaluates the recorded-data decoding stages. [Source](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.655599/full).*

## Starting from an established workflow

I based the Build on MOABB’s cross-session motor-imagery example, which compares two approaches.

- Common spatial patterns followed by linear discriminant analysis, or **CSP + LDA**.
- Covariance matrices mapped into a tangent space, followed by **logistic regression**.

MOABB provides a common framework for loading BCI datasets and evaluating decoding pipelines. Its example gave me an established starting point for the comparison. [MOABB cross-session example](https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html).

I preserved and executed the official example separately. I then built a chronological extension that always trains on the earlier session and tests on the later one.

For that extension, I used an **8–30 Hz frequency band**, a window from **0.5 to 3.5 seconds after the imagery cue**, and per-trial mean centering. I also increased logistic regression’s maximum number of iterations to 1,000.

These choices define the experiment reported here. They differ from the official example’s defaults.

## Turning EEG into something a classifier can use

A three-second EEG window contains thousands of values across the electrodes. Both pipelines reduce that window to features that a classifier can work with.

### The CSP pipeline learns combinations of electrodes.

A spatial filter takes a weighted combination of the channel signals. CSP learns filters that emphasize differences in signal variance between the two classes.

I used eight CSP components. Their log-power features then entered LDA, which learns a linear decision boundary between left- and right-hand imagery. The spatial filters and classifier were fitted using the earlier session’s labelled trials. [MNE’s CSP documentation](https://mne.tools/stable/generated/mne.decoding.CSP.html).

### The second pipeline summarizes relationships between channels.

For each trial, it calculates a covariance matrix. The diagonal entries describe how much each channel varies. The other entries describe how pairs of channels vary together.

The pipeline maps these matrices into tangent-space features around a reference learned from the training data. Logistic regression then uses those features to predict the class.

The two approaches give me different ways to represent the same EEG window.

## Keeping the later day out of training

For each participant, the split was straightforward.

> Earlier session → fit the model → later session → score the predictions

Each decoder trained on 144 trials and was evaluated on the other 144. No later-session labels were used to fit the model, and I kept the model settings fixed across all nine participants.

The learned CSP filters and tangent-space reference also stayed inside the training split. Fitting those transforms on the complete dataset would allow information from the evaluation session to influence the model.

I retained the trials returned by the loading pipeline and applied no additional artifact rejection. That decision matters because unwanted signals can affect both the features and the resulting scores.

## What happened on the later day?

I reported two metrics.

**Balanced accuracy** averages the fraction of correctly classified trials within each class. Here, each test session contains equal numbers of left- and right-hand trials, so it also equals ordinary accuracy.

**ROC-AUC** measures how well the model’s continuous scores rank the two classes across decision thresholds. An AUC of 0.90 does not mean 90% of the individual predictions were correct.

Across all nine participants, **CSP + LDA reached 77.5% mean balanced accuracy and 0.841 mean ROC-AUC**. The covariance → tangent space → logistic regression pipeline reached **78.5% and 0.867**, respectively.

The covariance-based pipeline had the higher mean score. The individual results show why that is only part of the story.

![Later-session balanced accuracy across nine participants](build-results.png)

*Figure generated from the saved Build results.*

| Participant | CSP + LDA | Covariance + tangent space + LR |
| --- | --- | --- |
| 1 | 87.5% | 93.1% |
| 2 | 54.2% | 54.2% |
| 3 | 93.8% | 92.4% |
| 4 | 75.7% | 75.7% |
| 5 | 56.9% | 65.3% |
| 6 | 74.3% | 70.8% |
| 7 | 75.7% | 70.1% |
| 8 | 96.5% | 97.2% |
| 9 | 83.3% | 87.5% |

*Balanced accuracy. Each participant contributes equally to the mean.*

Participant 8 performed strongly with both methods. Participant 2 remained close to the 50% chance expectation with both.

The covariance pipeline improved participant 5’s score from 56.9% to 65.3%. For participants 6 and 7, CSP + LDA performed better.

A higher average therefore did not translate into a better result for every person.

## Making the results inspectable

I also built a local dashboard around the experiment.

It lets me inspect recorded EEG trials, compare the two recording sessions, replay saved predictions and reveal the instructed task. The results view includes confusion matrices and CSP spatial patterns.

![Participant 2 CSP and LDA confusion matrix](https://cdn-images-1.medium.com/max/1600/1*DgYvp3mRMqkHKQIhjor7UQ.png)

*Confusion matrix generated from the 144 saved later-session predictions.*

Each experiment saves its scores, predictions, split indices, settings and software versions. This makes it possible to trace a number in the article back to the run that produced it.

## What the experiment establishes

The result is that cross-session performance varied substantially between participants under this fixed setup.

It leaves the cause of that variation open. A weak score could involve the participant’s imagery patterns, recording conditions, artifacts, model choices or several factors together.

The experiment also needs a matched within-day comparison before I can quantify a decline between recording days. Testing an earlier-session model on a later session measures transfer performance. Measuring how much performance changed requires a suitable reference score.

Finally, the preprocessing here is offline. A live implementation would need its own evaluation of filtering, timing and interaction with the user.

## Where the Build leads next

This Build gives me a baseline for testing adaptation.

The next question is whether a small amount of data from the new session can improve decoding. I can reserve an initial adaptation period, compare methods at the same label budget, and evaluate them on the same later trials.

The strongest result from this stage is the spread between people. A decoder can score above 90% for several participants while giving another participant a result close to chance.

That makes participant-level evaluation central to the rest of my project.

---

*Built with MOABB, MNE, pyRiemann and scikit-learn. The official example is credited to Alexandre Barachant and Sylvain Chevallier. AI tools assisted the implementation and drafting.*

*The experiment uses public recordings credited to the dataset authors. The numerical results and experiment figures shown here were generated by this project.*

## References

- [BCI Competition IV — dataset 2a description](https://www.bbci.de/competition/iv/desc_2a.pdf)
- [MOABB — Cross-Session Motor Imagery example](https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html)
- [Jayaram and Barachant — MOABB: trustworthy algorithm benchmarking for BCIs](https://doi.org/10.1088/1741-2552/aadea0)
- [MNE — Common Spatial Patterns documentation](https://mne.tools/stable/generated/mne.decoding.CSP.html)

