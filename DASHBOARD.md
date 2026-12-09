# EEG BCI dashboard

Recorded left- and right-hand motor imagery across sessions.

### Interactive version

[Open the dashboard file](docs/index.html) and click **Download raw file**. Open the saved HTML file to filter by participant or replay saved predictions. It runs offline and needs no Python installation.

## Build

How well does a decoder transfer to a later recording day?

![Balanced accuracy by participant for both decoders.](project/build-results.png)

[Build article](project/build-article.md) · [Saved runs](results/baseline/)

## Iterate

Does alignment help when the label budget is fixed?

![At 32 labels, alignment lowered mean balanced accuracy by 2.58 percentage points.](project/iterate-results.png)

[Alignment write-up](project/iterate-article.md) · [Saved runs](results/alignment/)

## Create

When should the decoder request another label?

![Six held-out participants, with four target sessions per participant.](project/create-results.png)

[Create write-up](project/create-article.md) · [Saved runs](results/create-evaluation/)

| Policy | Balanced accuracy | Mean labels per session |
| --- | ---: | ---: |
| No queries | 81.77% | 0.00 |
| Periodic | 82.39% | 16.00 |
| Random | 82.08% | 16.00 |
| Confidence | 82.15% | 11.04 |
| Drift + confidence | 81.84% | 0.42 |

These experiments replay public EEG recordings. Label requests reveal existing trial labels in the simulation.
