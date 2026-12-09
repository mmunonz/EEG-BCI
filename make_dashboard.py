"""Export the saved experiment results for GitHub and browser playback."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs"


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def build():
    evidence = json.loads((ROOT / "project/evidence.json").read_text())
    runs = {key: ROOT / path for key, path in evidence["result_runs"].items()}
    baseline = rows(runs["baseline"] / "scores.csv")
    alignment = rows(runs["alignment"] / "scores.csv")
    policies = rows(runs["create-evaluation"] / "scores.csv")
    traces = {}
    for row in policies:
        policy = row["policy"].lower().replace(" + ", "_").replace(" ", "_")
        folder = runs["create-evaluation"] / f"subject_{int(row['subject']):02d}" / row["session"]
        records = rows(folder / f"{policy}_{row['seed']}.csv")
        traces["|".join(row[key] for key in ("subject", "session", "policy", "seed"))] = [
            [int(record["predicted_class"]), int(record["instructed_class"]),
             round(float(record["right_hand_probability"]), 6), round(float(record["covariance_shift"]), 6),
             record["query"] == "True", int(record["labels_before"])]
            for record in records
        ]
    data = json.dumps(dict(baseline=baseline, alignment=alignment, policies=policies, traces=traces,
                           summary=evidence["create"], alignment_means=evidence["alignment"]),
                      separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "dashboard.html.template").read_text()
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(template.replace("{{DATA}}", data))
    stages = [
        ("Build", "How well does a decoder transfer to a later recording day?",
         "build-results.png", "Balanced accuracy by participant for both decoders.",
         "[Build article](project/build-article.md) · [Saved runs](results/baseline/)"),
        ("Iterate", "Does alignment help when the label budget is fixed?",
         "iterate-results.png", "At 32 labels, alignment lowered mean balanced accuracy by 2.58 percentage points.",
         "[Alignment write-up](project/iterate-article.md) · [Saved runs](results/alignment/)"),
        ("Create", "When should the decoder request another label?",
         "create-results.png", "Six held-out participants, with four target sessions per participant.",
         "[Create write-up](project/create-article.md) · [Saved runs](results/create-evaluation/)"),
    ]
    markdown = [
        "# EEG BCI dashboard",
        "Recorded left- and right-hand motor imagery across sessions.",
        "### Interactive version\n\n[Open the dashboard file](docs/index.html) and click **Download raw file**. "
        "Open the saved HTML file to filter by participant or replay saved predictions. "
        "It runs offline and needs no Python installation.",
    ]
    for name, question, image, alt, links in stages:
        markdown.extend([f"## {name}\n\n{question}", f"![{alt}](project/{image})", links])
        if name == "Create":
            summary = ["| Policy | Balanced accuracy | Mean labels per session |",
                       "| --- | ---: | ---: |"]
            summary.extend(f"| {row['policy']} | {row['balanced_accuracy']:.2%} | {row['labels_requested']:.2f} |"
                           for row in evidence["create"])
            markdown.append("\n".join(summary))
    markdown.append("These experiments replay public EEG recordings. Label requests reveal existing trial labels in the simulation.")
    (ROOT / "DASHBOARD.md").write_text("\n\n".join(markdown) + "\n")


if __name__ == "__main__":
    build()
