"""Finish the first evaluation after the in-progress dataset preparation."""
import time
import lab
import create_lab

deadline = time.monotonic() + 900
while not all(create_lab.cache_file(s).exists() for s in range(1, 10)):
    if time.monotonic() > deadline:
        raise TimeoutError("Dataset preparation is taking longer than expected. Check logs/create-prepare.log.")
    time.sleep(1)
print("All dataset-2b participants are cached; starting frozen evaluation.", flush=True)
folder, scores = create_lab.run_evaluation(progress=lambda s: print(s, flush=True))
print(scores.groupby("policy")[["balanced_accuracy", "labels_requested"]].mean().to_string(), flush=True)
print("Saved:", folder, flush=True)
from make_project_materials import build
build()
