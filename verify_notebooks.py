"""Execute selected notebooks while retaining the full-project latest pointers."""
import lab
import argparse
import nbformat
from nbclient import NotebookClient

parser = argparse.ArgumentParser()
parser.add_argument("names", nargs="+")
args = parser.parse_args()
pointers = {kind: (lab.RESULTS / kind / "latest.json").read_bytes()
            for kind in ["baseline", "alignment", "create-evaluation"]
            if (lab.RESULTS / kind / "latest.json").exists()}
try:
    for name in args.names:
        path = lab.ROOT / "notebooks" / name
        book = nbformat.read(path, as_version=4)
        NotebookClient(book, timeout=300, kernel_name="bci-focus",
                       resources={"metadata": {"path": str(lab.ROOT)}}).execute()
        destination = lab.ROOT / "notebooks" / "executed" / path.name
        nbformat.write(book, destination)
        print("Executed without errors:", name, flush=True)
finally:
    for kind, content in pointers.items():
        (lab.RESULTS / kind / "latest.json").write_bytes(content)
