"""Create an optional code/results bundle without recordings or installed libraries."""
import lab
from pathlib import Path
import zipfile


def package():
    destination = lab.ROOT / "BCI-Focus-code-results.zip"
    files = set()
    for pattern in ["*.py", "*.command", "README.md", "requirements*.txt", ".gitignore", "project-verification.json", ".streamlit/config.toml"]:
        files.update(lab.ROOT.glob(pattern))
    for name in ["project", "protocols", "notebooks", "reference"]:
        files.update(p for p in (lab.ROOT / name).rglob("*") if p.is_file() and ".ipynb_checkpoints" not in p.parts)
    for kind in ["baseline", "alignment", "create-development", "create-evaluation"]:
        folder = lab.latest_run(kind)
        if folder:
            files.update(p for p in folder.rglob("*") if p.is_file())
            files.add(folder.parent / "latest.json")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(files):
            archive.write(file, "BCI Focus Lab/" + str(file.relative_to(lab.ROOT)))
    print("Local bundle:", destination, "bytes:", destination.stat().st_size)


if __name__ == "__main__":
    package()
