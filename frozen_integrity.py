"""Guard both experiment modules against their pre-evaluation code records."""
import hashlib
import json
import lab
import create_lab


def check():
    path = lab.ROOT / "protocols" / "create-v1-frozen.json"
    frozen = json.loads(path.read_text())
    development = lab.ROOT / frozen["development_run"]
    manifest = json.loads((development / "manifest.json").read_text())
    expected_lab = manifest["code_sha256"]
    for file, expected in [("lab.py", expected_lab), ("create_lab.py", frozen["create_code_sha256"])]:
        if hashlib.sha256((lab.ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{file} changed since development/freeze. Keep this evidence and declare a new experiment version.")
    if create_lab.digest(create_lab.PROTOCOL) != frozen["protocol_sha256"]:
        raise ValueError("The frozen protocol changed.")
    return {"lab.py":expected_lab, "create_lab.py":frozen["create_code_sha256"]}
