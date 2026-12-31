#!/usr/bin/env python3
"""Export reviewed tracked source, never canonical Git objects. Does not push."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    dest = a.destination.resolve()
    def git(*args):
        return subprocess.run(["rtk", "proxy", "git", "-C", str(root), *args], capture_output=True, check=True).stdout
    if git("status", "--porcelain").strip():
        raise SystemExit("Commit reviewed canonical changes first")
    if dest == root or root.is_relative_to(dest):
        raise SystemExit("Publication must use a separate directory")
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".git").exists():
        rem = subprocess.run(["rtk","proxy","git","-C",str(dest),"remote","get-url","origin"],capture_output=True,text=True)
        if rem.returncode or rem.stdout.strip() != "https://github.com/Sharvil9/fine-tuning-small-local-language-models.git":
            raise SystemExit("Unexpected publication remote")
        if (dest / ".git/objects/info/alternates").exists():
            raise SystemExit("Object alternates forbidden")
    paths = git("ls-files", "-z").decode().split("\0")[:-1]
    emails = set(git("log", "--format=%ae%n%ce").decode().splitlines())
    noreply = "92010337+Sharvil9@users.noreply.github.com"
    private = [e for e in emails if not e.endswith("@users.noreply.github.com")]
    mapping = []
    for name in paths:
        src = root / name
        if src.is_symlink() or name.startswith((".git/","models/","data/raw/","data/processed/")) or src.suffix in {".safetensors",".gguf",".pt",".pth",".ckpt"}:
            raise SystemExit("Forbidden publication path: " + name)
        raw = src.read_bytes()
        try:
            text = raw.decode()
        except UnicodeDecodeError:
            if src.suffix != ".jpg":
                raise SystemExit("Unreviewed binary: " + name)
            data = raw
        else:
            text = text.replace(str(root), "${PROJECT_ROOT}")
            text = re.sub(r"/Users/[A-Za-z0-9_.-]+", "${HOME}", text)
            for email in private:
                text = text.replace(email, noreply)
            data = text.encode()
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        mapping.append({"path":name,"canonical_sha256":hashlib.sha256(raw).hexdigest()})
    # Repository-relative binding keeps inventory checks without disclosing host paths.
    manifest = dest / "evidence/gemma-model-provenance-20261106.json"
    obj = json.loads(manifest.read_text())
    obj["model_dir"] = "models/gemma-3-text-4b-it-4bit"
    manifest.write_text(json.dumps(obj,indent=2)+"\n")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    runtime = dest / "src/project01/intent_slots.py"
    t = runtime.read_text().replace("edbf85f9d739fdb89e878eb9341cdd788d2005e11926d9fdbfc57e6ffc882d84", manifest_sha)
    runtime.write_text(t)
    runtime_sha = hashlib.sha256(runtime.read_bytes()).hexdigest()
    lab = dest / "src/project01/adaptation_lab.py"
    lab.write_text(lab.read_text().replace("fde5a1ba8b93ada045e81d494b3aee8e9740c3e9f646a96bed21aac01a60e2f1", runtime_sha))
    readme = dest / "README.md"
    readme.write_text("# Public publication snapshot\n\nThis independent public history begins with a reviewed snapshot of an existing\nlocally developed project. Original private Git history is not included.\nOriginal code is MIT; third-party material keeps its own terms. See\n[publication notes](PUBLICATION-NOTES.md) and [notices](THIRD_PARTY_NOTICES.md).\nFunctionGemma reminder specialization is an incomplete experiment: the M22\ncompatibility smoke failed after two valid LoRA updates. No pilot or paired\nquality result is available. See evidence/m22-functiongemma.md.\n\n" + readme.read_text())
    (dest / "PUBLICATION-NOTES.md").write_text("""# Publication and future updates

Canonical original history and assets remain local. This repository has an
independent initial snapshot, with no original Git objects, refs or alternates.
PUBLICATION.json maps the canonical source commit and each canonical/public file
hash. Replaced host paths and personal emails do not change numerical results.
Original historical checksums refer to the original private artifacts, not their
sanitized derivatives. Do not substitute public hashes into historical claims.

The public base provenance is a labeled derivative: model_dir is repository-
relative. Run the CLI/API/Lab from this source root with separately acquired
pinned assets. The only runtime changes are the manifest hash pin and Lab's
matching runtime hash pin. Prompt, decoding and scoring algorithms are unchanged.
Canonical frozen benchmark replay requires original canonical sources/artifacts;
public sanitized launch records are evidence, not promises of identical hashes.

Future updates: commit reviewed canonical work locally; invoke
`rtk proxy python3 scripts/prepare_public_snapshot.py DESTINATION` from the
canonical checkout against this separate public checkout; review its complete
staged diff, PUBLICATION.json and privacy scan; commit incremental meaningful
changes here with GitHub no-reply metadata; normal non-force push main. Never
add this public remote to the canonical repository or copy its .git directory.
The exporter does not delete stale files: review tracked deletions explicitly
before publishing, and never stage ignored local model assets. No automatic push.
Source publication is not an off-device backup of excluded trained adapters.
""")
    for item in mapping:
        item["public_sha256"] = hashlib.sha256((dest/item["path"]).read_bytes()).hexdigest()
        item["changed_for_publication"] = item["canonical_sha256"] != item["public_sha256"]
    (dest/"PUBLICATION.json").write_text(json.dumps({"canonical_commit":git("rev-parse","HEAD").decode().strip(),"publication_history":"independent reviewed snapshot, never canonical refs","files":mapping},indent=2)+"\n")
    print(json.dumps({"files":len(mapping),"redacted_files":sum(x["changed_for_publication"] for x in mapping),"runtime_sha256":runtime_sha}))


if __name__ == "__main__":
    main()
