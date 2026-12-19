"""Download every source dataset at a pinned commit into data/raw/ (gitignored).

Usage (repo root):  .venv/Scripts/python.exe -I scripts/download_data.py
Re-running is cheap: files already in the HF cache are reused. Prints file names and sizes only.
"""
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

RAW = Path("data/raw")

# repo id -> (revision, allow_patterns). Revisions are full commit SHAs where the repo has data
# on main; HateXplain only has a loading script on main, so its auto-converted parquet branch is
# used and resolved to a commit SHA at download time (recorded in data/raw/manifest.json).
SOURCES = {
    "google/civil_comments": ("f2970eb3a5", ["data/*.parquet", "README.md"]),
    "Hate-speech-CNERG/hatexplain": ("refs/convert/parquet", ["plain_text/*/*.parquet"]),
    "thesofakillers/jigsaw-toxic-comment-classification-challenge": ("50f3c926ec", ["train.csv", "test.csv", "test_labels.csv", "README.md"]),
    "PritRai75/youtube-spam-collection-audited": ("984d1542f2", ["data/*.csv", "README.md"]),
    "ucirvine/sms_spam": ("cae486f927", ["plain_text/*.parquet", "README.md"]),
}


def main() -> None:
    api = HfApi()
    manifest = {}
    for repo, (rev, patterns) in SOURCES.items():
        info = api.dataset_info(repo, revision=rev)  # resolves short SHAs and branches to a full SHA
        dest = RAW / repo.replace("/", "__")
        snapshot_download(repo, repo_type="dataset", revision=info.sha, allow_patterns=patterns, local_dir=dest)
        files = {str(p.relative_to(dest)).replace("\\", "/"): p.stat().st_size
                 for p in sorted(dest.rglob("*")) if p.is_file() and ".cache" not in p.parts}
        manifest[repo] = {"revision_requested": rev, "commit": info.sha, "files": files}
        print(f"{repo:62} {info.sha[:10]}  {sum(files.values()) / 1e6:7.1f} MB  {len(files)} files")
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
