"""Download the existing Roboflow YOLO source without the OpenCV-dependent SDK."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import urlopen
import zipfile
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def extract_archive(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            resolved = (target / member.filename).resolve()
            if (
                not resolved.is_relative_to(target)
                or (member.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe ZIP member")
        z.extractall(target)


def fetch(url):
    if urlparse(url).scheme != "https":
        raise ValueError("Download URLs must use HTTPS")
    for attempt in range(4):
        try:
            return urlopen(url, timeout=120)
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(
                    f"Download HTTP {exc.code}; check access and dataset export"
                ) from None
        except (URLError, TimeoutError):
            pass
        time.sleep(2**attempt)
    raise RuntimeError("Download failed after four attempts")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", default="hello-og")
    p.add_argument(
        "--project", default="helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn"
    )
    p.add_argument("--version", type=int, default=1)
    p.add_argument(
        "--url", help="HTTPS YOLO ZIP export URL; prefer env DATASET_URL for secret URLs"
    )
    p.add_argument("--zip", type=Path, help="Use a previously downloaded ZIP")
    p.add_argument("--output", type=Path, default=ROOT / "data/raw/hello-og-helmet-safety")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    if args.output.exists():
        p.error("Output already exists; use a new --output directory")
    url = args.url or os.getenv("DATASET_URL")
    if not args.zip and not url:
        key = os.getenv("ROBOFLOW_API_KEY")
        if not key:
            p.error("Set ROBOFLOW_API_KEY in .env, DATASET_URL, or provide --zip")
        endpoint = "https://api.roboflow.com/" + "/".join(
            map(
                lambda s: quote(str(s), safe=""),
                [args.workspace, args.project, args.version, "yolov8"],
            )
        )
        with fetch(endpoint + "?" + urlencode({"api_key": key})) as response:
            payload = json.load(response)
        url = payload.get("export", {}).get("link")
        if not url:
            p.error("YOLOv8 export is not ready; generate/export the version in Roboflow first")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        temp = Path(temp)
        archive = args.zip
        if archive is None:
            archive = temp / "source.zip"
            with fetch(url) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        extracted = temp / "extracted"
        extract_archive(archive, extracted)
        if not (extracted / "data.yaml").exists():
            p.error("Expected data.yaml at ZIP root")
        (extracted / "download.json").write_text(
            json.dumps(
                {
                    "workspace": args.workspace,
                    "project": args.project,
                    "version": args.version,
                    "sha256": digest,
                },
                indent=2,
            )
        )
        extracted.rename(args.output)
    print(f"Dataset saved to {args.output}")


if __name__ == "__main__":
    main()
