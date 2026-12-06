import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "raw" / "hello-og-helmet-safety"

load_dotenv(ROOT / ".env")
api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key=api_key)
project = rf.workspace("hello-og").project(
    "helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn"
)
project.version(1).download("yolov8", location=str(DATASET_DIR))