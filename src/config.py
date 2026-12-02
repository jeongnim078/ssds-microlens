"""공통 경로·설정. 로컬(Windows/Mac)과 Kaggle 모두에서 그대로 동작.

로컬:  microlens_dataset/ 폴더가 프로젝트 루트. 원본 파일은 루트에, 결과는 data/processed, results/
Kaggle: 원본은 /kaggle/input/ 아래 어디에 있든 파일 이름으로 찾아감. 결과는 /kaggle/working/
        (커버 zip은 Kaggle이 자동으로 풀어 폴더가 되어 있어도 됨)
"""
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
IS_KAGGLE = Path("/kaggle/input").exists()

if IS_KAGGLE:
    RAW = Path("/kaggle/input")
    OUT_ROOT = Path(os.environ.get("SSDS_OUT", "/kaggle/working"))
else:
    RAW = ROOT
    OUT_ROOT = Path(os.environ.get("SSDS_OUT", ROOT))

PROCESSED = OUT_ROOT / "data" / "processed"
RESULTS = OUT_ROOT / "results"
PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def find_file(name: str, max_depth: int = 4) -> Path:
    """RAW 아래에서 파일 이름으로 찾기 (얕은 곳부터). 못 찾으면 RAW/name 반환."""
    direct = RAW / name
    if direct.exists():
        return direct
    for depth in range(1, max_depth + 1):
        hits = sorted(RAW.glob("/".join(["*"] * depth) + "/" + name))
        if hits:
            return hits[0]
    return direct


F_LIKES_VIEWS = find_file("MicroLens-100k_likes_and_views.txt")
F_TITLES = find_file("MicroLens-100k_title_en.csv")
F_CATEGORIES = find_file("tags_to_summary.csv")
F_PAIRS = find_file("MicroLens-100k_pairs.csv")
F_COVERS_ZIP = find_file("MicroLens-100k_covers.zip")
F_FEATURES_ZIP = find_file("extracted_modality_features.zip")

FEATURE_FILES = {
    "text_bge": "MicroLens-100k_title_en_text_features_BgeM3",
    "image_clip": "MicroLens-100k_image_features_CLIPRN50",
    "video_mae": "MicroLens-100k_video_features_VideoMAE",
}

# 분석 설정
SEED = 42
MIN_CATEGORY_SIZE = 30          # 이보다 영상 수가 적은 카테고리는 'Minor(<30)'로 병합
EXCLUDE_LIKES_GT_VIEWS = True   # 좋아요 > 조회수인 영상은 제외 (현재 0개)
