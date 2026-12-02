"""2단계: 커버 이미지의 해석 가능한 특징 추출.

파트 1 — basic (CPU, 멀티프로세싱, 약 5~15분)
  cover_brightness   : 밝기 (HSV의 V 평균, 0~1)
  cover_saturation   : 채도 (HSV의 S 평균, 0~1)
  cover_colorfulness : 색채감 (Hasler–Süsstrunk 지표, 클수록 알록달록)
  cover_contrast     : 대비 (흑백 밝기의 표준편차, 0~1)
  cover_edge_density : 시각적 복잡도 (Canny 엣지 픽셀 비율, 0~1)
  cover_n_faces      : 검출된 얼굴 수 (OpenCV Haar, 실사 정면 얼굴 기준)
  cover_has_face     : 얼굴 1개 이상 (0/1)
  cover_face_area    : 가장 큰 얼굴의 면적 비율 (0~1)
  cover_width, cover_height

파트 2 — text (GPU, EasyOCR 글자 검출만 사용, GPU 2개면 자동 분할)
  cover_text_area    : 글자(자막·제목 텍스트) 영역이 이미지에서 차지하는 비율 (0~1)
  cover_n_text_boxes : 검출된 글자 덩어리 수
  cover_has_text     : 글자 영역 1% 이상 (0/1)

실행 (Kaggle 노트북 셀):
  !pip install -q easyocr              # text 파트에만 필요 (인터넷 ON)
  !python src/02_cover_features.py --part basic
  !python src/02_cover_features.py --part text --gpus 0,1
  !python src/02_cover_features.py --part merge
  (한 번에: --part all --gpus 0,1)
테스트:  --limit 200  (앞 200장만)

결과:  data/processed/cover_basic.csv, cover_text.csv, cover_features.csv
       results/02_cover_features_summary.txt
한계:  Haar 얼굴 검출기는 실사 정면 얼굴용이라 애니메이션·게임 캐릭터 얼굴은 잘 못 잡음 (보고서에 기술)
"""
import argparse
import io
import os
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROCESSED, RESULTS, RAW, F_COVERS_ZIP

# --------------------------------------------------------------------- 커버 위치 찾기
def locate_covers():
    """('zip', 경로) 또는 ('dir', 폴더) 반환. Kaggle은 zip을 자동으로 풀어 폴더로 만들기도 함."""
    if F_COVERS_ZIP.exists() and F_COVERS_ZIP.is_file():
        return "zip", F_COVERS_ZIP
    for depth in range(0, 6):
        pattern = "/".join(["*"] * depth + ["1.jpg"]) if depth else "1.jpg"
        for hit in RAW.glob(pattern):
            if (hit.parent / "2.jpg").exists():
                return "dir", hit.parent
    sys.exit("커버 이미지를 찾지 못했습니다. MicroLens-100k_covers.zip 또는 풀린 폴더를 확인하세요.")


SRC_KIND, SRC_PATH = locate_covers()
_zip = None


def read_bytes(vid: int) -> bytes:
    global _zip
    if SRC_KIND == "dir":
        return (SRC_PATH / f"{vid}.jpg").read_bytes()
    if _zip is None:
        _zip = zipfile.ZipFile(SRC_PATH)
        global _zip_names
        _zip_names = {Path(n).name: n for n in _zip.namelist() if n.lower().endswith(".jpg")}
    return _zip.read(_zip_names[f"{vid}.jpg"])


def all_ids():
    if SRC_KIND == "dir":
        ids = [int(p.stem) for p in SRC_PATH.glob("*.jpg") if p.stem.isdigit()]
    else:
        with zipfile.ZipFile(SRC_PATH) as z:
            ids = [int(Path(n).stem) for n in z.namelist()
                   if n.lower().endswith(".jpg") and Path(n).stem.isdigit()]
    return sorted(ids)


def decode(vid):
    import cv2
    buf = np.frombuffer(read_bytes(vid), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


# --------------------------------------------------------------------- 파트 1: basic
_face = None


def basic_one(vid):
    import cv2
    global _face
    if _face is None:
        cv2.setNumThreads(1)
        try:
            _face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        except AttributeError:      # 일부 OpenCV 빌드에는 얼굴 검출기가 없음 → 얼굴 특징은 비워 둠
            _face = False
    try:
        img = decode(vid)
        if img is None:
            return {"video_id": vid, "cover_error": 1}
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
        rg, yb = r - g, 0.5 * (r + g) - b
        colorful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
        edges = cv2.Canny(gray, 100, 200)
        if _face is False:
            n_faces, face_area = np.nan, np.nan
        else:
            faces = _face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                           minSize=(max(24, w // 20), max(24, w // 20)))
            n_faces = len(faces)
            face_area = max((fw * fh for (_, _, fw, fh) in faces), default=0) / (w * h)
        return {
            "video_id": vid,
            "cover_brightness": hsv[..., 2].mean() / 255,
            "cover_saturation": hsv[..., 1].mean() / 255,
            "cover_colorfulness": float(colorful),
            "cover_contrast": gray.std() / 255,
            "cover_edge_density": (edges > 0).mean(),
            "cover_n_faces": n_faces,
            "cover_has_face": np.nan if n_faces != n_faces else int(n_faces > 0),
            "cover_face_area": face_area,
            "cover_width": w, "cover_height": h,
            "cover_error": 0,
        }
    except Exception:
        return {"video_id": vid, "cover_error": 1}


def run_basic(ids, workers):
    import cv2
    if not hasattr(cv2, "CascadeClassifier"):
        print("※ 이 OpenCV에는 얼굴 검출기가 없어 얼굴 특징을 비워 둡니다. "
              "pip install opencv-python 으로 표준 OpenCV를 설치하면 해결됩니다.")
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for i, row in enumerate(pool.imap(basic_one, ids, chunksize=64), 1):
            rows.append(row)
            if i % 2000 == 0 or i == len(ids):
                print(f"  basic {i:,}/{len(ids):,}  ({time.time() - t0:.0f}초)", flush=True)
    df = pd.DataFrame(rows).sort_values("video_id")
    df.to_csv(PROCESSED / "cover_basic.csv", index=False)
    print(f"저장: {PROCESSED / 'cover_basic.csv'}  (오류 {int(df.cover_error.sum())}장)")


# --------------------------------------------------------------------- 파트 2: text (GPU)
def text_child(ids, shard):
    import cv2
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)   # 글자 '위치' 검출만 하므로 언어 무관
    rows, t0 = [], time.time()
    for i, vid in enumerate(ids, 1):
        try:
            img = decode(vid)
            h, w = img.shape[:2]
            horiz, free = reader.detect(img)
            horiz, free = horiz[0], free[0]
            mask = np.zeros((h, w), np.uint8)
            for x0, x1, y0, y1 in horiz:
                mask[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))] = 1
            for poly in free:
                cv2.fillPoly(mask, [np.asarray(poly, np.int32)], 1)
            area = mask.mean()
            rows.append({"video_id": vid, "cover_text_area": area,
                         "cover_n_text_boxes": len(horiz) + len(free),
                         "cover_has_text": int(area >= 0.01), "text_error": 0})
        except Exception:
            rows.append({"video_id": vid, "text_error": 1})
        if i % 1000 == 0 or i == len(ids):
            print(f"  [GPU shard {shard}] {i:,}/{len(ids):,}  ({time.time() - t0:.0f}초)", flush=True)
    pd.DataFrame(rows).to_csv(PROCESSED / f"cover_text_shard{shard}.csv", index=False)


def run_text(ids, gpus, limit):
    """GPU 개수만큼 자식 프로세스를 띄워 이미지를 나눠 처리."""
    n = len(gpus)
    procs = []
    for k, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        cmd = [sys.executable, __file__, "--_text_child", str(k), "--_nshards", str(n)]
        if limit:
            cmd += ["--limit", str(limit)]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"text 파트 실패 (종료 코드 {codes})")
    parts = [pd.read_csv(PROCESSED / f"cover_text_shard{k}.csv") for k in range(n)]
    df = pd.concat(parts).sort_values("video_id")
    df.to_csv(PROCESSED / "cover_text.csv", index=False)
    for k in range(n):
        (PROCESSED / f"cover_text_shard{k}.csv").unlink()
    print(f"저장: {PROCESSED / 'cover_text.csv'}  (오류 {int(df.text_error.sum())}장)")


# --------------------------------------------------------------------- merge
def run_merge():
    df = pd.read_csv(PROCESSED / "cover_basic.csv")
    tp = PROCESSED / "cover_text.csv"
    if tp.exists():
        df = df.merge(pd.read_csv(tp), on="video_id", how="left")
    else:
        print("※ cover_text.csv가 없어 basic 특징만 병합합니다.")
    df.to_csv(PROCESSED / "cover_features.csv", index=False)
    cols = [c for c in df.columns if c.startswith("cover_") and c not in ("cover_width", "cover_height")]
    summ = df[cols].describe().T.round(4)
    text = f"영상 {len(df):,}개\n\n{summ.to_string()}"
    (RESULTS / "02_cover_features_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n저장: {PROCESSED / 'cover_features.csv'}")


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["basic", "text", "merge", "all"], default="all")
    ap.add_argument("--gpus", default="0", help="text 파트에 쓸 GPU 번호. Kaggle T4 x2면 0,1")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0, help="테스트용: 앞에서부터 N장만")
    ap.add_argument("--_text_child", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--_nshards", type=int, default=1, help=argparse.SUPPRESS)
    a = ap.parse_args()

    ids = all_ids()
    if a.limit:
        ids = ids[:a.limit]

    if a._text_child >= 0:                     # GPU 자식 프로세스
        text_child(ids[a._text_child::a._nshards], a._text_child)
        sys.exit(0)

    print(f"커버 위치: {SRC_KIND} {SRC_PATH}  /  이미지 {len(ids):,}장  /  CPU {a.workers}개")
    if a.part in ("basic", "all"):
        run_basic(ids, a.workers)
    if a.part in ("text", "all"):
        run_text(ids, [g.strip() for g in a.gpus.split(",") if g.strip()], a.limit)
    if a.part in ("merge", "all"):
        run_merge()
