"""5단계: 커버 내용 유형 분류 (CLIP 제로샷) — Kaggle GPU 권장, CPU로도 몇 분.

방법
  데이터셋에 이미 있는 CLIP-RN50 이미지 벡터(영상당 1024개 숫자)를 그대로 사용.
  같은 CLIP 모델의 '글자 인코더'로 "a photo of a person" 같은 설명 문장을 벡터로 바꾼 뒤,
  커버 벡터와 가장 비슷한 설명의 유형을 그 커버의 유형으로 정함 (이미지 재처리 없음).

유형 (7개): person(실사 인물) / anime(애니·만화 그림) / game(게임 화면) / scenery(자연·풍경)
            food(음식) / animal(동물) / other(사물·실내·기타)

필요한 파일 (Kaggle 데이터셋에 추가):
  MicroLens-100k_image_features_CLIPRN50.npy  (약 80MB, extracted_modality_features.zip 안에 있음)
  또는 extracted_modality_features.zip 전체
설치:  !pip install -q open_clip_torch   (인터넷 ON)
실행:  !python src/05_cover_content_type.py
결과:  data/processed/cover_content.csv   (video_id, content_type, content_conf, 유형별 확률)
       results/05_content_type_check.csv  (검증용 무작위 100장 목록 → 팀원이 직접 보고 맞는지 표시)
"""
import io
import zipfile

import numpy as np
import pandas as pd
import torch

from config import PROCESSED, RESULTS, F_FEATURES_ZIP, FEATURE_FILES, SEED, find_file

PROMPTS = {
    "person":  ["a photo of a person", "a photo of people", "a close-up photo of a person's face",
                "a still from a TV drama with actors"],
    "anime":   ["an anime illustration", "a cartoon drawing", "a screenshot of an anime", "a comic illustration"],
    "game":    ["a screenshot of a video game", "a mobile game screenshot", "a 3D video game character",
                "a game interface with icons"],
    "scenery": ["a photo of nature scenery", "a landscape photo", "a photo of a city street", "a photo of the sky"],
    "food":    ["a photo of food", "a photo of a dish on a table", "a photo of cooking"],
    "animal":  ["a photo of a pet animal", "a photo of a dog", "a photo of a cat", "a photo of a wild animal"],
    "other":   ["a photo of an object", "a photo of a room interior", "a photo of a product", "a photo of a car"],
}

# ------------------------------------------------------------------ CLIP 이미지 벡터 불러오기
stem = FEATURE_FILES["image_clip"]
npy = find_file(stem + ".npy")
if npy.exists():
    X = np.load(npy)
elif F_FEATURES_ZIP.exists():
    with zipfile.ZipFile(F_FEATURES_ZIP) as z:
        X = np.load(io.BytesIO(z.read(stem + ".npy")))
else:
    raise SystemExit(f"{stem}.npy 또는 extracted_modality_features.zip 을 찾지 못했습니다.")
print(f"CLIP 이미지 벡터: {X.shape}  (행 i = videoID i+1, 0단계에서 확인)")

# ------------------------------------------------------------------ 설명 문장 벡터
import open_clip

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, _ = open_clip.create_model_and_transforms("RN50", pretrained="openai", device=device)
tokenizer = open_clip.get_tokenizer("RN50")
model.eval()

names = list(PROMPTS)
with torch.no_grad():
    T = []
    for c in names:
        e = model.encode_text(tokenizer(PROMPTS[c]).to(device)).float()
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(0)
        T.append(e / e.norm())
    T = torch.stack(T).cpu().numpy()                      # (7, 1024)

if T.shape[1] != X.shape[1]:
    raise SystemExit(f"차원 불일치: 글자 벡터 {T.shape[1]} vs 이미지 벡터 {X.shape[1]}")

# ------------------------------------------------------------------ 분류
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
logits = 100.0 * Xn @ T.T                                  # CLIP 기본 온도
P = np.exp(logits - logits.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)

out = pd.DataFrame(P, columns=[f"p_{c}" for c in names])
out.insert(0, "video_id", np.arange(1, len(X) + 1))
out.insert(1, "content_type", np.array(names)[P.argmax(1)])
out.insert(2, "content_conf", P.max(1))
out.round(4).to_csv(PROCESSED / "cover_content.csv", index=False)

print("\n유형 분포:")
print(out.content_type.value_counts().to_string())
print(f"\n평균 확신도(최대 확률): {out.content_conf.mean():.3f}")

# 상식 점검: 카테고리와 유형이 맞게 겹치는지 (예: Game 카테고리에 game 유형이 많아야 함)
from loaders import load_categories
cat = load_categories().merge(out[["video_id", "content_type"]], on="video_id")
ct = pd.crosstab(cat.category, cat.content_type, normalize="index")
top = ["Game", "Film and Television Works", "Anime", "Daily Sharing", "Delicacy", "Animal"]
print("\n상식 점검 — 카테고리별 유형 비율:")
print(ct.reindex(top).round(2).to_string())

# 검증용 무작위 100장 → 팀원 2명이 커버를 보고 manual_type 칸을 채움
chk = out.sample(100, random_state=SEED)[["video_id", "content_type", "content_conf"]]
chk["manual_type_1"] = ""
chk["manual_type_2"] = ""
chk.to_csv(RESULTS / "05_content_type_check.csv", index=False, encoding="utf-8-sig")
print(f"\n저장: {PROCESSED / 'cover_content.csv'}, {RESULTS / '05_content_type_check.csv'}")
