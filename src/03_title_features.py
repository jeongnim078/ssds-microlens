"""3단계: 제목의 해석 가능한 특징 추출 (CPU, 1분 이내).

특징
  title_n_words   : 단어 수 ('#' 기호 자체는 세지 않음)
  title_n_chars   : 글자 수
  title_n_hashtag : 해시태그 개수 ('#' 개수)
  title_has_q     : 물음표 포함 (0/1)
  title_has_excl  : 느낌표 포함 (0/1)
  title_has_digit : 숫자 포함 (0/1)
  title_is_empty  : 빈 제목 (0/1, 72개)

참고: 해시태그는 "# 태그 # 태그" 형태라 태그와 본문의 경계가 불분명함.
      그래서 본문/태그를 나누지 않고 전체 단어 수와 해시태그 개수를 따로 둠 (보고서 한계에 기술).

실행:  python src/03_title_features.py
결과:  data/processed/title_features.csv, results/03_title_features_summary.txt
"""
import re

import pandas as pd

from config import PROCESSED, RESULTS
from loaders import load_titles

df = load_titles()
t = df["title"].fillna("")

out = pd.DataFrame({
    "video_id": df["video_id"],
    "title_n_words": t.apply(lambda s: len([w for w in s.split() if w.strip("#")])),
    "title_n_chars": t.str.len(),
    "title_n_hashtag": t.str.count("#"),
    "title_has_q": t.str.contains(r"[?？]").astype(int),
    "title_has_excl": t.str.contains(r"[!！]").astype(int),
    "title_has_digit": t.str.contains(r"\d").astype(int),
    "title_is_empty": (t.str.strip() == "").astype(int),
})

path = PROCESSED / "title_features.csv"
out.to_csv(path, index=False, encoding="utf-8")

summary = out.drop(columns="video_id").describe().T.round(3)
text = f"영상 {len(out):,}개\n\n{summary.to_string()}"
(RESULTS / "03_title_features_summary.txt").write_text(text, encoding="utf-8")
print(text)
print(f"\n저장: {path}")
