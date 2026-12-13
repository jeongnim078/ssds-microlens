"""5b단계: CLIP 커버 유형 분류를 사람 라벨로 검증.

입력: results/05_content_type_check.csv
      05단계가 만든 무작위 100장 목록에 팀원이 직접 본 유형을 manual_type_1, manual_type_2, ... 칸에 채운 파일
      (라벨 값은 content_type과 같은 이름: person/anime/game/food/animal/scenery/other)
결과: 사람 간 일치도(Fleiss' κ), 다수결 라벨 기준 CLIP 정확도·Cohen's κ, 3그룹(사람·그림·기타) 기준 정확도
      → results/05b_validation.txt
실행: python src/05b_validate_content_type.py
"""
import numpy as np
import pandas as pd

from config import RESULTS

GROUP3 = {"person": "person", "anime": "drawn", "game": "drawn"}   # 나머지는 other


def fleiss_kappa(labels):
    """labels: (영상 수, 평가자 수) 배열. 평가자 수가 영상마다 같아야 함."""
    cats = np.unique(labels)
    counts = np.stack([(labels == c).sum(1) for c in cats], 1)     # 영상 × 범주별 표 수
    n = labels.shape[1]
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    p_j = counts.sum(0) / counts.sum()
    return (p_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in np.union1d(a, b))
    return (po - pe) / (1 - pe)


# 자체 점검: 완전 일치면 κ = 1
assert abs(fleiss_kappa(np.array([["a", "a", "a"], ["b", "b", "b"], ["a", "a", "a"]])) - 1) < 1e-9
assert abs(cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) - 1) < 1e-9

df = pd.read_csv(RESULTS / "05_content_type_check.csv")
raters = [c for c in df.columns if c.startswith("manual_type")]
df = df.dropna(subset=raters)
if len(raters) < 2 or df.empty:
    raise SystemExit("manual_type_* 칸이 2개 이상 채워져 있어야 합니다 (05_content_type_check.csv).")
H = df[raters].apply(lambda s: s.str.strip().str.lower()).to_numpy()

# 다수결: 과반 라벨이 없으면(모두 다르면) 제외
maj = pd.Series([pd.Series(r).mode()[0] if pd.Series(r).value_counts().iloc[0] > len(r) / 2 else None for r in H],
                index=df.index)
ok = maj.notna()
clip, human = df.loc[ok, "content_type"], maj[ok]
g3 = lambda s: s.map(lambda x: GROUP3.get(x, "other"))

lines = [
    f"검증 표본 {len(df)}장, 평가자 {len(raters)}명",
    f"사람 간 일치도 Fleiss' κ = {fleiss_kappa(H):.2f}",
    f"다수결 라벨 있는 영상 {ok.sum()}장 (과반 없음 {(~ok).sum()}장 제외)",
    f"CLIP 정확도 (7유형) = {(clip == human).mean():.0%}, Cohen's κ = {cohen_kappa(clip, human):.2f}",
    f"CLIP 정확도 (사람·그림·기타 3그룹) = {(g3(clip) == g3(human)).mean():.0%}",
    "\n혼동표 (행 = 사람 다수결, 열 = CLIP):",
    pd.crosstab(human, clip).to_string(),
]
print("\n".join(lines))
(RESULTS / "05b_validation.txt").write_text("\n".join(lines), encoding="utf-8")
