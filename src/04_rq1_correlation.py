"""4단계: RQ1 — 영상 특징과 조회·반응의 Spearman 상관 비교.

질문: 조회수와 관련된 영상 특징과, 조회수를 통제한 반응(좋아요·댓글)과 관련된 특징은 같은가?

지표
  Y1  조회              = log10(조회수)
  Y2  조회수 대비 좋아요 = ln(좋아요)를 ln(조회수)로 회귀한 잔차 ("조회수에 비해 좋아요가 얼마나 많나")
  Y3  조회수 대비 댓글   = ln(1+댓글 수)를 ln(조회수)로 회귀한 잔차
특징 (14개): 커버 9개 + 제목 5개 (서로 거의 같은 정보인 n_faces, n_chars, has_text, is_empty는 제외)

방법
  - Spearman ρ, p값, Benjamini–Hochberg 보정 q값 (14 × 3 = 42개 검정)
  - 95% 신뢰구간: Fisher z 변환 (Spearman용 보정 1.06/(n−3), Bonett & Wright 2000)
  - 강건성: 상위 4개 카테고리 안에서 각각 다시 계산 → 전체 결과와 방향(부호)이 같은지
  - 해석 기준: |ρ| < 0.1 은 "거의 관계없음" (표본이 커서 p값은 거의 다 유의하게 나옴)

입력:  data/processed/items.csv, cover_features.csv, title_features.csv
결과:  results/04_rq1_correlations.csv      (전체 결과 표)
       results/04_rq1_by_category.csv      (카테고리별 ρ)
       results/04_rq1_summary.txt          (요약)
       results/fig01_rq1_correlations.png  (그림 1)
실행:  python src/04_rq1_correlation.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED, RESULTS

# ------------------------------------------------------------------ 데이터
items = pd.read_csv(PROCESSED / "items.csv")
cover = pd.read_csv(PROCESSED / "cover_features.csv")
title = pd.read_csv(PROCESSED / "title_features.csv")
df = items.merge(cover, on="video_id", how="inner").merge(title, on="video_id", how="inner")
df = df[(df.get("cover_error", 0) == 0) & (df.get("text_error", 0) == 0)].copy()
n = len(df)


def resid(y, x):
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


df["Y1"] = df["Y1_view"]
df["Y2"] = resid(df["ln_likes"], df["ln_views"])
df["Y3"] = resid(df["ln1p_comments"], df["ln_views"])
TARGETS = {"Y1": "Views", "Y2": "Likes (given views)", "Y3": "Comments (given views)"}

FEATURES = {
    "cover_brightness": "Cover: brightness",
    "cover_saturation": "Cover: saturation",
    "cover_colorfulness": "Cover: colorfulness",
    "cover_contrast": "Cover: contrast",
    "cover_edge_density": "Cover: visual complexity",
    "cover_has_face": "Cover: has face",
    "cover_face_area": "Cover: face size",
    "cover_text_area": "Cover: text area",
    "cover_n_text_boxes": "Cover: # text blocks",
    "title_n_words": "Title: # words",
    "title_n_hashtag": "Title: # hashtags",
    "title_has_q": "Title: has '?'",
    "title_has_excl": "Title: has '!'",
    "title_has_digit": "Title: has number",
}


def spearman_ci(rho, n, alpha=0.05):
    z = np.arctanh(np.clip(rho, -0.9999, 0.9999))
    se = np.sqrt(1.06 / (n - 3))
    zc = stats.norm.ppf(1 - alpha / 2)
    return np.tanh(z - zc * se), np.tanh(z + zc * se)


def bh(p):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


# ------------------------------------------------------------------ 전체 상관
rows = []
for f, flab in FEATURES.items():
    for t, tlab in TARGETS.items():
        rho, p = stats.spearmanr(df[f], df[t])
        lo, hi = spearman_ci(rho, n)
        rows.append({"feature": f, "feature_label": flab, "target": t, "target_label": tlab,
                     "rho": rho, "ci_low": lo, "ci_high": hi, "p": p})
res = pd.DataFrame(rows)
res["q_bh"] = bh(res["p"])
res["size"] = pd.cut(res["rho"].abs(), [-1, 0.1, 0.3, 0.5, 1],
                     labels=["negligible(<0.1)", "small", "medium", "large"])

# ------------------------------------------------------------------ 카테고리별 강건성
TOP4 = ["Game", "Film and Television Works", "Anime", "Daily Sharing"]
crow = []
for c in TOP4:
    sub = df[df.category_merged == c]
    for f in FEATURES:
        for t in TARGETS:
            r, _ = stats.spearmanr(sub[f], sub[t])
            crow.append({"category": c, "n": len(sub), "feature": f, "target": t, "rho": r})
bycat = pd.DataFrame(crow)
agree = (bycat.merge(res[["feature", "target", "rho"]], on=["feature", "target"], suffixes=("", "_all"))
              .assign(same_sign=lambda d: np.sign(d.rho) == np.sign(d.rho_all))
              .groupby(["feature", "target"]).same_sign.sum().rename("n_cat_same_sign_of_4"))
res = res.merge(agree, on=["feature", "target"])

res.round(4).to_csv(RESULTS / "04_rq1_correlations.csv", index=False, encoding="utf-8-sig")
bycat.round(4).to_csv(RESULTS / "04_rq1_by_category.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 요약 텍스트
wide = res.pivot(index="feature_label", columns="target", values="rho")[list(TARGETS)]
wide = wide.reindex([FEATURES[f] for f in FEATURES])
lines = [f"RQ1 Spearman 상관 (n = {n:,} 영상)", "",
         "== 특징 × 지표 ρ  (Y1 조회 / Y2 조회수 대비 좋아요 / Y3 조회수 대비 댓글)",
         wide.round(3).to_string(), "",
         f"BH 보정 후 q < 0.05: {int((res.q_bh < 0.05).sum())}/{len(res)}개",
         f"|ρ| ≥ 0.1 (작은 효과 이상): {int((res.rho.abs() >= 0.1).sum())}/{len(res)}개", "",
         "== 조회와 반응에서 다르게 나타나는 특징",
         "   [반대] 두 지표에서 |ρ| ≥ 0.05이면서 부호가 반대",
         "   [한쪽] 한 지표에서 |ρ| ≥ 0.1인데 다른 지표에서는 |ρ| < 0.03"]
for flab, r in wide.iterrows():
    v = r.values
    tags = []
    strong = np.abs(v) >= 0.05
    if (v[strong] > 0).any() and (v[strong] < 0).any():
        tags.append("반대")
    if (np.abs(v) >= 0.1).any() and (np.abs(v) < 0.03).any():
        tags.append("한쪽")
    if tags:
        lines.append(f"  [{','.join(tags)}] {flab}: Y1 {v[0]:+.3f} / Y2 {v[1]:+.3f} / Y3 {v[2]:+.3f}")
lines += ["", "== 카테고리 강건성: 상위 4개 카테고리 중 전체와 부호가 같은 개수 (|ρ| ≥ 0.05인 결과만)"]
for _, r in res[res.rho.abs() >= 0.05].iterrows():
    lines.append(f"  {r.feature_label:28s} {r.target}: ρ={r.rho:+.3f}, 같은 부호 {r.n_cat_same_sign_of_4}/4")
text = "\n".join(lines)
(RESULTS / "04_rq1_summary.txt").write_text(text, encoding="utf-8")
print(text)

# ------------------------------------------------------------------ 그림 1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

colors = {"Y1": "#4C72B0", "Y2": "#DD8452", "Y3": "#55A868"}
labels = [FEATURES[f] for f in FEATURES][::-1]
y = np.arange(len(labels))
h = 0.26
fig, ax = plt.subplots(figsize=(8.5, 7.5))
for k, t in enumerate(TARGETS):
    d = res[res.target == t].set_index("feature_label").reindex(labels)
    pos = y + (1 - k) * h
    ax.barh(pos, d.rho, height=h, color=colors[t], label=TARGETS[t])
    ax.errorbar(d.rho, pos, xerr=[d.rho - d.ci_low, d.ci_high - d.rho],
                fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
ax.axvline(0, color="black", lw=0.8)
for v in (-0.1, 0.1):
    ax.axvline(v, color="gray", lw=0.6, ls="--")
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("Spearman rho (95% CI)   |   dashed lines: |rho| = 0.1")
ax.legend(loc="lower right", frameon=False)
ax.set_title(f"Fig. 1  Video features vs. views and view-adjusted engagement (n = {n:,})")
fig.tight_layout()
fig.savefig(RESULTS / "fig01_rq1_correlations.png", dpi=150)
print(f"\n저장: results/04_rq1_correlations.csv, 04_rq1_by_category.csv, 04_rq1_summary.txt, fig01_rq1_correlations.png")
