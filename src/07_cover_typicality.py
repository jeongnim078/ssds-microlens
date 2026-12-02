"""7단계: 커버 전형성 가설 — "카테고리에 잘 맞는(전형적인) 커버일수록 조회·반응이 다른가?"

전형성 점수
  CLIP 이미지 벡터를 길이 1로 맞춘 뒤, 각 영상 커버와 "같은 카테고리의 다른 커버들의 평균"
  사이의 코사인 유사도 (자기 자신은 평균에서 제외). 높을수록 그 카테고리에서 흔한 모양의 커버.

분석
  1. 카테고리별 Spearman 상관: 전형성 vs Y1 조회 / Y2 조회수 대비 좋아요 / Y3 조회수 대비 댓글
  2. 카테고리 안 비교(전체 묶음): 전형성과 Y를 각각 카테고리 평균에서 뺀 뒤 Spearman 상관
  3. 카테고리 안에서 전형성 3분위(낮음/중간/높음) → Y(카테고리 평균을 뺀 값) Welch ANOVA + η²

대상: 영상 100개 이상인 카테고리
입력: data/processed/items.csv, CLIP 이미지 벡터(npy 또는 extracted_modality_features.zip)
결과: results/07_typicality_by_category.csv, 07_typicality_summary.txt, fig07_typicality.png
실행: python src/07_cover_typicality.py
"""
import io
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED, RESULTS, F_FEATURES_ZIP, FEATURE_FILES, find_file

LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))


def welch_anova(groups):
    g = [np.asarray(x, float) for x in groups]
    k = len(g)
    n = np.array([len(x) for x in g]); m = np.array([x.mean() for x in g]); v = np.array([x.var(ddof=1) for x in g])
    w = n / v
    mw = (w * m).sum() / w.sum()
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * tmp)
    df2 = (k ** 2 - 1) / (3 * tmp)
    allv = np.concatenate(g)
    eta2 = (n * (m - allv.mean()) ** 2).sum() / ((allv - allv.mean()) ** 2).sum()
    return F, stats.f.sf(F, k - 1, df2), eta2


def resid(y, x):
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


# ------------------------------------------------------------------ 데이터
stem = FEATURE_FILES["image_clip"]
npy = find_file(stem + ".npy")
if npy.exists():
    X = np.load(npy)
else:
    with zipfile.ZipFile(F_FEATURES_ZIP) as z:
        X = np.load(io.BytesIO(z.read(stem + ".npy")))
X = X / np.linalg.norm(X, axis=1, keepdims=True)

df = pd.read_csv(PROCESSED / "items.csv").sort_values("video_id").reset_index(drop=True)
assert (df.video_id.values == np.arange(1, len(X) + 1)).all(), "video_id 순서가 CLIP 벡터와 다릅니다"
df["Y1"] = df.Y1_view
df["Y2"] = resid(df.ln_likes, df.ln_views)
df["Y3"] = resid(df.ln1p_comments, df.ln_views)

vc = df.category_merged.value_counts()
CATS = vc[vc >= 100].index.tolist()
df = df[df.category_merged.isin(CATS)].copy()

# ------------------------------------------------------------------ 전형성 점수 (자기 자신 제외 평균과의 코사인)
typ = np.empty(len(df))
for c, idx in df.groupby("category_merged").indices.items():
    rows = df.index.values[idx]
    V = X[rows]
    s = V.sum(0)
    loo = (s[None, :] - V) / (len(V) - 1)
    typ[idx] = (V * loo).sum(1) / np.linalg.norm(loo, axis=1)
df["typicality"] = typ
log(f"영상 {len(df):,}개, 카테고리 {len(CATS)}개 (100개 이상)")
log(f"전형성 점수: 평균 {typ.mean():.3f}, 표준편차 {typ.std():.3f}, 범위 {typ.min():.3f} ~ {typ.max():.3f}")

YS = {"Y1": "views (log10)", "Y2": "likes given views", "Y3": "comments given views"}

# 1. 카테고리별 상관
rows = []
for c in CATS:
    g = df[df.category_merged == c]
    r = {"category": c, "n": len(g)}
    for y in YS:
        rho, p = stats.spearmanr(g.typicality, g[y])
        r[f"rho_{y}"], r[f"p_{y}"] = rho, p
    rows.append(r)
tc = pd.DataFrame(rows)
tc.round(4).to_csv(RESULTS / "07_typicality_by_category.csv", index=False)
log("\n1. 카테고리별 Spearman ρ (전형성 vs 지표)")
log(tc[["category", "n", "rho_Y1", "rho_Y2", "rho_Y3"]].round(3).to_string(index=False))
for y in YS:
    pos = (tc[f"rho_{y}"] > 0).sum()
    log(f"   {y}: ρ > 0 인 카테고리 {pos}/{len(tc)}개")

# 2. 카테고리 안 비교 (전체 묶음)
for col in ["typicality", *YS]:
    df[f"{col}_wc"] = df[col] - df.groupby("category_merged")[col].transform("mean")
log("\n2. 카테고리 평균을 뺀 뒤 전체 Spearman ρ (같은 카테고리 안에서의 관계)")
for y, lab in YS.items():
    rho, p = stats.spearmanr(df.typicality_wc, df[f"{y}_wc"])
    log(f"   {y} {lab:22s} ρ = {rho:+.3f}  (p = {p:.2g})")

# 3. 카테고리 안 3분위 ANOVA
df["typ_group"] = df.groupby("category_merged").typicality.transform(
    lambda s: pd.qcut(s, 3, labels=["low", "mid", "high"]))
log("\n3. 카테고리 안 전형성 3분위별 평균 (카테고리 평균 = 0) + Welch ANOVA")
mt = []
for y, lab in YS.items():
    gs = [df.loc[df.typ_group == g, f"{y}_wc"].values for g in ["low", "mid", "high"]]
    F, p, eta = welch_anova(gs)
    means = [x.mean() for x in gs]
    log(f"   {y} {lab:22s} low {means[0]:+.3f} / mid {means[1]:+.3f} / high {means[2]:+.3f}"
        f"   F = {F:.1f}, p = {p:.2g}, η² = {eta:.4f}")
    for gname, x in zip(["low", "mid", "high"], gs):
        se = x.std(ddof=1) / np.sqrt(len(x))
        mt.append({"target": y, "group": gname, "mean": x.mean(), "se": se})
log("\n해석 기준: η² 0.01 미만이면 '거의 차이 없음'")
(RESULTS / "07_typicality_summary.txt").write_text("\n".join(LOG), encoding="utf-8")

# ------------------------------------------------------------------ 그림 7
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mt = pd.DataFrame(mt)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
for ax, (y, lab) in zip(axes, YS.items()):
    d = mt[mt.target == y]
    ax.errorbar(range(3), d["mean"], yerr=1.96 * d["se"], fmt="o-", capsize=3, color="#4C72B0")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["low", "mid", "high"])
    ax.set_xlabel("cover typicality within category")
    ax.set_title(lab)
axes[0].set_ylabel("difference from category mean (95% CI)")
fig.suptitle("Fig. 7  Are category-typical covers viewed or engaged with differently?")
fig.tight_layout()
fig.savefig(RESULTS / "fig07_typicality.png", dpi=150)
print("\n저장: results/07_typicality_by_category.csv, 07_typicality_summary.txt, fig07_typicality.png")
