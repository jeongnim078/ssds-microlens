"""8단계: 카테고리별 조회→반응 전환.

질문: 카테고리에 따라 조회가 반응(좋아요·댓글)으로 바뀌는 정도가 다른가?
가설(시청자 희석): 대중적인 카테고리는 관심이 적은 시청자까지 끌어들여, 조회가 늘어도 반응은 덜 늘어난다.

A. 전환 수준: 카테고리별 Y2(조회수 대비 좋아요)·Y3(조회수 대비 댓글) 평균 → Welch ANOVA + η²
B. 전환 기울기: 카테고리마다 ln(좋아요) ~ ln(조회수) 기울기 (댓글도 동일)
   기울기 = 1  → 조회가 2배면 반응도 2배 (전환 유지)
   기울기 < 1 → 조회가 늘수록 반응 비율이 떨어짐 (희석 가설 지지)

대상: 영상 100개 이상인 카테고리
입력: data/processed/items.csv
결과: results/08_conversion_by_category.csv, 08_summary.txt, fig08_conversion.png
실행: python src/08_conversion_by_category.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED, RESULTS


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
    return F, k - 1, df2, stats.f.sf(F, k - 1, df2), eta2


def slope_ci(x, y):
    """OLS 기울기, 95% CI, '기울기 = 1' 검정 p값."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    se = np.sqrt(resid @ resid / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
    t = stats.t.ppf(0.975, len(x) - 2)
    p_vs1 = 2 * stats.t.sf(abs((b - 1) / se), len(x) - 2)
    return b, b - t * se, b + t * se, p_vs1


# 자체 점검: 기울기 0.7로 만든 가짜 데이터에서 0.7이 나오는지
_rng = np.random.default_rng(0)
_x = _rng.normal(13, 1, 5000)
assert abs(slope_ci(_x, 0.7 * _x + _rng.normal(0, 0.3, 5000))[0] - 0.7) < 0.02

# ------------------------------------------------------------------ 데이터
df = pd.read_csv(PROCESSED / "items.csv")
for y, col in [("Y2", "ln_likes"), ("Y3", "ln1p_comments")]:
    b, a = np.polyfit(df.ln_views, df[col], 1)
    df[y] = df[col] - (a + b * df.ln_views)          # 04·06단계와 같은 정의 (전체 기울기 기준 잔차)

vc = df.category_merged.value_counts()
CATS = vc[vc >= 100].index.tolist()
d = df[df.category_merged.isin(CATS)]

LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))


log(f"영상 {len(d):,}개, 카테고리 {len(CATS)}개 (100개 이상)")

# ------------------------------------------------------------------ A. 전환 수준
log("\nA. 카테고리별 전환 수준 (Welch ANOVA)")
for y, lab in [("Y2", "조회수 대비 좋아요"), ("Y3", "조회수 대비 댓글")]:
    F, d1, d2, p, eta = welch_anova([g[y].values for _, g in d.groupby("category_merged")])
    log(f"  {y} {lab}: F({d1}, {d2:.0f}) = {F:.1f}, p = {p:.2g}, η² = {eta:.3f}")

# ------------------------------------------------------------------ B. 전환 기울기
rows = []
for c in CATS:
    g = d[d.category_merged == c]
    r = {"category": c, "n": len(g), "median_views": g.views.median()}
    for y, col in [("Y2", "ln_likes"), ("Y3", "ln1p_comments")]:
        se = g[y].std(ddof=1) / np.sqrt(len(g))
        r[f"{y}_mean"], r[f"{y}_ci"] = g[y].mean(), 1.96 * se
        tag = "like" if y == "Y2" else "comment"
        b, lo, hi, p1 = slope_ci(g.ln_views, g[col])
        r.update({f"slope_{tag}": b, f"slope_{tag}_lo": lo, f"slope_{tag}_hi": hi, f"p_{tag}_vs1": p1,
                  f"rho_views_{tag}": stats.spearmanr(g.ln_views, g[col])[0]})
    rows.append(r)
t = pd.DataFrame(rows).sort_values("Y3_mean")
t.round(4).to_csv(RESULTS / "08_conversion_by_category.csv", index=False, encoding="utf-8-sig")

all_like = slope_ci(d.ln_views, d.ln_likes)
all_comm = slope_ci(d.ln_views, d.ln1p_comments)
log(f"\nB. 전체 기울기: 좋아요 {all_like[0]:.3f} [{all_like[1]:.3f}, {all_like[2]:.3f}], "
    f"댓글 {all_comm[0]:.3f} [{all_comm[1]:.3f}, {all_comm[2]:.3f}]")
log("   카테고리별 (조회수 대비 댓글 평균 오름차순):")
log(t[["category", "n", "Y2_mean", "Y3_mean", "slope_like", "slope_like_lo", "slope_like_hi",
       "slope_comment", "rho_views_like", "rho_views_comment"]].round(3).to_string(index=False))
log("\n※ 댓글 수는 플랫폼 전체가 아니라 샘플 유저 10만 명의 댓글이라 댓글 기울기는 전반적으로 작게 나옴."
    "\n  댓글은 카테고리끼리 '상대 비교'로만 해석할 것.")
log("※ 기울기 순위와 전환 수준 순위가 같은 방향인지 확인:"
    f" Spearman(slope_like, Y2_mean) = {stats.spearmanr(t.slope_like, t.Y2_mean)[0]:+.2f},"
    f" Spearman(slope_comment, Y3_mean) = {stats.spearmanr(t.slope_comment, t.Y3_mean)[0]:+.2f}")
# 희석 가설: 대중적(조회수 중앙값이 높은) 카테고리일수록 기울기가 낮아야 함 → ρ < 0이면 지지
log(f"\nC. 희석 가설 (대중성 = 카테고리 조회수 중앙값, n = {len(t)})")
for tag in ["like", "comment"]:
    rho, p = stats.spearmanr(t.median_views, t[f"slope_{tag}"])
    log(f"  Spearman(median_views, slope_{tag}) = {rho:+.2f}, p = {p:.3f}")
log(t.sort_values("median_views", ascending=False)[["category", "n", "median_views", "slope_like"]]
    .round(3).to_string(index=False))
(RESULTS / "08_summary.txt").write_text("\n".join(LOG), encoding="utf-8")

# ------------------------------------------------------------------ 그림 8
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = t.sort_values("slope_like")
yy = np.arange(len(t))
fig, ax = plt.subplots(1, 3, figsize=(14, 0.38 * len(t) + 1.8), sharey=True)
ax[0].errorbar(t.Y2_mean, yy, xerr=t.Y2_ci, fmt="o", color="#DD8452", capsize=2, label="likes given views")
ax[0].errorbar(t.Y3_mean, yy + 0.25, xerr=t.Y3_ci, fmt="s", color="#55A868", capsize=2, label="comments given views")
ax[0].axvline(0, color="black", lw=0.6)
ax[0].set_xlabel("conversion level (residual, 95% CI)")
ax[0].legend(fontsize=7, frameon=False, loc="upper left")
for a, tag, col, ref in [(ax[1], "like", "#DD8452", all_like[0]), (ax[2], "comment", "#55A868", all_comm[0])]:
    a.errorbar(t[f"slope_{tag}"], yy, xerr=[t[f"slope_{tag}"] - t[f"slope_{tag}_lo"], t[f"slope_{tag}_hi"] - t[f"slope_{tag}"]],
               fmt="o", color=col, capsize=2)
    a.axvline(1, color="black", lw=0.8, ls="--")
    a.axvline(ref, color="gray", lw=0.8, ls=":")
    a.set_xlabel(f"slope of ln({tag}s) on ln(views)\n(dashed = 1, dotted = all videos)")
ax[0].set_yticks(yy)
ax[0].set_yticklabels([f"{c} (n={n:,})" for c, n in zip(t.category, t.n)])
fig.suptitle("Fig. 8  How views convert into likes and comments, by category")
fig.tight_layout()
fig.savefig(RESULTS / "fig08_conversion.png", dpi=150)
print("\n저장: results/08_conversion_by_category.csv, 08_summary.txt, fig08_conversion.png")
