"""1단계: 영상 단위 분석 테이블과 종속·통제변수 생성.

종속변수 (주 분석 — Y2·Y3 모델에는 ln_views를 통제변수로 넣음)
  Y1_view   = log10(조회수)                 관심·노출
  Y2_like   = ln(좋아요)                    조회수를 통제하면 "같은 조회수일 때 좋아요가 더 많은가"
  Y3_comm   = ln(1 + 데이터셋 댓글 수)      조회수를 통제하면 "같은 조회수일 때 댓글이 더 많은가"
종속변수 (보조 분석 — 비율 버전. 분모에 조회수가 있어 Y1과 계산상 음의 상관이 생김)
  Y2r_like_ratio = ln(좋아요) - ln(조회수)
  Y3r_comm_ratio = ln(1 + 댓글 수) - ln(조회수)
통제변수
  category_merged  : 영상 수 MIN_CATEGORY_SIZE 미만 카테고리는 'Minor(<30)'로 병합
                     (원 데이터에 'Others' 카테고리가 따로 있어 이름을 구분함)
  log_exposure     : ln(1 + 첫 댓글 시점 ~ 데이터 마지막 시점 일수)  (업로드 시점 대리변수)
강건성용 원척도
  ln_views, ln_likes, ln1p_comments

실행:  python src/01_build_targets.py
결과:  data/processed/items.csv
       results/01_targets_summary.txt, results/01_category_summary.csv, results/fig02_targets.png
"""
import numpy as np
import pandas as pd

from config import PROCESSED, RESULTS, MIN_CATEGORY_SIZE, EXCLUDE_LIKES_GT_VIEWS
from loaders import load_likes_views, load_titles, load_categories, load_pairs

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ---------------------------------------------------------------- 병합
df = (load_likes_views()
      .merge(load_titles(), on="video_id", how="left", validate="1:1")
      .merge(load_categories(), on="video_id", how="left", validate="1:1"))
df["title"] = df["title"].fillna("")

pairs = load_pairs()
agg = pairs.groupby("item").agg(n_comments=("user", "size"),
                                first_ts=("timestamp", "min"),
                                last_ts=("timestamp", "max"))
df = df.merge(agg, left_on="video_id", right_index=True, how="left")
df["n_comments"] = df["n_comments"].fillna(0).astype(int)

n0 = len(df)
log(f"영상 {n0:,}개")

# ---------------------------------------------------------------- 제외 기준
if EXCLUDE_LIKES_GT_VIEWS:
    bad = df.likes > df.views
    log(f"제외: 좋아요 > 조회수 {bad.sum()}개")
    df = df[~bad].copy()
no_ts = df.first_ts.isna()
if no_ts.any():
    log(f"제외: 댓글 기록이 없어 노출 기간을 계산할 수 없음 {no_ts.sum()}개")
    df = df[~no_ts].copy()
log(f"분석 대상 {len(df):,}개 (제외 {n0 - len(df)}개)")

# ---------------------------------------------------------------- 변수 생성
df["ln_views"] = np.log(df.views)
df["ln_likes"] = np.log(df.likes)
df["ln1p_comments"] = np.log1p(df.n_comments)

df["Y1_view"] = np.log10(df.views)
df["Y2_like"] = df.ln_likes
df["Y3_comm"] = df.ln1p_comments
df["Y2r_like_ratio"] = df.ln_likes - df.ln_views
df["Y3r_comm_ratio"] = df.ln1p_comments - df.ln_views

ref_ts = pairs.timestamp.max()
df["exposure_days"] = (ref_ts - df.first_ts) / 86_400_000
df["log_exposure"] = np.log1p(df.exposure_days)
df["first_comment_date"] = pd.to_datetime(df.first_ts, unit="ms").dt.date

vc = df.category.value_counts()
small = vc[vc < MIN_CATEGORY_SIZE].index
# 원래 'Others' 카테고리가 따로 있으므로 병합 라벨은 구분되는 이름을 씀
MERGED_LABEL = f"Minor(<{MIN_CATEGORY_SIZE})"
df["category_merged"] = np.where(df.category.isin(small), MERGED_LABEL, df.category)
log(f"카테고리 {df.category.nunique()}개 → 병합 후 {df.category_merged.nunique()}개 "
    f"('{MERGED_LABEL}'로 병합: {sorted(small)})")

cols = ["video_id", "category", "category_merged", "title",
        "likes", "views", "n_comments", "first_comment_date", "exposure_days", "log_exposure",
        "ln_views", "ln_likes", "ln1p_comments", "Y1_view", "Y2_like", "Y3_comm",
        "Y2r_like_ratio", "Y3r_comm_ratio"]
out = PROCESSED / "items.csv"
df[cols].to_csv(out, index=False, encoding="utf-8")
log(f"저장: {out}")

# ---------------------------------------------------------------- 요약
Y = ["Y1_view", "Y2_like", "Y3_comm", "Y2r_like_ratio", "Y3r_comm_ratio", "log_exposure"]
log("\n== 기술통계")
log(df[Y].describe().round(3).to_string())
log("\n== 상관 (Pearson)")
log(df[Y].corr().round(3).to_string())
log("\n== 상관 (Spearman)")
log(df[Y].corr(method="spearman").round(3).to_string())


def resid(y, x):
    """y를 x로 회귀한 뒤의 잔차 = x로 설명되지 않는 y의 부분."""
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


# 조회수를 통제한 참여(잔차)와 조회의 관계: 비율 버전과 달리 계산상 음의 상관이 생기지 않음
df["_Y2_resid"] = resid(df.Y2_like, df.ln_views)
df["_Y3_resid"] = resid(df.Y3_comm, df.ln_views)
log("\n== 조회수를 통제한 참여 잔차와 조회(Y1)의 상관 (Spearman)")
log(f"  Y2 잔차 vs Y1: {df[['_Y2_resid','Y1_view']].corr(method='spearman').iloc[0,1]:.3f}"
    f"  (비율 버전 Y2r vs Y1: {df[['Y2r_like_ratio','Y1_view']].corr(method='spearman').iloc[0,1]:.3f})")
log(f"  Y3 잔차 vs Y1: {df[['_Y3_resid','Y1_view']].corr(method='spearman').iloc[0,1]:.3f}"
    f"  (비율 버전 Y3r vs Y1: {df[['Y3r_comm_ratio','Y1_view']].corr(method='spearman').iloc[0,1]:.3f})")
log("  ※ 잔차는 Y1과 거의 0 상관이 되는 게 정상(조회수를 제거했으므로). 비교 포인트는 비율 버전의 음의 상관이 계산 구조 때문이라는 점")

cat = (df.groupby("category_merged")
         .agg(n=("video_id", "size"),
              views_median=("views", "median"),
              like_rate_median=("Y2r_like_ratio", lambda s: np.exp(s).median()),
              comments_mean=("n_comments", "mean"),
              Y1_mean=("Y1_view", "mean"),
              like_resid_mean=("_Y2_resid", "mean"), comment_resid_mean=("_Y3_resid", "mean"))
         .sort_values("n", ascending=False))
cat.round(4).to_csv(RESULTS / "01_category_summary.csv", encoding="utf-8-sig")
log("\n== 카테고리별 요약")
log(cat.round(3).to_string())

(RESULTS / "01_targets_summary.txt").write_text("\n".join(LOG), encoding="utf-8")

# ---------------------------------------------------------------- 그림 (보고서 그림 2 초안)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
specs = [("Y1_view", "Y1: log10(views)"),
         ("Y2_like", "Y2: ln(likes)"),
         ("Y3_comm", "Y3: ln(1 + comments in dataset)")]
for a, (c, lab) in zip(ax[0], specs):
    a.hist(df[c], bins=60, color="#4C72B0")
    a.set_xlabel(lab); a.set_ylabel("Number of videos")
for a, (c, lab) in zip(ax[1], specs[1:]):
    a.scatter(df.ln_views, df[c], s=2, alpha=0.15, color="#4C72B0")
    r = df[["ln_views", c]].corr(method="spearman").iloc[0, 1]
    a.set_xlabel("ln(views)"); a.set_ylabel(lab)
    a.set_title(f"Spearman rho = {r:.2f}  (views are controlled in models)")
ax[1, 2].scatter(df.log_exposure, df.Y1_view, s=2, alpha=0.15, color="#DD8452")
ax[1, 2].set_xlabel("ln(1 + exposure days)"); ax[1, 2].set_ylabel(specs[0][1])
ax[1, 2].set_title(f"Spearman rho = {df[['log_exposure','Y1_view']].corr(method='spearman').iloc[0,1]:.2f}")
fig.suptitle(f"Fig. 2  Distributions of view and engagement targets (n = {len(df):,} videos)")
fig.tight_layout()
fig.savefig(RESULTS / "fig02_targets.png", dpi=150)
print(f"저장: {RESULTS / 'fig02_targets.png'}")
