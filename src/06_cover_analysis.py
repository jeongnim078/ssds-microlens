"""6단계: 커버 특징 심화 분석 (RQ1 '이유' 탐구).

A. 카테고리별 커버 특징 차이
   - 연속 특징(밝기·채도·색채감·대비·복잡도·얼굴 크기·글자 면적): Welch ANOVA + η²
   - 얼굴 유무(0/1): 카이제곱 검정 + Cramér's V
   - 커버 내용 유형(05단계 결과가 있으면): 카테고리 × 유형 교차표, 카이제곱 + Cramér's V
B. 커버 글자(자막) 면적 3집단과 조회·반응
   - 집단: 없음(<1%) / 적음(1~10%) / 많음(≥10%)
   - 종속: Y1 조회, Y2 조회수 대비 좋아요(잔차), Y3 조회수 대비 댓글(잔차)
   - Welch ANOVA + η² + Games–Howell 사후검정, 전체와 상위 4개 카테고리 안에서 각각
C. 얼굴 효과 다시 보기 (05단계 결과가 있으면)
   - 내용 유형 안에서 얼굴 유무와 Y1~Y3의 Spearman 상관 → 앞의 얼굴 효과가 유형 차이 때문인지
D. 커버 유형 효과가 카테고리 때문인가 (05단계 결과가 있으면)
   - CLIP이 anime와 game을 자주 헷갈리므로 둘을 'drawn(anime+game)'으로 병합
   - 카테고리 평균을 뺀 값으로 다시 Welch ANOVA → 같은 카테고리 안에서도 유형 차이가 남는지
   - 카테고리별로 따로 비교 (유형이 2개 이상 섞인 카테고리)

분석 대상: 영상 100개 이상인 카테고리 (작은 카테고리는 평균이 불안정해서)
해석: 표본이 커서 p값은 거의 다 작음 → η², Cramér's V, 평균 차이 크기로 판단
      η² 0.01 작음 / 0.06 중간 / 0.14 큼,  Cramér's V 0.1 작음 / 0.3 중간 / 0.5 큼

실행:  python src/06_cover_analysis.py
결과:  results/06_summary.txt, 06A_*.csv, 06B_*.csv, 06C_*.csv,
       fig03_category_cover.png, fig04_content_type.png, fig05_text_groups.png
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED, RESULTS

LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))


# ------------------------------------------------------------------ 통계 함수
def welch_anova(groups):
    """groups: 값 배열 리스트. (F, df1, df2, p, eta2) 반환."""
    g = [np.asarray(x, float) for x in groups if len(x) > 1]
    k = len(g)
    n = np.array([len(x) for x in g]); m = np.array([x.mean() for x in g]); v = np.array([x.var(ddof=1) for x in g])
    w = n / v
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    F = a / b
    df1, df2 = k - 1, (k ** 2 - 1) / (3 * tmp)
    allv = np.concatenate(g)
    eta2 = (n * (m - allv.mean()) ** 2).sum() / ((allv - allv.mean()) ** 2).sum()
    return F, df1, df2, stats.f.sf(F, df1, df2), eta2


def games_howell(groups, names):
    rows = []
    k = len(groups)
    for (i, a), (j, b) in combinations(enumerate(groups), 2):
        a, b = np.asarray(a, float), np.asarray(b, float)
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        diff = b.mean() - a.mean()
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        q = abs(diff) / se * np.sqrt(2)
        p = stats.studentized_range.sf(q, k, df)
        d = diff / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)     # Cohen's d (평균 분산 기준)
        rows.append({"pair": f"{names[j]} - {names[i]}", "mean_diff": diff, "cohen_d": d, "p_gh": p})
    return rows


def cramers_v(table):
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.values.sum()
    r, c = table.shape
    return chi2, dof, p, np.sqrt(chi2 / (n * (min(r, c) - 1)))


def resid(y, x):
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


# ------------------------------------------------------------------ 데이터
df = (pd.read_csv(PROCESSED / "items.csv")
        .merge(pd.read_csv(PROCESSED / "cover_features.csv"), on="video_id"))
df = df[(df.cover_error == 0) & (df.text_error == 0)].copy()
df["Y1"] = df.Y1_view
df["Y2"] = resid(df.ln_likes, df.ln_views)
df["Y3"] = resid(df.ln1p_comments, df.ln_views)

content_path = PROCESSED / "cover_content.csv"
HAS_CONTENT = content_path.exists()
if HAS_CONTENT:
    df = df.merge(pd.read_csv(content_path)[["video_id", "content_type", "content_conf"]], on="video_id")
else:
    log("※ cover_content.csv가 없어 내용 유형 분석(A의 교차표, C)은 건너뜁니다. 05단계를 먼저 실행하세요.\n")

vc = df.category_merged.value_counts()
CATS = vc[vc >= 100].index.tolist()
TOP4 = ["Game", "Film and Television Works", "Anime", "Daily Sharing"]
dA = df[df.category_merged.isin(CATS)]
log(f"영상 {len(df):,}개 / A 분석 카테고리 {len(CATS)}개 (영상 100개 이상, {len(dA):,}개)")

# ================================================================== A. 카테고리별 커버 특징
log("\n================ A. 카테고리별 커버 특징 차이")
CONT = {"cover_brightness": "brightness", "cover_saturation": "saturation",
        "cover_colorfulness": "colorfulness", "cover_contrast": "contrast",
        "cover_edge_density": "visual complexity", "cover_face_area": "face size",
        "cover_text_area": "text area"}
rowsA = []
for f, lab in CONT.items():
    F, d1, d2, p, eta = welch_anova([g[f].values for _, g in dA.groupby("category_merged")])
    rowsA.append({"feature": lab, "F": F, "df1": d1, "df2": d2, "p": p, "eta2": eta})
tA = pd.DataFrame(rowsA).sort_values("eta2", ascending=False)
tA.round(4).to_csv(RESULTS / "06A_category_anova.csv", index=False)
log("Welch ANOVA (카테고리에 따라 커버 특징 평균이 다른가)")
log(tA[["feature", "F", "p", "eta2"]].round(4).to_string(index=False))

tab_face = pd.crosstab(dA.category_merged, dA.cover_has_face)
chi2, dof, p, V = cramers_v(tab_face)
log(f"\n얼굴 유무 × 카테고리: χ²({dof}) = {chi2:.1f}, p = {p:.2g}, Cramér's V = {V:.3f}")

means = dA.groupby("category_merged")[list(CONT) + ["cover_has_face"]].mean()
means.round(4).to_csv(RESULTS / "06A_category_means.csv")
z = (means - df[means.columns].mean()) / df[means.columns].std()

if HAS_CONTENT:
    tab_ct = pd.crosstab(dA.category_merged, dA.content_type)
    chi2, dof, p, V = cramers_v(tab_ct)
    log(f"내용 유형 × 카테고리: χ²({dof}) = {chi2:.1f}, p = {p:.2g}, Cramér's V = {V:.3f}")
    share = pd.crosstab(dA.category_merged, dA.content_type, normalize="index")
    share.round(3).to_csv(RESULTS / "06A_category_content_share.csv")
    log("카테고리별 내용 유형 비율 (상위 4개):")
    log(share.reindex(TOP4).round(2).to_string())

# ================================================================== B. 글자 면적 3집단
log("\n================ B. 커버 글자(자막) 면적과 조회·반응")
GROUPS = ["none(<1%)", "some(1-10%)", "lots(>=10%)"]
df["text_group"] = pd.cut(df.cover_text_area, [-0.001, 0.01, 0.10, 1.01], labels=GROUPS)
log(df.text_group.value_counts().reindex(GROUPS).to_string())

YS = {"Y1": "views (log10)", "Y2": "likes given views", "Y3": "comments given views"}
rowsB, rowsGH, rowsM = [], [], []
for scope in ["ALL"] + TOP4:
    d = df if scope == "ALL" else df[df.category_merged == scope]
    for y, ylab in YS.items():
        gs = [d.loc[d.text_group == g, y].values for g in GROUPS]
        F, d1, d2, p, eta = welch_anova(gs)
        rowsB.append({"scope": scope, "target": y, "n": len(d), "F": F, "df1": d1, "df2": d2, "p": p, "eta2": eta})
        for r in games_howell(gs, GROUPS):
            rowsGH.append({"scope": scope, "target": y, **r})
        for g, x in zip(GROUPS, gs):
            se = x.std(ddof=1) / np.sqrt(len(x))
            rowsM.append({"scope": scope, "target": y, "group": g, "n": len(x),
                          "mean": x.mean(), "ci_low": x.mean() - 1.96 * se, "ci_high": x.mean() + 1.96 * se})
tB, tGH, tM = pd.DataFrame(rowsB), pd.DataFrame(rowsGH), pd.DataFrame(rowsM)
tB.round(5).to_csv(RESULTS / "06B_text_anova.csv", index=False)
tGH.round(5).to_csv(RESULTS / "06B_text_gameshowell.csv", index=False)
tM.round(5).to_csv(RESULTS / "06B_text_means.csv", index=False)

log("\nWelch ANOVA η² (집단 차이가 전체 차이의 몇 %를 설명하나)")
log(tB.pivot(index="scope", columns="target", values="eta2").reindex(["ALL"] + TOP4).round(4).to_string())
log("\n집단 평균 (전체). Y1은 조회수 중앙값 수준으로 환산:")
for _, r in tM[(tM.scope == "ALL") & (tM.target == "Y1")].iterrows():
    log(f"  {r.group:12s} n={r.n:5d}  log10 조회수 {r['mean']:.3f} (≈ {10 ** r['mean']:,.0f}회)")
log("\nGames–Howell 사후검정 (전체, Cohen's d):")
log(tGH[tGH.scope == "ALL"][["target", "pair", "mean_diff", "cohen_d", "p_gh"]].round(4).to_string(index=False))

# ================================================================== C. 얼굴 효과 다시 보기
if HAS_CONTENT:
    log("\n================ C. 내용 유형 안에서 얼굴 유무와 조회·반응 (Spearman)")
    rowsC = []
    for scope, d in [("ALL", df)] + [(c, df[df.content_type == c]) for c in df.content_type.value_counts().index]:
        if len(d) < 200 or d.cover_has_face.nunique() < 2:
            continue
        r = {"content_type": scope, "n": len(d), "face_share": d.cover_has_face.mean()}
        for y in YS:
            r[f"rho_{y}"] = stats.spearmanr(d.cover_has_face, d[y])[0]
        rowsC.append(r)
    tC = pd.DataFrame(rowsC)
    tC.round(4).to_csv(RESULTS / "06C_face_within_type.csv", index=False)
    log(tC.round(3).to_string(index=False))
    log("→ 유형 안에서 ρ가 전체보다 크게 줄면, 앞의 얼굴 효과는 '인물 커버가 많은 유형·카테고리'의 특성 때문")

    log("\n내용 유형별 조회·반응 (Welch ANOVA η²):")
    for y, ylab in YS.items():
        gs = [g[y].values for _, g in df.groupby("content_type")]
        F, d1, d2, p, eta = welch_anova(gs)
        log(f"  {y} {ylab:22s} F={F:.1f}, p={p:.2g}, η²={eta:.4f}")
    df.groupby("content_type")[list(YS)].mean().round(3).to_csv(RESULTS / "06C_content_type_means.csv")

# ================================================================== D. 유형 효과가 카테고리 때문인가
if HAS_CONTENT:
    log("\n================ D. 커버 유형 효과: anime+game 병합, 카테고리 안 비교")
    MERGE = {"anime": "drawn(anime+game)", "game": "drawn(anime+game)"}
    df["ctype"] = df.content_type.replace(MERGE)
    TYPES = [t for t in df.ctype.value_counts().index if (df.ctype == t).sum() >= 300]
    dD = df[df.ctype.isin(TYPES)].copy()
    log(f"병합 후 유형 (300개 이상만): {dict(dD.ctype.value_counts())}")

    # 카테고리 평균을 빼서 '같은 카테고리 안에서의 차이'만 남김 (카테고리 고정효과와 같은 아이디어)
    for y in YS:
        dD[f"{y}_wc"] = dD[y] - dD.groupby("category_merged")[y].transform("mean")

    rowsD, rowsDM = [], []
    for y, ylab in YS.items():
        for kind, col in [("raw", y), ("within_category", f"{y}_wc")]:
            gs = [dD.loc[dD.ctype == t, col].values for t in TYPES]
            F, d1, d2, p, eta = welch_anova(gs)
            rowsD.append({"target": y, "kind": kind, "F": F, "p": p, "eta2": eta})
            for t, x in zip(TYPES, gs):
                se = x.std(ddof=1) / np.sqrt(len(x))
                rowsDM.append({"target": y, "kind": kind, "type": t, "n": len(x), "mean": x.mean(),
                               "ci_low": x.mean() - 1.96 * se, "ci_high": x.mean() + 1.96 * se})
    tD, tDM = pd.DataFrame(rowsD), pd.DataFrame(rowsDM)
    tD.round(5).to_csv(RESULTS / "06D_type_effect.csv", index=False)
    tDM.round(5).to_csv(RESULTS / "06D_type_means.csv", index=False)
    log("유형 효과 η²: 원래(raw) vs 카테고리 평균을 뺀 뒤(within_category)")
    log(tD.pivot(index="target", columns="kind", values="eta2")[["raw", "within_category"]].round(4).to_string())
    log("→ within_category η²가 raw보다 크게 줄면, 유형 차이의 상당 부분은 카테고리 차이 때문")
    log("\n카테고리 안에서의 유형별 평균 차이 (0 = 같은 카테고리 평균):")
    log(tDM[tDM.kind == "within_category"].pivot(index="type", columns="target", values="mean")
            .reindex(TYPES).round(3).to_string())

    # 강건성: CLIP 확신도 0.5 이상인 영상만으로 같은 비교 반복
    dR = dD[dD.content_conf >= 0.5].copy()
    log(f"\n강건성: CLIP 확신도 ≥ 0.5 영상만 ({len(dR):,}개, {len(dR) / len(dD):.0%})")
    for y in YS:
        dR[f"{y}_wc"] = dR[y] - dR.groupby("category_merged")[y].transform("mean")
        raw = welch_anova([dR.loc[dR.ctype == t, y].values for t in TYPES])[4]
        wc = welch_anova([dR.loc[dR.ctype == t, f"{y}_wc"].values for t in TYPES])[4]
        log(f"  {y}: η² raw {raw:.4f} → within_category {wc:.4f}")

    # 카테고리별로 따로: 유형이 2개 이상(각 50개 이상) 섞인 카테고리
    rowsDC = []
    for c, g in dD.groupby("category_merged"):
        cnt = g.ctype.value_counts()
        keep = cnt[cnt >= 50].index.tolist()
        if len(keep) < 2:
            continue
        g = g[g.ctype.isin(keep)]
        r = {"category": c, "n": len(g), "types": " / ".join(f"{t}:{cnt[t]}" for t in keep)}
        for y in YS:
            r[f"eta2_{y}"] = welch_anova([g.loc[g.ctype == t, y].values for t in keep])[4]
            m = g.groupby("ctype")[y].mean()
            r[f"top_{y}"] = m.idxmax()
        rowsDC.append(r)
    tDC = pd.DataFrame(rowsDC).sort_values("n", ascending=False)
    tDC.round(4).to_csv(RESULTS / "06D_type_within_each_category.csv", index=False)
    log("\n카테고리별 유형 효과 (각 유형 50개 이상):")
    log(tDC[["category", "n", "eta2_Y1", "top_Y1", "eta2_Y3", "top_Y3"]].round(3).to_string(index=False))

(RESULTS / "06_summary.txt").write_text("\n".join(LOG), encoding="utf-8")

# ================================================================== 그림
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 그림 3: 카테고리 × 커버 특징 히트맵 (전체 평균 대비 표준편차 단위)
order = vc.reindex(CATS).index
zz = z.reindex(order)
fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.5))
im = ax.imshow(zz.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(zz.shape[1]))
ax.set_xticklabels([CONT.get(c, "has face") for c in zz.columns], rotation=30, ha="right")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{c} (n={vc[c]:,})" for c in order])
for i in range(zz.shape[0]):
    for j in range(zz.shape[1]):
        ax.text(j, i, f"{zz.values[i, j]:+.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="difference from overall mean (SD units)")
ax.set_title("Fig. 3  Cover features by category")
fig.tight_layout()
fig.savefig(RESULTS / "fig03_category_cover.png", dpi=150)

# 그림 4: 카테고리별 내용 유형 비율 (누적 막대)
if HAS_CONTENT:
    sh = share.reindex(order)
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(order) + 1.5))
    left = np.zeros(len(sh))
    for c in sh.columns:
        ax.barh(range(len(sh)), sh[c], left=left, label=c)
        left += sh[c].values
    ax.set_yticks(range(len(sh)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("share of covers")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.set_title("Fig. 4  Cover content type by category (CLIP zero-shot)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig04_content_type.png", dpi=150)

# 그림 5: 글자 면적 집단별 평균 (95% CI), 전체 + 상위 4개 카테고리
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
scopes = ["ALL"] + TOP4
for ax, (y, ylab) in zip(axes, YS.items()):
    for k, s in enumerate(scopes):
        d = tM[(tM.scope == s) & (tM.target == y)].set_index("group").reindex(GROUPS)
        x = np.arange(3) + (k - 2) * 0.12
        ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
                    marker="o", ms=4, capsize=2, lw=1.6 if s == "ALL" else 0.9,
                    color="black" if s == "ALL" else None, label=s.replace(" Works", ""))
    ax.set_xticks(range(3))
    ax.set_xticklabels(GROUPS)
    ax.set_xlabel("cover text area")
    ax.set_title(ylab)
axes[0].set_ylabel("group mean (95% CI)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
fig.suptitle("Fig. 5  Views and engagement by amount of text on the cover")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(RESULTS / "fig05_text_groups.png", dpi=150)

# 그림 6: 커버 유형별 평균 — 원래 vs 같은 카테고리 안
if HAS_CONTENT:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, (y, ylab) in zip(axes, YS.items()):
        for k, (kind, lab, col) in enumerate([("raw", "all videos", "#999999"),
                                              ("within_category", "within same category", "#C44E52")]):
            d = tDM[(tDM.target == y) & (tDM.kind == kind)].set_index("type").reindex(TYPES)
            base = 0 if kind == "within_category" else df[y].mean()
            x = np.arange(len(TYPES)) + (k - 0.5) * 0.25
            ax.errorbar(x, d["mean"] - base, yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]],
                        fmt="o", ms=5, capsize=2, color=col, label=lab)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(len(TYPES)))
        ax.set_xticklabels(TYPES, rotation=25, ha="right")
        ax.set_title(ylab)
    axes[0].set_ylabel("difference from mean (95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Fig. 6  Views and engagement by cover type: overall vs. within the same category")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RESULTS / "fig06_cover_type.png", dpi=150)
print("\n그림 저장 완료")
