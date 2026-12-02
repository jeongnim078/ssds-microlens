"""0단계: 데이터 점검.

확인 항목
  1. 좋아요·조회수: ID 연속성, 좋아요 > 조회수 이상치
  2. 제목·카테고리: 개수, ID 일치, 빈 제목·중복 제목, 소규모 카테고리
  3. 댓글(pairs): 모든 영상이 최소 1회 이상 등장하는지
  4. 특징 벡터: npy 행 순서와 json의 videoID 매핑이 일치하는지, NaN·0벡터, norm
  5. 커버 이미지: 모든 videoID의 이미지가 존재하고 정상적으로 열리는지

실행:  python src/00_check_data.py            (전체, 약 5~10분, 메모리 2~3GB)
       python src/00_check_data.py --skip-json  (json 대조 생략, 빠름)
결과:  results/00_data_check.txt
"""
import io
import json
import sys
import time
import zipfile

import numpy as np

from config import RESULTS, F_FEATURES_ZIP, F_COVERS_ZIP, FEATURE_FILES, MIN_CATEGORY_SIZE
from loaders import load_likes_views, load_titles, load_categories, load_pairs

SKIP_JSON = "--skip-json" in sys.argv
SKIP_COVERS = "--skip-covers" in sys.argv
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def ok(cond, msg):
    log(f"  [{'OK' if cond else '확인 필요'}] {msg}")


def check_ids(name, ids, expected):
    ids = set(int(i) for i in ids)
    missing, extra = expected - ids, ids - expected
    ok(not missing and not extra,
       f"{name}: {len(ids):,}개, 누락 {len(missing)}, 범위 밖 {len(extra)}")
    return ids


t0 = time.time()

# ---------------------------------------------------------------- 1. 좋아요·조회수
log("== 1. 좋아요·조회수")
lv = load_likes_views()
N = len(lv)
EXPECTED = set(range(1, N + 1))
check_ids("likes_and_views videoID", lv.video_id, EXPECTED)
ok(lv.video_id.is_unique, "videoID 중복 없음")
gt = lv[lv.likes > lv.views]
ok(len(gt) == 0, f"좋아요 > 조회수: {len(gt)}개")
if len(gt):
    log("    예시 (최대 10개):")
    log(gt.head(10).to_string(index=False))
eq = (lv.likes == lv.views).sum()
log(f"  좋아요 = 조회수: {eq}개")
log(f"  좋아요 최소 {lv.likes.min():,} / 조회수 최소 {lv.views.min():,}")
log(f"  좋아요 1,000 단위 반올림 비율 {(lv.likes % 1000 == 0).mean():.1%}, "
    f"조회수 {(lv.views % 1000 == 0).mean():.1%}")

# ---------------------------------------------------------------- 2. 제목·카테고리
log("\n== 2. 제목·카테고리")
ti = load_titles()
check_ids("title videoID", ti.video_id, EXPECTED)
ok(ti.video_id.is_unique, "제목 videoID 중복 없음")
nonempty = ti.loc[ti.title != "", "title"]
dup = nonempty[nonempty.duplicated(keep=False)]
log(f"  빈 제목 {(ti.title == '').sum()}개, 중복 제목(빈 제목 제외) "
    f"{len(dup)}개 영상 / {dup.nunique()}종류")

ca = load_categories()
check_ids("category videoID", ca.video_id, EXPECTED)
vc = ca.category.value_counts()
log(f"  카테고리 {len(vc)}개")
small = vc[vc < MIN_CATEGORY_SIZE]
log(f"  {MIN_CATEGORY_SIZE}개 미만 → 'Minor(<{MIN_CATEGORY_SIZE})' 병합 대상 {len(small)}개 "
    f"(영상 {small.sum()}개): {dict(small)}")

# ---------------------------------------------------------------- 3. 댓글
log("\n== 3. 댓글(pairs)")
pairs = load_pairs()
log(f"  {len(pairs):,}행, 유저 {pairs.user.nunique():,}, 영상 {pairs['item'].nunique():,}")
items_in_pairs = set(pairs["item"].unique())
ok(items_in_pairs <= EXPECTED, "pairs의 영상 ID가 모두 메타데이터에 존재")
no_comment = EXPECTED - items_in_pairs
ok(len(no_comment) == 0, f"댓글 0개 영상: {len(no_comment)}개")
ok(not pairs.duplicated(["user", "item"]).any(), "(user, item) 중복 없음")
ts = pairs.timestamp
log(f"  기간: {np.datetime64(int(ts.min()), 'ms')} ~ {np.datetime64(int(ts.max()), 'ms')} (UTC)")

# ---------------------------------------------------------------- 4. 특징 벡터
log("\n== 4. 특징 벡터 (npy ↔ json 대조)")
with zipfile.ZipFile(F_FEATURES_ZIP) as zf:
    for key, stem in FEATURE_FILES.items():
        log(f"  -- {key}")
        X = np.load(io.BytesIO(zf.read(stem + ".npy")))
        ok(X.shape[0] == N, f"shape {X.shape}, dtype {X.dtype}")
        ok(not np.isnan(X).any(), f"NaN 없음")
        ok(not (np.abs(X).sum(1) == 0).any(), "0벡터 없음")
        norms = np.linalg.norm(X, axis=1)
        log(f"    L2 norm: 평균 {norms.mean():.3f}, 최소 {norms.min():.3f}, 최대 {norms.max():.3f}")

        if SKIP_JSON:
            log("    (json 대조 생략: npy 행 i = videoID i+1 로 가정 — 확인 전)")
            del X
            continue
        t1 = time.time()
        with zf.open(stem + ".json") as fh:
            d = json.load(fh)
        keys = list(d.keys())
        ok(set(int(k) for k in keys) == EXPECTED, f"json 키 {len(keys):,}개가 videoID 1~{N}과 일치")
        ok(keys == [str(i) for i in range(1, N + 1)], "json 키 순서가 1,2,3,... 순서")
        J = np.asarray([d[str(i)] for i in range(1, N + 1)], dtype=np.float32)
        same_by_id = np.allclose(X, J, atol=1e-5)
        ok(same_by_id, "npy 행 i == json[videoID i+1]  → npy를 videoID 순서로 그대로 사용 가능")
        if not same_by_id:
            J2 = np.asarray([d[k] for k in keys], dtype=np.float32)
            log(f"    json 키 순서대로 대조 시 일치 여부: {np.allclose(X, J2, atol=1e-5)}")
            log(f"    → 이 경우 json에서 직접 매핑해야 함. 결과를 Claude에게 알려줄 것")
        log(f"    ({time.time() - t1:.0f}초)")
        del d, J, X

# ---------------------------------------------------------------- 5. 커버 이미지
log("\n== 5. 커버 이미지")
if SKIP_COVERS:
    log("  (생략)")
else:
    from collections import Counter
    from PIL import Image

    sizes, bad = Counter(), []
    with zipfile.ZipFile(F_COVERS_ZIP) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".jpg")]
        ids = []
        for n in names:
            stem = n.rsplit("/", 1)[-1][:-4]
            if stem.isdigit():
                ids.append(int(stem))
        check_ids("커버 jpg", ids, EXPECTED)
        for i, n in enumerate(names, 1):
            try:
                with Image.open(io.BytesIO(zf.read(n))) as im:
                    im.load()
                    sizes[(im.size, im.mode)] += 1
            except Exception as e:
                bad.append((n, repr(e)))
            if i % 5000 == 0:
                print(f"    {i:,}/{len(names):,}", flush=True)
    ok(len(bad) == 0, f"열리지 않는 이미지 {len(bad)}개")
    for b in bad[:10]:
        log(f"    {b}")
    log("  해상도·모드 상위 5개:")
    for (sz, mode), c in sizes.most_common(5):
        log(f"    {sz[0]}x{sz[1]} {mode}: {c:,}장")

log(f"\n총 소요 {time.time() - t0:.0f}초")
out = RESULTS / "00_data_check.txt"
out.write_text("\n".join(LOG), encoding="utf-8")
print(f"\n저장: {out}")
