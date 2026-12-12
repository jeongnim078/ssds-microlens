"""06_cover_analysis.py를 수정 없이, CLIP 확신도(content_conf) > THR 영상만으로 실행하는 래퍼.

사용법 (프로젝트 폴더에서):
    python src/06_cover_analysis_conf.py          # 기본 기준 0.5
    python src/06_cover_analysis_conf.py 0.6      # 다른 기준

- 필터링된 입력: data/processed/conf_gt_{THR}/
- 결과:         results/06_conf_gt_{THR}/
- 원본 data/processed 파일과 results/ 의 기존 결과는 건드리지 않음.
"""
import runpy
import shutil
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
sys.path.insert(0, str(SRC))

import config  # noqa: E402

orig = config.PROCESSED
TMP = orig / f"conf_gt_{THR}"
TMP.mkdir(parents=True, exist_ok=True)
for f in ["items.csv", "cover_features.csv"]:
    shutil.copy(orig / f, TMP / f)
cc = pd.read_csv(orig / "cover_content.csv")
keep = cc[cc.content_conf > THR]
keep.to_csv(TMP / "cover_content.csv", index=False)
print(f"확신도 > {THR}: {len(keep):,} / {len(cc):,} 영상 ({len(keep)/len(cc):.1%})")
print(keep.content_type.value_counts().to_string(), "\n")

out = config.RESULTS / f"06_conf_gt_{THR}"
out.mkdir(parents=True, exist_ok=True)
config.PROCESSED = TMP
config.RESULTS = out
sys.argv = [str(SRC / "06_cover_analysis.py")]
runpy.run_path(str(SRC / "06_cover_analysis.py"), run_name="__main__")
print(f"\n결과 폴더: {out}")
