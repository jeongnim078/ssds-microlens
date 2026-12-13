# SSDS 기말 프로젝트 — 보는 것과 반응하는 것은 다른가

숏폼 영상(MicroLens-100k)에서 **조회수와 관련된 영상 특징**과 **조회수를 통제한 반응(좋아요·댓글)과 관련된 특징**이 같은지 분석한 코드와 결과입니다.

- 과목: 사회과학 데이터사이언스 (2026 가을)
- 분석 틀: 상관분석(Spearman), Welch ANOVA, 교차분석(카이제곱·Cramér's V)

## 핵심 결과 요약

1. **RQ1**: 커버에 얼굴이 있으면 조회는 조금 높고(ρ = +0.11) 좋아요·댓글은 조금 낮다(ρ ≈ −0.13). 제목 해시태그는 반대(조회 −0.10, 좋아요 +0.11)이며, 주요 4개 카테고리 모두에서 같은 방향이다. 효과는 모두 작다(|ρ| ≤ 0.15).
2. **얼굴 효과의 정체**: CLIP으로 커버 유형을 분류해 같은 유형끼리 비교하면 얼굴 효과는 거의 사라진다. 실사 인물 커버는 조회 1위·댓글 최하위, 애니·게임 커버는 그 반대다(η² ≈ 0.08–0.10).
3. **그 유형 효과도 대부분 카테고리 차이**: 같은 카테고리 안에서 비교하면 η²가 약 0.006으로 줄어든다. 다만 방향(인물=조회 쪽, 그림=반응 쪽)은 유지된다.
4. **커버 글자**: 글자가 조금(면적 1~10%) 있는 커버가 가장 많이 조회된다(4개 카테고리 모두). 글자와 댓글의 관계는 카테고리를 나누면 사라진다(심슨의 역설).
5. **커버 전형성**: "카테고리에 어울리는 커버일수록 유리하다"는 가설은 지지되지 않았다(η² ≤ 0.002).
6. **카테고리별 조회→반응 전환**: 카테고리가 조회 대비 좋아요(η² = 0.11)·댓글(η² = 0.17)을 커버보다 훨씬 크게 설명한다. 모든 카테고리에서 좋아요는 조회보다 덜 비례적으로 늘었고(ln–ln 기울기 0.63–0.88, 전체 0.65), 영화·드라마는 전환 수준(좋아요 −0.35, 댓글 −0.58)과 기울기(0.63)가 모두 가장 낮다. 대중성(카테고리 조회수 중앙값)과 기울기의 상관은 댓글 ρ = −0.69(p = .006), 좋아요 ρ = −0.21(p = .47)로, '시청자 희석' 가설은 댓글에서만 지지된다.
7. **제목 해시태그**: 해시태그를 쓴 영상은 조회가 적고(d = −0.20) 조회수 대비 좋아요(d = +0.22)·댓글(d = +0.13)은 많다. 카테고리를 통제하면 계수가 약 3분의 1 줄지만 대부분 남는다(`notebooks/09_hashtag_analysis.ipynb`).

⚠️ 모든 결과는 상관 관계이며 인과가 아닙니다. MicroLens는 좋아요 1만 이상 영상만 포함하고, 시청 시간 정보가 없어 "반응"은 좋아요·댓글 같은 **명시적 반응**만을 뜻합니다.

## 폴더 구조

```
src/          분석 스크립트 (번호 순서대로 실행)
results/      결과 표(csv·txt)와 그림(fig01~07)
eda_output/   탐색적 분석(EDA) 보고서와 그림
requirements.txt
```

원본 데이터와 가공 데이터(`data/`)는 **MicroLens 이용 조건(재배포 금지)** 때문에 저장소에 포함하지 않았습니다.

## 실행 방법

### 1. 데이터 준비
[MicroLens-100k 다운로드 페이지](https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/)에서 아래 파일을 받아 **저장소 루트**(src 폴더와 같은 위치)에 둡니다.

- `MicroLens-100k_likes_and_views.txt`, `MicroLens-100k_title_en.csv`, `tags_to_summary.csv`, `MicroLens-100k_pairs.csv`
- `MicroLens-100k_covers.zip` (커버 이미지)
- `extracted_modality_features.zip` (CLIP 벡터, 05·07단계에 필요)

Kaggle에서는 위 파일을 데이터셋으로 올리면 `config.py`가 `/kaggle/input` 아래에서 파일 이름으로 자동으로 찾고, 결과는 `/kaggle/working`에 저장합니다.

### 2. 설치
```bash
pip install -r requirements.txt
pip install open_clip_torch   # 05단계(CLIP 분류)에만 필요
```

### 3. 실행 순서

| 스크립트 | 하는 일 | 권장 환경 | 결과 |
|---|---|---|---|
| `00_check_data.py` | 데이터 점검 (결측, 이상치, 파일 매핑) | 로컬 | `results/00_data_check.txt` |
| `01_build_targets.py` | 지표 Y1(조회)·Y2(조회수 대비 좋아요)·Y3(조회수 대비 댓글), 카테고리 병합 | 어디서나 | `data/processed/items.csv`, 그림 2 |
| `02_cover_features.py` | 커버 특징: 밝기·채도·색채감·대비·복잡도·얼굴(CPU), 글자 면적(EasyOCR, GPU) | Kaggle GPU | `cover_features.csv` |
| `03_title_features.py` | 제목 특징: 단어 수·해시태그·물음표·느낌표·숫자 | 어디서나 | `title_features.csv` |
| `04_rq1_correlation.py` | RQ1: 특징 14개 × 지표 3개 Spearman 상관, BH 보정, 카테고리별 강건성 | 로컬 | 그림 1, `04_*` |
| `05_cover_content_type.py` | CLIP 제로샷으로 커버 유형 분류 (person/anime/game/food/animal/scenery/other) | Kaggle | `cover_content.csv`, 검증용 100장 |
| `05b_validate_content_type.py` | 사람 라벨로 CLIP 검증: Fleiss' κ, 다수결 기준 정확도·Cohen's κ, 3그룹 정확도 | 어디서나 | `05b_validation.txt` |
| `06_cover_analysis.py` | 카테고리별 커버 차이, 글자 3집단 ANOVA, 얼굴 효과 재분석, 카테고리 안 비교, CLIP 확신도 ≥ 0.5 강건성 | 로컬 | 그림 3~6, `06A~D_*` |
| `07_cover_typicality.py` | 커버 전형성 가설 | 로컬 | 그림 7, `07_*` |
| `08_conversion_by_category.py` | 카테고리별 조회→반응 전환: 전환 수준 Welch ANOVA, 카테고리별 ln–ln 기울기, 희석 가설(대중성 vs 기울기) | 로컬 | 그림 8, `08_*` |
| `notebooks/09_hashtag_analysis.ipynb` | 해시태그 사용 여부 Welch t검정·Cohen's d, 카테고리별 방향, 카테고리 통제 회귀(HC3) | Colab | 노트북 안 출력 |

```bash
python src/01_build_targets.py
python src/02_cover_features.py --part basic
python src/02_cover_features.py --part text --gpus 0,1   # GPU 2개면 자동 분할
python src/02_cover_features.py --part merge
python src/03_title_features.py
python src/04_rq1_correlation.py
python src/05_cover_content_type.py
python src/05b_validate_content_type.py   # 05_content_type_check.csv에 사람 라벨을 채운 뒤
python src/06_cover_analysis.py
python src/07_cover_typicality.py
python src/08_conversion_by_category.py
```

**Kaggle에서 실행할 때**: 스크립트가 `/kaggle/input/...`(읽기 전용)에 있으므로 working으로 복사한 뒤 실행합니다.
```python
import glob, os, shutil
src = os.path.dirname(glob.glob("/kaggle/input/**/08_conversion_by_category.py", recursive=True)[0])
shutil.copytree(src, "/kaggle/working/src", dirs_exist_ok=True)
%cd /kaggle/working
!python src/01_build_targets.py      # 새 세션이면 먼저
!python src/08_conversion_by_category.py
```

**해시태그 노트북(09)**: Colab용입니다. 두 번째·세 번째 셀의 `DATA_DIR`을 데이터 위치로 바꾸고, `pip install statsmodels pingouin` 후 위에서부터 실행합니다. 원본 카테고리(병합 전) 중 영상 100개 이상인 14개를 씁니다.

## 주요 설정 (재현용)

| 항목 | 설정 | 위치 |
|---|---|---|
| 커버 기본 특징 | OpenCV: 밝기·채도·색채감·대비·시각적 복잡도 | `02_cover_features.py` |
| 얼굴 검출 | OpenCV Haar `haarcascade_frontalface_default.xml`, `scaleFactor=1.1`, `minNeighbors=5`, 최소 크기 = 이미지 너비/20(≥24px) | `02_cover_features.py` |
| 글자 검출 | EasyOCR `Reader(["en"])` — 글자 '위치'만 쓰므로 언어 무관 | `02_cover_features.py` |
| 커버 유형 분류 | 데이터셋 제공 CLIP-RN50 이미지 벡터 + open_clip `RN50`(openai) 글자 인코더, 유형별 설명 문장 여러 개 평균 | `05_cover_content_type.py` 상단 `PROMPTS` |
| 검증 표본 | 무작위 100장 (`SEED = 42`) | `05_cover_content_type.py`, `config.py` |
| 카테고리 | 영상 30개 미만 5개 병합(23 → 19개), RQ2·RQ3는 100개 이상 14개(19,456개) | `config.py`, `01`, `06`, `08` |
| 다중비교 | Benjamini–Hochberg | `04_rq1_correlation.py` |

## 보고서 수치 ↔ 파일

| 보고서 | 수치 | 파일 |
|---|---|---|
| 데이터 전처리 | CLIP 검증 Fleiss' κ, 정확도 72%, Cohen's κ, 3그룹 86% | `results/05b_validation.txt` |
| 표 1, RQ1 | ρ, BH 보정 후 35/42, \|ρ\| ≥ 0.1 11개 | `results/04_rq1_summary.txt`, `04_rq1_correlations.csv` |
| RQ2 커버 | 얼굴 크기·글자 면적 η², Cramér's V = 0.47 | `results/06_summary.txt`, `06A_category_anova.csv` |
| RQ2 커버 | 같은 유형 안 얼굴 상관 | `results/06C_face_within_type.csv` |
| 그림 1, 표 2(커버) | 유형 η² raw → within_category, 확신도 ≥ 0.5 강건성 | `results/06D_type_effect.csv`, `06_summary.txt` |
| RQ2 해시태그, 표 2(해시태그) | d, 카테고리별 방향, 회귀 계수 Model 1 → Model 2 | `notebooks/09_hashtag_analysis.ipynb` |
| RQ3, 그림 2 | F, η², 기울기·95% CI, 희석 가설 ρ | `results/08_summary.txt`, `08_conversion_by_category.csv` |

## 팀 작업 방법 (브랜치)

`main`은 공유용 기준 버전입니다. **각자 실험은 자기 브랜치에서** 하고, 서로의 결과를 덮어쓰지 않도록 합니다.

### 처음 한 번
```bash
git clone https://github.com/jeongnim078/ssds-microlens.git
cd ssds-microlens
# MicroLens 데이터 파일을 이 폴더(src와 같은 위치)에 넣기 → "실행 방법" 참고
```

### 실험할 때마다
```bash
git checkout main
git pull                                    # 최신 main 받기
git checkout -b 이름/실험내용                # 예: soyeon/text-features, hyunwoo/k2-anova
# ... 코드 수정·실행 ...
git add src/새스크립트.py results/새결과.png
git commit -m "무엇을 했는지 한 줄로"
git push -u origin 이름/실험내용
```

### 규칙
- **브랜치 이름**: `이름/실험내용` (영문 소문자, 단어는 `-`로 연결)
- **새 스크립트는 다음 번호로 추가**합니다 (예: `08_...py`). 기존 `00~07` 스크립트를 고쳐야 하면 브랜치에서 고치고 커밋 메시지에 이유를 적습니다.
- **결과 파일 이름에 스크립트 번호를 붙입니다** (예: `08_summary.txt`, `fig08_....png`). 다른 사람 결과를 덮어쓰지 않기 위해서입니다.
- **데이터 파일은 절대 커밋하지 않습니다** (`.gitignore`에 등록되어 있음). `git status`에 `.csv`, `.zip`, `.npy`가 잔뜩 보이면 커밋하기 전에 확인하세요.
- 결과를 `main`에 합치고 싶으면 GitHub에서 **Pull Request**를 열고 팀에 공유합니다. 합칠지는 함께 보고 정합니다.
- 브랜치를 만들기 전에 꼭 `git pull`로 최신 `main`을 받아 주세요.

## 지표 정의

| 기호 | 지표 | 정의 |
|---|---|---|
| Y1 | 조회 | log10(조회수) |
| Y2 | 조회수 대비 좋아요 | ln(좋아요)를 ln(조회수)로 회귀한 잔차 |
| Y3 | 조회수 대비 댓글 | ln(1 + 댓글 수)를 ln(조회수)로 회귀한 잔차 |

좋아요율(좋아요 ÷ 조회수)을 쓰지 않은 이유: 분모에 조회수가 있어 조회수가 크면 비율이 계산상 자동으로 작아지기 때문입니다(조회와 좋아요율 상관 −0.49).

## 결과 파일 안내

| 파일 | 내용 |
|---|---|
| `fig01_rq1_correlations.png` | 특징별 조회·좋아요·댓글 상관 비교 |
| `fig02_targets.png` | 지표 분포 |
| `fig03_category_cover.png` | 카테고리별 커버 특징 (히트맵) |
| `fig04_content_type.png` | 카테고리별 커버 유형 비율 (CLIP) |
| `fig05_text_groups.png` | 커버 글자 면적 3집단별 조회·반응 |
| `fig06_cover_type.png` | 커버 유형별 조회·반응: 전체 vs 같은 카테고리 안 |
| `fig07_typicality.png` | 커버 전형성 3분위별 조회·반응 |
| `fig08_conversion.png` | 카테고리별 전환 수준과 조회→좋아요·댓글 기울기 |
| `*_summary.txt` | 각 단계의 사람이 읽기 쉬운 요약 |
| `05_content_type_check.csv` | CLIP 분류 수작업 검증용 무작위 100장 (`manual_type_1/2/3` 칸에 사람 라벨 → `05b`로 검증) |

## 한계

- 상관 ≠ 인과 / 좋아요 1만 이상 영상만 포함(선택 편향) / 좋아요·조회수 1,000 단위 반올림
- 댓글 수는 플랫폼 전체가 아니라 샘플 유저 10만 명의 댓글 수
- 제목은 중국어 원문의 기계 번역
- 얼굴 검출(Haar)은 실사 정면 얼굴용이라 애니·게임 캐릭터 얼굴은 잘 못 잡음
- CLIP은 애니와 게임 화면을 자주 혼동함 → 둘을 묶은 버전도 함께 분석
- 영상 길이 정보가 없어 길이에 따른 전환은 분석하지 못함
- 좋아요 1만 이상만 포함되어 조회가 적은 쪽이 잘려, 전환 기울기가 작게 추정될 수 있음

## 데이터 출처

Ni, Y. et al. (2023). *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens). https://github.com/westlake-repl/MicroLens
