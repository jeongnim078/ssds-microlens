"""원본 파일 로더. EDA에서 확인한 파싱 주의점을 반영."""
import pandas as pd

from config import F_LIKES_VIEWS, F_TITLES, F_CATEGORIES, F_PAIRS


def load_likes_views() -> pd.DataFrame:
    # 헤더 없음, 탭 구분: videoID, likes, views
    return pd.read_csv(F_LIKES_VIEWS, sep="\t", header=None,
                       names=["video_id", "likes", "views"])


def load_titles() -> pd.DataFrame:
    # 헤더 없음, "id, 제목" 형식. 제목 안에 쉼표가 있을 수 있으므로 첫 쉼표에서만 자름
    rows = []
    with open(F_TITLES, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            vid, _, title = line.partition(",")
            rows.append((int(vid), title.strip()))
    return pd.DataFrame(rows, columns=["video_id", "title"])


def load_categories() -> pd.DataFrame:
    # 헤더 없음: videoID, category
    rows = []
    with open(F_CATEGORIES, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            vid, _, cat = line.partition(",")
            rows.append((int(vid), cat.strip()))
    return pd.DataFrame(rows, columns=["video_id", "category"])


def load_pairs() -> pd.DataFrame:
    # 헤더 있음: user, item, timestamp(ms)
    return pd.read_csv(F_PAIRS)
