"""공공데이터포털 API에서 발전 실적을 받아 태양광 월별 표로 정리한다.

실행: python -m solar.collect --start 201301 --end 202403
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

from solar.config import get_key

URL = "https://apis.data.go.kr/B552521/resultPlant/getData"

# API 태그 이름 -> 표의 열 이름
COLUMNS = {
    "orgnm": "발전소명",
    "ym": "년월",
    "hokinm": "호기명",
    "capacity": "용량",
    "qvodgen": "발전량",
    "tper": "열효율",
    "uper": "이용률",
    "gennm": "발전원",
}


def fetch_xml(start, end, service_key):
    """API를 호출해 XML 원문을 돌려준다. service_key는 포털의 'Decoding' 키."""
    params = {
        "numOfRows": 100000,
        "pageNo": 1,
        "strDateS": start,
        "strDateE": end,
        "ServiceKey": service_key,
    }
    try:
        response = requests.get(URL, params=params, timeout=30)
    except requests.RequestException as error:
        # requests의 오류 메시지에는 인증키가 든 URL이 그대로 들어가므로 종류만 남긴다.
        raise RuntimeError(f"API 연결 실패: {type(error).__name__}") from None
    if response.status_code != 200:
        raise RuntimeError(f"API 오류: HTTP {response.status_code}")
    return response.content


def parse_records(xml):
    """XML을 레코드 단위로 읽는다.

    태그별 목록을 따로 만들어 zip으로 묶으면, 한 레코드에서 태그 하나만 빠져도
    그 뒤의 값이 전부 한 칸씩 밀린다. 레코드 단위로 읽으면 빠진 값만 비게 된다.
    """
    root = ET.fromstring(xml)
    records = [
        {name: node.findtext(tag) for tag, name in COLUMNS.items()}
        for node in root.iter()
        if node.find("orgnm") is not None
    ]
    if not records:
        message = root.findtext(".//resultMsg") or root.findtext(".//returnAuthMsg")
        raise ValueError(f"받은 레코드가 없습니다. API 메시지: {message}")
    return pd.DataFrame(records)


def clean_solar(raw):
    """태양광만 남기고 형식을 맞춘 뒤, 실적이 0이거나 비어 있는 달을 제외한다."""
    df = raw[raw["발전원"].str.contains("태양", na=False)].copy()
    df["년월"] = pd.to_datetime(df["년월"], format="%Y%m").dt.strftime("%Y-%m")
    for column in ["용량", "발전량", "이용률"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    valid = (df["발전량"] > 0) & (df["이용률"] > 0)
    # 0이 '발전 없음'인지 '미집계'인지 확인할 수 있도록 발전소별로 남긴다.
    print("실적이 0이거나 없어 제외한 행")
    print(df[~valid].groupby("발전소명")["년월"].agg(["count", "min", "max"]))

    columns = ["발전소명", "호기명", "년월", "용량", "발전량", "이용률"]
    return df.loc[valid, columns].sort_values(["발전소명", "호기명", "년월"]).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="201301")
    parser.add_argument("--end", default="202403")
    parser.add_argument("--out", default="data/solar_generation.csv")
    args = parser.parse_args()

    xml = fetch_xml(args.start, args.end, get_key("DATA_GO_KR_KEY"))
    result = clean_solar(parse_records(xml))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{args.out} 저장: {len(result)}행")
