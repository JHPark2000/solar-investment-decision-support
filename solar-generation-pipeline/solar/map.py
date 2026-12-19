"""발전소 위치를 지도에 표시한다.

실행: python -m solar.map            (저장된 좌표 사용, 인증키 불필요)
      python -m solar.map --geocode  (카카오 API로 좌표를 다시 조회)
"""
import argparse
from pathlib import Path

import folium
import pandas as pd
import requests

from solar.config import get_key

GEOCODE_URL = "https://dapi.kakao.com/v2/local/search/address.json"


def geocode(address, api_key):
    """주소를 (위도, 경도)로 바꾼다."""
    response = requests.get(
        GEOCODE_URL,
        params={"query": address},
        headers={"Authorization": f"KakaoAK {api_key}"},
        timeout=10,
    )
    if response.status_code != 200:
        raise RuntimeError(f"카카오 API 오류: HTTP {response.status_code}")
    documents = response.json()["documents"]
    if not documents:
        raise ValueError(f"주소를 찾지 못했습니다: {address}")
    return float(documents[0]["y"]), float(documents[0]["x"])


def draw_map(plants):
    """발전소명, 위도, 경도, 색상 열이 있는 표로 지도를 만든다."""
    m = folium.Map(location=(plants["위도"].mean(), plants["경도"].mean()), zoom_start=7)
    # 좌표가 같은 발전소는 마커가 겹쳐 하나만 보이므로 한 마커에 이름을 함께 적는다.
    for (lat, lon), group in plants.groupby(["위도", "경도"]):
        folium.Marker(
            (lat, lon),
            tooltip=", ".join(group["발전소명"]),
            icon=folium.Icon(color=group["색상"].iloc[0]),
        ).add_to(m)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geocode", action="store_true")
    parser.add_argument("--out", default="output/map.html")
    args = parser.parse_args()

    plants = pd.read_csv("data/plants.csv")
    if args.geocode:
        key = get_key("KAKAO_REST_KEY")
        plants[["위도", "경도"]] = [geocode(address, key) for address in plants["주소"]]
        plants.to_csv("data/plants.csv", index=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    draw_map(plants).save(args.out)
    print(f"{args.out} 저장")
