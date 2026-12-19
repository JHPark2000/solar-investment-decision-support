"""관측소가 없는 발전소 위치의 기상값을 주변 관측소로 추정한다 (IDW, 역거리 가중).

실행: python -m solar.weather data/서천기후.csv
"""
import argparse

import numpy as np
import pandas as pd

# 이름: (위도, 경도)
STATIONS = {
    "금산": (36.1056536, 127.48185),
    "보령": (36.32724, 126.55744),
    "부여": (36.27242, 126.92078),
    "서산": (36.77655689, 126.49390764),
    "천안": (36.76217, 127.29282),
    "홍성": (36.65759, 126.68772),
}
SEOCHEON = (36.1469190, 126.500355)


def clean_weather(raw, fill_columns=("평균상대습도(%)", "평균풍속(m/s)")):
    """날짜 형식을 맞추고, 결측은 같은 관측소의 직전 달 값으로 채운다."""
    df = raw.copy()
    df["일시"] = pd.to_datetime(df["일시"].str.replace("/", "-"), format="%y-%m").dt.strftime("%Y-%m")
    df = df.sort_values(["지점명", "일시"]).reset_index(drop=True)
    columns = list(fill_columns)
    # 관측소로 묶지 않고 채우면 다른 관측소의 값이 흘러 들어올 수 있다.
    df[columns] = df.groupby("지점명")[columns].ffill()
    return df


def distance(target, station, method="km"):
    """method='km'는 실제 거리(haversine), 'degree'는 원본의 위경도 좌표 거리."""
    if method == "degree":
        return np.hypot(target[0] - station[0], target[1] - station[1])
    lat1, lon1, lat2, lon2 = np.radians([*target, *station])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def idw_weights(target, stations=STATIONS, power=2, method="km"):
    """관측소별 가중치(합계 1). 가까울수록 크다."""
    d = pd.Series({name: distance(target, point, method) for name, point in stations.items()})
    if (d == 0).any():  # 관측소와 같은 위치면 그 관측소 값을 그대로 쓴다.
        return (d == 0).astype(float)
    weights = 1 / d**power
    return weights / weights.sum()


def interpolate(weather, target, stations=STATIONS, power=2, method="km"):
    """월별로 관측소 값을 가중 평균한다. 값이 없는 관측소는 그 달 계산에서 뺀다."""
    weights = idw_weights(target, stations, power, method)
    result = {}
    for column in weather.columns.drop(["지점명", "일시"]):
        # 행 = 월, 열 = 관측소. 행 번호가 아니라 날짜로 맞춘다.
        table = weather.pivot(index="일시", columns="지점명", values=column)[weights.index]
        used = table.notna() * weights
        result[column] = (table * weights).sum(axis=1) / used.sum(axis=1)
    return pd.DataFrame(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--out", default="data/seocheon_weather.csv")
    args = parser.parse_args()

    weather = clean_weather(pd.read_csv(args.csv, encoding="cp949"))
    interpolate(weather, SEOCHEON).to_csv(args.out, encoding="utf-8-sig")
    print(f"{args.out} 저장")
