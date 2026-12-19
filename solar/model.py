"""월별 발전량 예측 모델을 시간 순서대로 검증하고, 단순 기준선과 비교한다.

실행: python -m solar.model data/boryeong.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR

FEATURES = ["평균기온(°C)", "월합강수량(00~24h만)(mm)"]
TARGET = "발전량"

# (학습 끝, 시험 끝). 앞에서부터 약 7:3으로 나누며 기간을 늘린다. 원본과 같은 구간이다.
WINDOWS = [(10, 14), (19, 27), (29, 41), (39, 56), (48, 69)]

# 이름: (모델, 탐색할 값)
MODELS = {
    "AdaBoost": (
        AdaBoostRegressor(random_state=42),
        {"learning_rate": [0.05, 0.1, 0.5, 1.0], "loss": ["linear", "square", "exponential"]},
    ),
    "RandomForest": (
        RandomForestRegressor(random_state=42),
        {"min_samples_leaf": [1, 2, 3]},
    ),
    "SVR": (
        # 스케일러를 파이프라인에 넣어 학습 구간의 값으로만 맞춘다.
        make_pipeline(MinMaxScaler(), SVR()),
        {"svr__C": [1, 10, 100]},
    ),
}


def vif(features):
    """분산팽창계수. 열마다 나머지 열로 회귀해 1 / (1 - R^2)를 구한다.

    상수항을 넣지 않으면 평균이 0에서 먼 변수(습도, 운량 등)의 값이 부풀려진다.
    """
    result = {}
    for column in features.columns:
        y = features[column].to_numpy(float)
        others = features.drop(columns=column).to_numpy(float)
        x = np.column_stack([np.ones(len(y)), others])
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        result[column] = ((y - y.mean()) ** 2).sum() / (residual**2).sum()
    return pd.Series(result, name="VIF").sort_values()


def seasonal_baseline(train_y, test_index):
    """기준선: 학습 구간의 같은 달 평균. 같은 달이 없으면 전체 평균."""
    by_month = train_y.groupby(train_y.index.month).mean()
    return np.array([by_month.get(month, train_y.mean()) for month in test_index.month])


def evaluate(table, features=FEATURES, windows=WINDOWS):
    """구간마다 학습 데이터 안에서만 값을 고르고, 그 뒤 기간으로 시험한다."""
    table = table.sort_index()
    if len(table) < windows[-1][1]:
        raise ValueError(f"최소 {windows[-1][1]}개월이 필요합니다. 현재 {len(table)}개월")

    rows = []
    for number, (train_end, test_end) in enumerate(windows, start=1):
        train, test = table.iloc[:train_end], table.iloc[train_end:test_end]
        predictions = {"기준선(같은 달 평균)": seasonal_baseline(train[TARGET], test.index)}

        for name, (model, grid) in MODELS.items():
            search = GridSearchCV(
                model, grid, cv=TimeSeriesSplit(3), scoring="neg_mean_absolute_percentage_error"
            )
            search.fit(train[features], train[TARGET])
            predictions[name] = search.predict(test[features])

        for name, predicted in predictions.items():
            rows.append({
                "모델": name,
                "구간": number,
                "RMSE": root_mean_squared_error(test[TARGET], predicted),
                "MAPE": mean_absolute_percentage_error(test[TARGET], predicted),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--encoding", default="cp949")
    args = parser.parse_args()

    data = pd.read_csv(args.csv, encoding=args.encoding, parse_dates=["년월"], index_col="년월")
    scores = evaluate(data)
    print(scores.pivot(index="모델", columns="구간", values="MAPE").round(3))
    print(scores.groupby("모델")[["RMSE", "MAPE"]].mean().round(3).sort_values("MAPE"))
