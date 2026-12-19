"""여기서 쓰는 값은 동작 확인용 가상 데이터다. 실제 실적이나 성능이 아니다."""
import numpy as np
import pandas as pd
import pytest
import requests

from solar import collect, map as plant_map, model, weather

XML = """<response><body><items>
<item><orgnm>A태양광</orgnm><ym>202301</ym><hokinm>1</hokinm><capacity>1</capacity>
  <qvodgen>100</qvodgen><uper>12.5</uper><gennm>태양력</gennm></item>
<item><orgnm>B화력</orgnm><ym>202301</ym><hokinm>1</hokinm><capacity>500</capacity>
  <qvodgen>9000</qvodgen><tper>40</tper><uper>80</uper><gennm>기력</gennm></item>
<item><orgnm>A태양광</orgnm><ym>202302</ym><hokinm>1</hokinm><capacity>1</capacity>
  <qvodgen>0</qvodgen><uper>0</uper><gennm>태양력</gennm></item>
</items></body></response>"""


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code, self.payload = status_code, payload

    def json(self):
        return self.payload


# ---------- 수집 ----------
def test_빠진_태그가_있어도_다른_레코드로_값이_밀리지_않는다():
    df = collect.parse_records(XML)
    assert pd.isna(df.loc[0, "열효율"])  # 첫 레코드에는 tper가 없다.
    assert df.loc[1, "열효율"] == "40"


def test_태양광만_남기고_실적_0은_제외한다():
    df = collect.clean_solar(collect.parse_records(XML))
    assert df[["발전소명", "년월", "발전량"]].values.tolist() == [["A태양광", "2023-01", 100]]


def test_레코드가_없으면_API_메시지를_보여준다():
    with pytest.raises(ValueError, match="SERVICE KEY"):
        collect.parse_records("<r><resultMsg>SERVICE KEY ERROR</resultMsg></r>")


def test_연결_오류_메시지에_인증키가_남지_않는다(monkeypatch):
    def fail(url, params, timeout):
        raise requests.ConnectionError(f"{url}?ServiceKey={params['ServiceKey']}")

    monkeypatch.setattr(requests, "get", fail)
    with pytest.raises(RuntimeError) as error:
        collect.fetch_xml("202301", "202302", "secret-key")
    assert "secret-key" not in str(error.value)


# ---------- 기상 보간 ----------
def make_weather(months=5):
    rng = np.random.default_rng(0)
    dates = pd.period_range("2018-08", periods=months, freq="M").strftime("%Y-%m")
    return pd.concat([
        pd.DataFrame({"지점명": name, "일시": dates, "평균기온(°C)": rng.normal(15, 8, months)})
        for name in weather.STATIONS
    ], ignore_index=True)


def original_idw(df, target, months):
    """원본 노트북의 반복문 계산을 그대로 옮긴 것."""
    total, weighted = 0, 0
    for j, (lat, lon) in enumerate(weather.STATIONS.values()):
        w = 1 / (((target[0] - lat) ** 2 + (target[1] - lon) ** 2) ** 0.5) ** 2
        total += w
        weighted += w * np.array(df["평균기온(°C)"].iloc[j * months:(j + 1) * months])
    return weighted / total


def test_정리한_보간_코드가_원본_계산과_일치한다():
    df = make_weather()
    result = weather.interpolate(df, weather.SEOCHEON, method="degree")
    np.testing.assert_allclose(result["평균기온(°C)"], original_idw(df, weather.SEOCHEON, 5))


def test_행_순서가_섞여도_보간_결과가_같다():
    df = make_weather()
    shuffled = df.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(
        weather.interpolate(df, weather.SEOCHEON), weather.interpolate(shuffled, weather.SEOCHEON)
    )


def test_값이_없는_관측소는_빼고_평균한다():
    df = make_weather()
    df["평균기온(°C)"] = 10.0
    df.loc[df["지점명"] == "보령", "평균기온(°C)"] = np.nan
    result = weather.interpolate(df, weather.SEOCHEON)
    np.testing.assert_allclose(result["평균기온(°C)"], 10.0)


def test_결측을_다른_관측소_값으로_채우지_않는다():
    raw = pd.DataFrame({
        "지점명": ["금산", "금산", "보령", "보령"],
        "일시": ["18/08", "18/09", "18/08", "18/09"],
        "평균상대습도(%)": [70, np.nan, np.nan, 80],
        "평균풍속(m/s)": [1, 1, 1, 1],
    })
    filled = weather.clean_weather(raw)["평균상대습도(%)"].tolist()
    assert filled[:2] == [70, 70]
    assert np.isnan(filled[2])  # 보령의 첫 달은 앞선 값이 없으므로 빈 채로 둔다.


# ---------- 모델 검증 ----------
def test_VIF는_평균이_크다는_이유로_부풀지_않는다():
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"습도": rng.normal(75, 5, 200), "운량": rng.normal(5, 0.3, 200)})
    assert model.vif(features).max() < 1.1


def test_기준선은_학습_구간의_같은_달_평균이다():
    index = pd.date_range("2016-01", periods=24, freq="MS")
    train = pd.Series(np.arange(24.0), index=index)
    result = model.seasonal_baseline(train, pd.DatetimeIndex(["2018-01-01"]))
    assert result[0] == (0 + 12) / 2


def test_모든_구간에서_기준선과_모델을_함께_평가한다():
    rng = np.random.default_rng(0)
    index = pd.date_range("2013-03", periods=70, freq="MS")
    season = np.sin(2 * np.pi * index.month / 12)
    table = pd.DataFrame({
        "평균기온(°C)": 13 - 12 * season + rng.normal(0, 1, 70),
        "월합강수량(00~24h만)(mm)": rng.gamma(2, 50, 70),
        "발전량": 100 + 20 * season + rng.normal(0, 5, 70),
    }, index=index)
    scores = model.evaluate(table)
    assert len(scores) == 5 * 4
    assert scores[["RMSE", "MAPE"]].notna().all().all()


# ---------- 지도 ----------
def test_주소를_찾지_못하면_주소를_알려준다(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(payload={"documents": []}))
    with pytest.raises(ValueError, match="없는 주소"):
        plant_map.geocode("없는 주소", "key")


def test_좌표가_같은_발전소는_한_마커에_함께_표시한다():
    plants = pd.read_csv("data/plants.csv")
    html = plant_map.draw_map(plants).get_root().render()
    assert "보령수상태양광, 보령태양광" in html
    assert html.count("L.marker(") == 11  # 발전소 12곳, 좌표 11곳
