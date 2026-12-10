# 데이터

원자료는 저장소에 포함하지 않습니다. 아래 출처에서 직접 받아 주세요.

| 데이터 | 받는 곳 | 기간 |
| --- | --- | --- |
| 제주특별자치도 전체 전기자동차 충전 이력 데이터 | [공공데이터포털](https://www.data.go.kr/) 에서 데이터명 검색 | 2021-01-01 ~ 2022-06-30 |
| 종관기상관측(ASOS) 시간자료 (제주 4개 지점) | [기상청 기상자료개방포털](https://data.kma.go.kr/) | 같은 기간 |
| 특일 정보(공휴일) | [한국천문연구원 특일 정보 Open API](https://www.data.go.kr/data/15012690/openapi.do) | 같은 기간 |

## `hourly_features.csv` 형식

`src/` 의 스크립트는 1시간 단위로 정리한 아래 열을 사용합니다 (13,104행: 2021-01-01 00시 ~ 2022-06-30 23시).

| 열 | 설명 |
| --- | --- |
| `datetime` | 시각 (1시간 단위) |
| `target` | 그 시간의 제주 전체 충전 수요(kWh). 세션 충전량을 충전 시간과 겹치는 분만큼 비례 배분해 합산 |
| `temperature_mean_c`, `temperature_min_c`, `temperature_max_c` | 4개 지점 기온 |
| `rainfall_mean_mm`, `rainfall_max_mm`, `rain_yn` | 강수 |
| `snow_depth_max_cm`, `snowfall_3h_max_cm`, `snow_yn` | 적설 |
| `is_weekend`, `is_holiday`, `day_before_holiday`, `day_after_holiday` | 달력 변수 |

열 이름이 다르면 스크립트 위쪽 `CONFIG`에서 바꿔 쓰면 됩니다.
