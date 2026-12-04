# ⚽ Soccer Lens

**데이터라는 렌즈(Lens)로 축구의 이면을 분석합니다.**
질문을 정하고, 데이터를 수집·가공·시각화해 축구적으로 해석하는 프로젝트입니다.

📝 블로그: [omni-soccer.tistory.com](https://omni-soccer.tistory.com/)

![대한민국 vs 포르투갈 결승골 시퀀스](./Tactics_lab/World_cup/2022/kor_goal_sequence.gif)

## 📌 프로젝트

| 프로젝트 | 질문 | 데이터 |
|---|---|---|
| [2022 카타르 월드컵 리와인드](#1-2022-카타르-월드컵-리와인드) | 대한민국의 90분은 어디서 갈렸나 | StatsBomb Open Data |
| [RC 랑스 25/26 분석](#2-rc-랑스-202526-시즌-분석) | 랑스의 성적 비결은 무엇인가 | football-data.co.uk |
| [선수 시장가치 분석](#3-선수-시장가치-분석) | 몸값 상위 선수는 어디에 몰려 있나 | Transfermarkt |
| [영상 분석](#4-영상-분석-실험-단계) | 영상에서 선수 위치를 읽을 수 있나 | 경기 영상 |

## 1. 2022 카타르 월드컵 리와인드

대한민국의 조별리그 경기를 이벤트 데이터로 다시 분석합니다.

| 경기 | 결과 | 노트북 | 블로그 |
|---|---|---|---|
| vs 우루과이 | 0-0 | [korea_uruguay.ipynb](./Tactics_lab/World_cup/2022/korea_uruguay.ipynb) | [글 보기](https://omni-soccer.tistory.com/24) |
| vs 가나 | 2-3 | [korea_ghana.ipynb](./Tactics_lab/World_cup/2022/korea_ghana.ipynb) | [글 보기](https://omni-soccer.tistory.com/28) |
| vs 포르투갈 | 2-1 | [korea_portugal.ipynb](./Tactics_lab/World_cup/2022/korea_portugal.ipynb) | [글 보기](https://omni-soccer.tistory.com/33) |

**포르투갈전 후반:** 대한민국은 점유율 30%였지만 슈팅 7개, xG 0.68을 기록했습니다(포르투갈 슈팅 3개, xG 0.10).
다만 xG 0.68 중 0.42는 결승골 한 장면에서 나왔습니다.

| 포르투갈 선제골 | 대한민국 동점골 |
|---|---|
| ![포르투갈 선제골](./Tactics_lab/World_cup/2022/A_portugal_goal.png) | ![대한민국 동점골](./Tactics_lab/World_cup/2022/B_korea_goal.png) |

## 2. RC 랑스 2025/26 시즌 분석

리그앙 2025/26 시즌을 **2위**(승점 70, 66득점 35실점)로 마친 RC 랑스를 리그 18개 팀과 비교했습니다.

- 실점 35골은 파리 생제르맹(29골) 다음으로 적었습니다.
- 공격 효율(슈팅 대비 득점), 득점 시간대, 수비 지표, 경고 점수를 비교했습니다.
- [분석 노트북](./Tactics_lab/Ligue_1/Lens_Project/Data_Analysis/Ligue_1_lens_dashboard.ipynb) · [전처리 코드](./Tactics_lab/Ligue_1/Lens_Project/Data_Analysis/Ligue_1_lens_data.py) · 블로그 [#1 효율 축구](https://omni-soccer.tistory.com/16) · [#2 리그 내 위치](https://omni-soccer.tistory.com/19)

## 3. 선수 시장가치 분석

Transfermarkt의 시장가치 상위 선수 데이터를 수집해 분포를 살펴봤습니다(2026년 초 수집).

- [수집 코드](<./Transfermarkt-Value-Analysis(TVA)/World/world_tva_data.py>) · [분석 노트북](<./Transfermarkt-Value-Analysis(TVA)/World/world_tva_dashboard.ipynb>)

### 몸값 상위 50명
![몸값 상위 50명](./world_top_50.png)

### 상위 50명의 국적 비중
![상위 50명 국적 비중](./top_50_nations.png)

### 상위 8명의 나이와 몸값
![상위 8명의 나이와 몸값](./aging_curve_top8.png)

> 표본이 8명이므로 일반적인 에이징 커브로 해석하기에는 한계가 있습니다.

## 4. 영상 분석 (실험 단계)

YOLOv8과 OpenCV로 경기 영상에서 선수를 탐지·추적하고, 유니폼 색상으로 팀을 구분해 공격·압박·수비 장면을 표시합니다.

- [코드 보기](./Tactics_lab/Ligue_1/Lens_Project/Video_Analysis)
- 한계: 거리는 화면 픽셀 기준이며 실제 경기장 좌표로 변환하지 않았습니다.
- 원본 영상은 저장소에 포함하지 않습니다.

## 🛠 사용 기술

- **데이터:** Python, pandas, NumPy, requests, BeautifulSoup
- **시각화:** Matplotlib, Seaborn, mplsoccer
- **영상:** OpenCV, Ultralytics YOLOv8
- **환경:** Jupyter Notebook (VS Code)

## 🚀 실행 방법

```bash
git clone https://github.com/0jyyyyy/Soccer_Lens.git
cd Soccer_Lens
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

- 노트북은 VS Code에서 위 가상환경을 커널로 선택해 실행합니다.
- 차트의 한글 표시에는 맑은 고딕 또는 나눔고딕 글꼴이 필요합니다.
- 영상 분석 코드는 사용자 폴더의 `Videos/LENS_video/STADE REN`에 영상이 있어야 합니다.

## 📚 데이터 출처

- [StatsBomb Open Data](https://github.com/statsbomb/open-data)
- [football-data.co.uk](https://www.football-data.co.uk/)
- [Transfermarkt](https://www.transfermarkt.com/)