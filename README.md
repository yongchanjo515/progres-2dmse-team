# 2D Matryoshka Representation Learning for Protein Structure Retrieval

자연어처리 최종 프로젝트 · Team 1

2D Matryoshka의 아이디어를 단백질 구조 검색 모델 Progres에 적용했다. 중간층 검색의 개선에 깊이 학습과 차원 학습이 각각 얼마나 기여하는지 비교하고, 장거리 접촉과 가중치 기반 SVD 압축을 별도로 평가했다.

[발표 자료](presentation/Progres_Revised.pdf) · [재현 방법](REPRODUCE.md) · [결과 보고서](report/결과분석.md) · [출처 및 라이선스](THIRD_PARTY_NOTICES.md)

## 주요 결과

| 학습·압축 조건 | 3층·32차원 Recall@10 |
|---|---:|
| F · 최종층 128차원만 학습 | 30.84% |
| W · 최종층에서 32·128차원 학습 | 30.72% |
| D · 3·6층에서 128차원 학습 | 39.31% |
| DW · 3·6층과 32·128차원의 네 출력 학습 | 40.30% |
| D + SVD · 가중치 기반 투영을 학습 후 적용 | 42.17% |

- **학습 효과.** 3층·32차원에서 2D 학습은 베이스라인보다 9.46%p 높았다. 중간층 학습만 추가한 효과는 +8.47%p, 여기에 32차원 학습을 더한 효과는 +0.99%p였다. 같은 2D 모델에서 6층·128차원과 3층·32차원 사이에는 18.21%p의 차이가 남았다.
- **장거리 접촉.** 학습한 2D 모델과 검색 DB를 고정하고 질의 그래프에서 같은 수의 간선을 제거했다. 장거리 접촉 제거 시 3층 Recall@10이 무작위 제거보다 3.12%p 더 낮았다. 접촉 제거는 구조적 단서와 그래프 경로를 함께 바꾸므로 각 효과를 분리할 수 없다.
- **압축.** Depth-only의 3층·128차원 벡터를 공개 모델의 출력층 가중치에서 구한 SVD 방향 32개에 투영하자 평균 Recall@10은 42.30%에서 42.17%로 변했다. 벡터당 저장량은 동일 정밀도에서 75% 감소했다. 6층에서는 압축 전후 평균 Recall@10이 58.29%로 같았다.

표는 SCOPe 검증 질의 100개, DB 4,000개, 학습 시드 42–46의 평균이다. 검증 질의의 도메인 ID는 미세조정 데이터 및 DB에서 제외했다. 패밀리 단위 중복이 있고 동일 검증 집합을 재사용했다. 미지의 패밀리와 다른 모델에 대한 일반화에는 추가 평가가 필요하다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| [training/](training/) | 모델, 지도 대조 손실, 미세조정 및 GPU 배치 작업 |
| [analysis/](analysis/) · [report/](report/) | 회수율, 질의별 적중 기록, 짝 비교, 차원 축소 |
| [experiments/](experiments/) | 좌표 선택, 접촉 제거, 구조 분류별 분석, 확장 DB와 CPU 시간 |
| [history/](history/) | 이전 실험 코드와 요약 |
| [presentation/](presentation/) | 영문 장표, 발표 대본, LaTeX |

## 빠른 검산

저장소 루트에서 실행한다. 첫 명령은 Python 표준 라이브러리로 저장된 질의별 적중 수를 집계한다. 데모는 NumPy로 저장된 임베딩을 읽어 실제 코사인 검색을 다시 수행한다.

```bash
python3 verify.py
python3 -m pip install -r requirements.txt
python3 demo.py
python3 -m unittest discover -s tests -v
```

## 체크포인트 및 원본 결과

[최종 실험 릴리스 v0.2.0](https://github.com/yongchanjo515/progres-2dmse-team/releases/tag/v0.2.0)에서 필요한 ZIP을 받아 **저장소 루트**에 풀면 된다. ZIP별 SHA-256은 [RELEASE_ASSETS.json](RELEASE_ASSETS.json)에 있다.

| ZIP | 포함 파일 |
|---|---|
| `progres-data.zip` | 전처리된 SCOPe 좌표 6,475개. ID 및 분할은 `training/data/` |
| `progres-weights.zip` | 공개 초기 가중치, F·DW 체크포인트 각 5개 |
| `progres-runs.zip` | F·W·D·DW·M × 5시드 원본 ZIP 25개, 공개 모델 출력, 초기 로그. W·D·M 체크포인트 15개는 개별 실행 ZIP 안의 `checkpoint_*.pt` |
| `progres-extra-arrays.zip` | 접촉 제거 실험 원본 NPZ, 확장 평가용 공개 DB 임베딩·시간 측정 입력 |

```bash
unzip -n /path/to/progres-data.zip
unzip -n /path/to/progres-weights.zip
unzip -n /path/to/progres-runs.zip
unzip -n /path/to/progres-extra-arrays.zip
```

[주 실험 재현](REPRODUCE.md)과 [추가 실험 재현](experiments/README.md)에 코드별 실행 방법이 있다. 결과를 재계산하는 일부 스크립트는 기존 CSV를 갱신하므로 결과 사본이 필요하면 별도 체크아웃에서 실행한다.

[초기 실험 릴리스 v0.1.0](https://github.com/yongchanjo515/progres-2dmse-team/releases/tag/v0.1.0)은 전용 모델과 증류 등 초기 실험의 코드, 체크포인트 59개, 공개 초기 가중치 및 실행 기록을 담고 있다. F·DW 각 5개는 최종 실험에서 재사용했다. 초기 실험을 재현하려면 해당 릴리스의 네 ZIP을 별도 디렉터리에 풀고 압축에 포함된 안내를 따른다.

## 참고 자료

- Li et al. (2024), [2D Matryoshka Sentence Embeddings](https://arxiv.org/abs/2402.14776). 이번 프로젝트는 고정된 네 출력에 지도 대조 손실을 적용했다.
- Greener & Jamali (2025), [Fast protein structure searching using structure graph embeddings](https://academic.oup.com/bioinformaticsadvances/article/5/1/vbaf042/8107707) · [공개 모델 및 임베딩](https://zenodo.org/records/18245422).
