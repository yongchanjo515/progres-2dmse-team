# Progres 압축 검증 부록

[실험 결과와 해석](결과보고서.md) · [분석 전 결정한 조건](설계.md) · [발표 그래프 1](01_CATH.png) · [발표 그래프 2](02_차원비교.png)

## 자료와 환경

- 공개 임베딩 세 파일은 Greener와 Jamali의 [Progres 모델과 DB, Zenodo v1.1.0](https://zenodo.org/records/18245422)에서 받았다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 조건으로 원본 .pt와 공개 모델에서 추출한 마지막 선형층 가중치 및 파생 투영 행렬을 포함한다. 파일은 수정 없이 제공하며 계산할 때만 FP16을 FP32로 변환했다. 공개 임베딩 파일의 체크섬은 load_sets.py에서 확인한다.
- [원 논문](https://academic.oup.com/bioinformaticsadvances/article/5/1/vbaf042/8107707) 및 [공식 저장소의 고정 버전](https://github.com/greener-group/progres/tree/94b2df3fcb1684acfdf69486d6ee0d95fcac5043/scripts/dataset)에서 분할 기준과 목록을 확인했다. sources.json은 초기 배포의 출처 기록이다. splits의 네 파일과 LICENSE-Progres를 포함한다.
- data/head_weight.npy는 공개 체크포인트의 graph_dec.4.weight다. basis.npy와 basis64.npy는 비중심 SVD의 왼쪽 특이벡터에서 얻은 방향이다. run.py에서 저장된 방향과 새로 구한 부분 공간을 검산한다. 정렬 실험은 저장소 루트 results와 training/data에서 F, D, DW의 출력 배열과 질의·DB 순서를 가져온다. 새 훈련이나 VESSL API 호출은 없다.
- 실행 확인 환경은 Mac M3, Python 3.11.8, NumPy 1.26.4, PyTorch 2.6.0 CPU다. 두 번째 속도 측정만 Python 3.9.6, NumPy 2.0.2로 실행했다. 그림 재생성은 선택 사항이며 Pillow와 한글 폰트가 필요하다.

## 실행 순서

기존 결과는 results에 있다. 아래 실험을 다시 실행하면 해당 CSV를 갱신하므로 원본을 보존하려면 복사본에서 실행한다. 이 디렉터리를 기준으로 실행한다. 검증만 할 때는 첫 번째 명령만 필요하다.

```bash
python3 check.py
```

전체 재실행은 다음과 같다. scale_runtime.py의 첫 실행에서 --prepare를 지정하면 중첩 DB 입력이 자동으로 만들어진다. 이후 다른 NumPy 환경에서 --prepare 없이 같은 입력을 쓸 수 있다.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 run.py
python3 cath_extra.py
python3 sensitivity.py
python3 alignment.py
python3 speed.py
python3 scale_runtime.py --prepare
python3 check.py
```

- run.py는 3개 DB 비교, 임의 투영, 차원별 비교와 초기 CATH의 동일 PDB 제외 민감도를 계산한다. 고정 난수는 20261213이다. 쿼리별 정답 수는 results/queries.csv에서 확인할 수 있다.
- cath_extra.py는 CATH의 추가 질의를 사용한다. 동일 PDB를 전부 제외하고 남은 정답을 다시 센다.
- sensitivity.py는 28~31개 방향 및 DB를 FP16으로 저장한 경우를 따로 점검한다. FP16 연산 가속을 검증한 실험이 아니다.
- alignment.py는 같은 항목의 3층, 6층 출력 쌍으로 무감독 선형 정렬을 적합한다. 이 실험은 이전 검증 분할에서만 수행했다.
- speed.py와 scale_runtime.py는 각각 공개 DB 전체와 고정된 중첩 DB의 속도를 측정한다. 결과는 실행 환경과 시스템 부하에 따라 달라진다.
- check.py는 질의 수준 집계, PDB 코드 분리, 전체 정렬과 부분 정렬의 일치, 시드 평균, 투영 기저를 검사한다. Python의 최적화 옵션은 사용하지 않는다.
- figures.py는 발표 그림을 만든다. 기본 AppleSDGothicNeo가 없으면 KOREAN_FONT 환경변수에 한글 글꼴 경로를 설정한다.
