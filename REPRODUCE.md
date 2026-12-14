# Progres 단백질 구조 검색에서 깊이 학습과 차원 학습의 효과

**연구 질문** · 같은 3층·32차원 출력에서 최종층만 미세조정한 모델보다 2D 모델이 더 잘 검색하는 이유는 무엇인가? 중간층을 직접 학습한 효과와 앞쪽 좌표를 별도로 학습한 효과를 분리해 비교했다.

[결과 분석 및 그래프](report/결과분석.md) · [추론부터 검색까지의 실제 예](report/추론과검색.md) · [모델별 평균](report/조건별.csv) · [시드별 결과](report/시드별.csv)

| 학습 조건 | 학습한 (층, 차원) | 3층·32 R@10 | 3층·32 R@100 |
|---|---|---:|---:|
| F | (6,128) | 30.84 | 59.43 |
| W | (6,128), (6,32) | 30.72 | 60.37 |
| D | (6,128), (3,128) | 39.31 | 78.68 |
| DW | 깊이 3·6과 길이 32·128의 네 조합 | 40.30 | 80.32 |
| M | 6층에서 8·16·32·64·128 | 31.03 | 61.51 |

검증 질의 100개와 DB 4,000개, 학습 시드 42~46의 평균(%)이다. DW − F는 +9.46%p였고 DW − D는 +0.99%p였다. 반복 사용한 검증셋이므로 이 결과의 일반화 범위는 제한된다. 연구의 동기는 [Li 등, 2D Matryoshka Sentence Embeddings](https://arxiv.org/abs/2402.14776)와 [Greener와 Jamali, Progres](https://pmc.ncbi.nlm.nih.gov/articles/PMC11974391/)에서 얻었다. 고정된 네 출력의 지도 대조 손실을 평균한 적용 실험이다.

## 1. 빠른 검산과 실제 검색 시연

저장소 루트에서 실행한다. Python 3.10~3.13을 권장한다. 검증 과정에 assert가 포함되어 있으므로 최적화 옵션은 사용하지 않는다. 아래 명령은 GPU와 VESSL 계정이 필요 없다.

```bash
python3 verify.py
```

Python 표준 라이브러리로 제출 파일의 SHA-256을 검사하고, 보관한 질의별 정답·적중 수 30,000행에서 평균 회수율 600개와 짝 비교 192개를 재계산한다. 순위를 새로 만들지는 않는다.

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
python3 -m unittest discover -s tests -v
```

이미 호환되는 NumPy가 있으면 설치 단계는 생략할 수 있다. demo.py는 DW 시드 42의 3층 실제 모델 출력(4,100 × 128)을 읽어 코사인 검색을 다시 수행한다. 앞 32개 점수 40.4824%, 임의 100조합 평균 41.3593%, 앞부분보다 높은 조합 수 81/100이 기준이다. 각 조합과 실제 상위 10개 후보는 generated 폴더에 기록된다. [예시 후보](example/example_top10.csv)와 [100개 좌표 조합](example/random_32.csv)도 포함했다.

## 2. 전체본에서 25개 결과 재분석

코드본에도 전체 분석 소스와 예시 1개, 통계 검산 자료, 결과표가 포함된다. 아래 명령부터는 results 폴더와 training/models, training/data/coords가 들어 있는 전체본이 필요하다. GitHub에서는 README에 안내된 Release ZIP을 풀어 이 경로를 구성한다.

```bash
python3 analysis/analyze_job.py
python3 analysis/paired_checks.py
python3 analysis/projection_checks.py
```

- analyze_job.py는 체크포인트 해시·학습 로그·배치 흐름을 점검하고 25개 결과 ZIP의 out.npz에서 순위를 다시 계산한다. 무작위 부분집합 100개와 선형 회귀가 포함되어 수 분이 걸릴 수 있다. 핵심 회수율과 짝 비교만 계산하려면 첫 명령에 `--draws 0`을 붙인다.
- paired_checks.py는 앞부분을 제외한 96개에서 32개를 비복원 추출하고 서로 다른 깊이에서 얻은 DB와 질의의 호환성을 평가한다.
- projection_checks.py는 정규화한 DB 벡터에 PCA 및 비중심 SVD를 적합한다. 검증 질의와 정답 라벨은 투영 방향을 구하는 데 사용하지 않는다. 안정 정렬로 후보 겹침과 회수율을 재계산한다.
- 결과는 generated에 기록되고 보관한 report는 유지된다. report/투영과절단.csv에는 추가 짝 비교도 포함했다. 고정된 두 그래프는 report의 CSV를 사용해 `python3 analysis/result_figures.py`로 다시 그릴 수 있다. 이 선택 기능은 Pillow와 한글 글꼴을 사용한다. 기본 글꼴이 없는 경우 KOREAN_FONT에 글꼴 파일 경로를 지정한다.

## 3. 전체본에서 모델 추론과 학습 확인

원래 GPU 실행 환경은 PyTorch 2.9.1+cu130, NumPy 2.2.6, einops 0.8.1이다. PyTorch는 장치에 맞는 빌드를 사용한다. CPU 재검산에는 PyTorch 2.6.0도 사용했다. 설치된 einops가 없을 경우 호환되는 환경에서 PyTorch의 functorch.einops를 사용할 수 있다.

```bash
python3 -m pip install -r training/requirements.txt
python3 analysis/verify_models.py
python3 tests/smoke_training.py
```

첫 검사는 신규 체크포인트 15개를 CPU로 로드해 각각 DB 8개와 질의 8개를 다시 추론한다. 두 번째는 다섯 조건을 각 1단계만 학습하고 12개 표본의 저장·재로딩을 확인한 뒤 임시 결과를 정리한다. 정식 성능 평가는 아니다.

### 선택 실행 · 새 GPU 학습

```bash
python3 training/run_job.py pilot runs/pilot
python3 training/run_job.py full runs/full
```

pilot은 D 시드 42, full은 D·W·M 각 5개 시드를 3,000단계 새로 학습한다. 두 명령은 독립적인 예다. pilot 결과를 계속 사용하려면 두 번째에도 같은 출력 폴더를 쓴다. full은 기존 F·DW 가중치 각 5개를 재추론한다. CUDA와 충분한 시간이 필요하며 자동으로 클라우드 자원을 생성하지 않는다. 새 출력 폴더를 `python3 analysis/analyze_job.py --results runs/full --out generated/new_run`으로 분석할 수 있다. 부동소수점 연산 등 환경 차이로 재학습 수치가 달라질 수 있다.

다섯 조건을 모두 새로 학습하려면 다음 명령을 별도 실행한다. 이 명령은 모델별 폴더를 보관한다. run_job.py의 ZIP 형식과 구분한다.

```bash
python3 training/train_controls.py --package training --out runs/all --device cuda --methods F W D DW M --seeds 42 43 44 45 46 --steps 3000
```

## 4. 자료 위치 및 범위

- training에는 원본 Progres 그래프 연산, 공유 헤드, 정규화, SupCon, 학습 루프와 결과 저장 코드가 있다. analysis에는 회수율·좌표 선택·차원 축소·통계 분석 코드가 있다. training/data/scale_manifest.json에 실제 사용한 ID 및 family가 있다.
- history에는 이전 전용 모델 비교와 증류·헤드 분리 실험의 집계표 및 코드가 있다. source_v0.1.0.zip은 과거 실험의 스크립트와 메타데이터를 보존한 참고용 묶음이다. 과거 경로·의존성에 맞춘 실행 스크립트는 현재의 진입점이 아니다. 전체본의 `python3 history/recheck.py generated/old.csv`로 original_logs.zip의 59개 모델 로그를 다시 집계할 수 있다. 새로운 출력 파일명을 사용한다. 과거 59개 가중치 전체는 포함하지 않았다.
- 계정별 파일 전송 코드와 임시 인증 설정은 제외했다. VESSL 업로드 파일과 최종 제출용 폴더의 경로는 다르다. 최종본은 데이터와 학습 코드를 training에 풀어 놓았고 반복되는 임베딩 분석 코드는 analysis에서 공용으로 읽는다.
- [출처와 라이선스](THIRD_PARTY_NOTICES.md) · [원본 출처와 체크섬](provenance.json) · [Progres 라이선스](vendor/LICENSE)
