# 추가 실험 재현

저장소 루트에서 실행한다. 먼저 README의 해당 Release ZIP을 풀어 둔다. 모델을 실행하는 실험은 장치에 맞는 PyTorch와 einops가 필요하다. GPU 학습 명령과 환경은 [REPRODUCE.md](../REPRODUCE.md)를 참고한다.

| 목적 | 명령 |
|---|---|
| 동일한 좌표 200세트와 SVD 비교 | `python3 experiments/coordinates/compare_32d.py new_results.csv` |
| 구조 계층·길이별 분석 | `python3 experiments/structure/structural.py`, 같은 폴더의 `hierarchy.py`, `lengths.py` |
| 접촉 제거 실험 검산 | `python3 experiments/contacts/check.py` |
| 확대 DB 및 CATH 검산 | `python3 experiments/scale/check.py` |
| 이전 학습 로그 집계 | `python3 history/recheck.py old_results.csv` |

- [접촉 제거 실험](contacts/README.md)에는 CPU 재추론과 통계 재계산 순서가 있다.
- [확대 DB 검증](scale/README.md)에는 원본 임베딩 출처와 재실행 순서가 있다.
- [초기 실험 검산](audit/실험_검증과_최종_설계.md)은 v0.1.0 배포본 기준이다. 원본 ZIP을 저장소 루트의 `archive/`에 두면 `experiments/audit/recheck.py`로 다시 집계할 수 있다.
