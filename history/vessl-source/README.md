# VESSL 원본 학습 실행 코드

GPU 배치 작업에 사용했던 실행 코드의 원본을 보관했다. 현재 저장소의 기본 진입점은 training/run_job.py다. 당시와 같은 디렉터리 구조로 실행하려면 이 폴더를 별도 작업 경로로 복사하고, Release에서 받은 training/models와 training/data를 작업 경로의 models와 data에 둔다. 원래 실행은 PyTorch 2.9.1+cu130, NumPy 2.2.6, einops 0.8.1 환경에서 수행했다. 개인 S3 전송 도우미와 볼륨 식별자는 포함하지 않았다.
