"""전체본에서만 사용한다. CPU로 각 조건 한 단계씩 실행하며 결과는 임시 폴더에 둔다."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
import train_controls as train  # noqa: E402


def main():
    runtime = train.load_runtime(TRAINING, "cpu")
    mf = runtime.manifest
    mf["gallery_ids"] = mf["gallery_ids"][:8]
    mf["validation_query_ids"] = mf["validation_query_ids"][:4]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        traces = []
        for method in ("D", "W", "M", "DW", "F"):
            assert train.run_case(runtime, folder, method, 42, 1) == "done"
            assert train.run_case(runtime, folder, method, 42, 1) == "skipped"
            paths = train.case_paths(folder, method, 42, 1)
            checkpoint, _ = train.load_model_from_checkpoint(runtime, paths.checkpoint)
            assert checkpoint["training_settings"] == train.training_settings_for(
                runtime, method
            )
            with np.load(paths.outputs, allow_pickle=False) as data:
                assert data["3"].shape == data["6"].shape == (12, 128)
            traces.append(json.loads(paths.batch_rng_hash.read_bytes()))
        for key in ["cpu_rng_end_sha256", "batch_id_trace_sha256"]:
            assert len({t[key] for t in traces}) == 1
    print("CPU 학습·저장·재로딩·완료 실험 재사용 점검 통과")


if __name__ == "__main__":
    main()
