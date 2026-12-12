"""Score answers on the dev set: manual grades first, then an LLM judge (1/5)."""

import json
from pathlib import Path

DEV_SET = Path(__file__).parent / "dev_set.jsonl"


def load_dev_set(path: Path = DEV_SET) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def judge(question: str, reference: str, prediction: str) -> bool:
    # LLM 评委：判断 prediction 是否和 reference 一致
    raise NotImplementedError


def run_evaluation() -> dict:
    # 输出准确率，并把每题结果分成 retrieval_error / answer_error
    raise NotImplementedError


if __name__ == "__main__":
    print(run_evaluation())
