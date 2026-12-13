"""保留 python -m evomind.runtime_eval 命令。"""

from evomind.evaluation.runtime_eval import main


if __name__ == "__main__":
    raise SystemExit(main())
