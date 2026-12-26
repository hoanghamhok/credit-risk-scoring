"""Chạy dự án từ dữ liệu thô tới báo cáo giám sát.

    python run_pipeline.py                     chạy tất cả các bước
    python run_pipeline.py scorecard business  chỉ chạy lại vài bước
"""
import sys
import time

from credit_risk.pipeline import STEPS


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # cửa sổ lệnh Windows mặc định không in được tiếng Việt
    chosen = sys.argv[1:] or list(STEPS)
    unknown = [name for name in chosen if name not in STEPS]
    if unknown:
        sys.exit(f"Không có bước {', '.join(unknown)}. Các bước: {', '.join(STEPS)}")
    for name in chosen:
        print(f"\n=== {name}: {STEPS[name].__doc__.splitlines()[0]}", flush=True)
        start = time.perf_counter()
        STEPS[name]()
        print(f"--- xong sau {time.perf_counter() - start:.0f} giây", flush=True)


if __name__ == "__main__":     # bắt buộc trên Windows vì dò tham số chạy nhiều tiến trình
    main()
