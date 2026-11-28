#!/usr/bin/env python3
"""Đo ứng viên với các bot vòng thử của lớp (thế chuẩn, đổi bên, mỗi bot giữ ngân sách của nó).

    set CLASS_BOTS=<thư mục chứa các file 2412xxxx.py của vòng thử>    (Windows; bash: export ...)
    python tools/class_gauntlet.py az_trap,MSSV --reps 4 --workers 4
    python tools/class_gauntlet.py az_trap --scales 1,0.8,0.6           # phép đo "nhiều nhánh"

Ứng viên = tên file trong submissions/ (giữ nguyên TIME_BUDGET của file, đổi bằng --budget).
--scales: thêm bản của mỗi bot lớp với các hằng số thời gian nhân k (như máy chấm nhanh/chậm hơn).
Bot lớp chỉ được chép vào logs/class_run/ (không commit) để chạy, không sửa gì khác.
Bỏ qua bot có tên trong --skip (vd bài của chính nhóm mình).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "wrongway-student" / "wrongway"
RUN = ROOT / "logs" / "class_run"
BUDGET_PATTERNS = [   # (tiền tố)(số) của các hằng số ngân sách thường gặp trong bot lớp
    r"^(TIME_BUDGET\w* *= *)([0-9.]+)", r"^(TIME_LIMIT *= *)([0-9.]+)", r"^(TIME_MAX *= *)([0-9.]+)",
    r"^(HARD_CAP *= *)([0-9.]+)", r"^(TIME_HARD *= *)([0-9.]+)", r"^(BUDGET_K *= *)([0-9.]+)",
    r"^(NCAP *= *)([0-9.]+)", r"(def __init__\(self, budget=)([0-9.]+)", r'("TIME_HARD": )([0-9.]+)',
]


def scaled(code, k):
    for pat in BUDGET_PATTERNS:
        code = re.sub(pat, lambda m: m.group(1) + repr(round(float(m.group(2)) * k, 4)), code, flags=re.M)
    return code


def play(a, b, timeout):
    os.chdir(RUN / "cwd")                      # có bot ghi file log vào thư mục hiện tại
    sys.path.insert(0, str(ARENA))
    from arena import run_match
    r = run_match(RUN / (a + ".py"), RUN / (b + ".py"), seed=42, timeout=timeout)
    bad = [s["timeout"] + s["error"] + s["invalid"] for s in r["stats"]]
    return a, b, r["winner"], bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scales", default="1")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--timeout", type=float, default=1.0)
    ap.add_argument("--skip", default="24125005")
    a = ap.parse_args()
    src = Path(os.environ.get("CLASS_BOTS", ""))
    if not src.is_dir():
        sys.exit("Đặt CLASS_BOTS = thư mục chứa bot vòng thử của lớp")
    (RUN / "cwd").mkdir(parents=True, exist_ok=True)
    opps, base = [], sorted(p.stem for p in src.glob("*.py") if p.stem not in a.skip.split(","))
    for o in base:
        code = (src / (o + ".py")).read_text(encoding="utf-8")
        for k in (float(x) for x in a.scales.split(",")):
            name = "c%s" % o if k == 1 else "c%s_s%02d" % (o, round(k * 10))
            (RUN / (name + ".py")).write_text(code if k == 1 else scaled(code, k), encoding="utf-8")
            opps.append(name)
    cands = a.candidates.split(",")
    for c in cands:
        code = (ARENA / "submissions" / (c + ".py")).read_text(encoding="utf-8")
        if a.budget is not None:
            code = re.sub(r"^TIME_BUDGET = \S+", "TIME_BUDGET = %r" % a.budget, code, count=1, flags=re.M)
        (RUN / (c + ".py")).write_text(code, encoding="utf-8")
    jobs = [(c, o) for _ in range(a.reps) for c in cands for o in opps]
    jobs += [(o, c) for _ in range(a.reps) for c in cands for o in opps]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(play, x, y, a.timeout) for x, y in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            print("[%d/%d] %s vs %s -> %s" % ((k, len(jobs)) + res[-1][:2] + (res[-1][2],)), flush=True)
    json.dump(res, open(RUN / "results.json", "w"))
    print("%-10s" % "" + "".join("%7s" % o[-4:] for o in base) + "    TỔNG  đi trước  đi sau  lỗi")
    for c in cands:
        cells, s0, s1, errs = [], [], [], 0
        for o in base:
            sc = []
            for x, y, w, bad in res:
                if c in (x, y) and (y if x == c else x).startswith("c" + o):
                    me = 0 if x == c else 1
                    v = 0.5 if w is None else float(w == me)
                    sc.append(v); (s0 if me == 0 else s1).append(v); errs += bad[me]
            cells.append(sum(sc) / len(sc))
        allv = s0 + s1
        print("%-10s" % c + "".join("%7.2f" % v for v in cells) + "   %.3f   %.2f    %.2f    %d" % (
            sum(allv) / len(allv), sum(s0) / len(s0), sum(s1) / len(s1), errs))


if __name__ == "__main__":
    main()
