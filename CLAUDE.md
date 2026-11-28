# Wrongway Arena agent

Đồ án AI Arena (HCMUS): viết agent Python cho trò Wrongway (bàn 9x9, đi tới hàng đối diện trước, mỗi bên 10 tường).
Đề: https://hcmus-cs-ta.github.io/lab-book/arena/statement/wrongway/ (bản đầy đủ: `wrongway-student/wrongway/PROBLEM_STATEMENT.md`, `STUDENT_GUIDE.md`).

## Cấu trúc

```
projject/
├── CLAUDE.md
├── .claude/skills/            # run-match, tournament, check-submission, wrongway-rules, train-model
├── wrongway-student/wrongway/ # Arena của giảng viên - KHÔNG sửa
│   ├── arena.py  environment.py  agent_runner.py  replay.py  visualizer.py
│   └── submissions/
│       ├── az_trap.py         # <-- BÀI NỘP (= MSSV.py + mạng policy ở gốc + bẫy hai tường; chép ra submission/)
│       ├── MSSV.py            # engine gốc v9: nơi train ghi WEIGHTS, các test/tool mặc định dùng file này
│       ├── TEMPLATE.py  greedy.py  random_agent.py  wall_builder.py
├── tools/
│   ├── tournament.py          # round-robin đổi bên, chấm điểm 3/1/0 như mùa giải
│   ├── check_submission.py    # kiểm tra trước khi nộp
│   └── play_web.py            # server cục bộ chơi người vs bot (dùng chung api/_core.py)
├── public/index.html          # người vs bot (trình duyệt giữ trạng thái ván)
├── public/arena.html          # bot vs bot + lịch sử; match-worker.js chạy trận bằng Pyodide trong trình duyệt
├── api/                       # Vercel: move.py, bots.py (serverless) + _core.py, _bots.py (logic dùng chung)
│                              # bot = mọi file .py hợp lệ trong submissions/ (thêm bot = push file, không upload qua web);
│                              # server KHÔNG BAO GIỜ chạy code bot
├── vercel.json, .vercelignore
├── training/                  # train ngoài file nộp (thư viện tùy ý)
│   ├── td_learn.py            # học tăng cường TD-leaf(λ) qua tự đấu -> ghi các bảng WEIGHTS vào MSSV.py (cần numpy)
│   ├── evolve.py              # tiến hóa (1+λ) qua tự đấu; chỉ cho hàm đánh giá tuyến tính cũ (opponents/v7_linear.py)
│   ├── gauntlet.py            # đo sức mạnh 1 bot vs nhiều đối thủ (mở đầu ngẫu nhiên)
│   ├── opponents/             # bản cũ làm đối thủ chuẩn: v1, v2_trained, ..., v7_linear (bản trước khi học TD)
│   ├── EXPERIMENTS.md         # nhật ký thử nghiệm: đã thử gì, kết quả, vì sao giữ/bỏ
│   ├── alphazero/             # AlphaZero: self-play MCTS -> net -> .pth -> nhúng vào submissions/az_agent.py (uv + torch)
│   │   ├── phases/p01..p07    # mỗi phase cần phase trước; pipeline.py chạy tất cả; xem README.md
│   └── common.py              # đường dẫn, ghi khối WEIGHTS
├── tests/test_bot.py          # luật trong bot khớp Arena; bot hợp lệ, đủ nhanh
└── logs/                      # replay JSON, log train (không commit)
```

## Thiết kế bot

Alpha-beta (negamax, đào sâu dần theo deadline) + hàm đánh giá **tra bảng** (tổng các ô: `dist[d]`, `walls[w][d]`, `lead[w][l]`, `vuln[w]`; 428 tham số). Các ô được **học bằng học tăng cường TD-leaf(λ) qua tự đấu** (`training/td_learn.py`), khởi đầu từ công thức tuyến tính cũ (trọng số tìm bằng tiến hóa, `training/evolve.py`), rồi **ghi thẳng vào khối `WEIGHTS BEGIN/END`** trong `MSSV.py` (file nộp không được đọc file ngoài). Luật mô phỏng trong bot phải khớp `environment.py` (có test). Chi tiết: skill `train-model`.

**Bài nộp hiện tại là `az_trap.py`** (EXPERIMENTS #46–#49): engine MSSV v9 + mạng policy AlphaZero chỉ ở gốc (`MODEL_BLOB`, `POLICY_WEIGHT` 0.1) + bẫy hai tường (`wall_pairs`, `trap_defense`), `TIME_BUDGET` 0.8. Đo bằng 10 bot của lớp (bài vòng thử, scratchpad `gauntlet_class.py`), không chỉ bằng gauntlet ngẫu nhiên. Kiểm tra: `BOT=wrongway-student/wrongway/submissions/az_trap.py python -m unittest discover tests`.

Thử nghiệm mới: copy MSSV.py thành `submissions/dev.py`, sửa, đo bằng `python training/gauntlet.py dev MSSV training/opponents/v2_trained.py --pairs 20 --workers 6` (40 ván/đối thủ, chênh < 0.1 là nhiễu), ghi kết quả vào `training/EXPERIMENTS.md`, xóa dev.py khi xong. Xem EXPERIMENTS.md trước để không thử lại cái đã bỏ.

## Ràng buộc bài nộp (bắt buộc)

- **Một file** (`az_trap.py`, nộp dưới tên `<MSSV trưởng nhóm>.py`) độc lập, Python 3.9+, **chỉ thư viện chuẩn**. Không import từ Arena, không đọc file, không `input()`.
- `choose_action(observation)` trả về một trong: `{"type":"move","to":[r,c]}`, `{"type":"wall","orientation":"H"|"V","row":r,"col":c}`, `{"type":"pass"}`.
- Mỗi nước **≤ 1 s** (chấm trên Colab CPU; log vòng thử: Colab chậm ~1.4× laptop, IPC ~0.02 s → dùng 0.8 s). Import ≤ 5 s. RAM ≤ 128 MB.
- Timeout/lỗi/hành động sai = mất lượt. Biến toàn cục có thể mất khi agent bị restart → phải chạy được chỉ từ `observation`.
- Tọa độ không lật khi đổi bên: luôn đọc `you["goal_row"]`.
- `legal_walls` không có khóa `"type"` → phải tự thêm `"type": "wall"`.

## Lệnh (chạy từ thư mục gốc `projject`; trên Windows dùng `py -3` hoặc `python`)

```
python wrongway-student/wrongway/arena.py -p1 MSSV -p2 wall_builder --render --log logs/demo.json
python wrongway-student/wrongway/replay.py logs/demo.json --delay 0.3
python tools/tournament.py MSSV --vs-all --seeds 3
python tools/check_submission.py wrongway-student/wrongway/submissions/MSSV.py
python -m unittest discover tests
python tools/play_web.py                 # chơi với bot trên trình duyệt (http://localhost:8000)
uv run python -m training.alphazero.pipeline --run main --preset quick   # train AlphaZero end-to-end
uv run tensorboard --logdir training/alphazero/runs
uv run pytest -m "not slow"
```

Không chạy nhiều trận song song khi đo thời gian (làm sai lệch timing).

## Quy ước khi sửa bot

- Mọi thay đổi chiến thuật: chạy `tests` + `tournament --vs-all` và so sánh trước/sau.
- Giữ khối `try/except` ở `choose_action` với nước dự phòng hợp lệ.
- Kiểm tra thời gian bằng `perf_counter()` với deadline (`TIME_BUDGET`) cho mọi vòng tìm kiếm.
- Sinh viên phải giải thích được code khi vấn đáp → giữ code dễ đọc, có chú thích.
