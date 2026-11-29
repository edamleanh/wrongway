"""Agent Wrongway - Phat_v2: nâng cấp toàn diện từ Phat_buffed_3.

Các cải tiến chính so với Phat_buffed_3 (#1 nội bộ, 32đ vòng tròn 12 bot):
1. Tốc độ & Bộ nhớ:
   - Thay OrderedDict LRU bằng dict thường tự cắt ngưỡng (loại chi phí move_to_end).
   - Dùng int.bit_count() chuẩn Python 3.10+ (fallback Python 3.9).
   - Hash Zobrist chuẩn hóa đối xứng gương (c <-> 8 - c) cho Transposition Table
     (nhân đôi tỷ lệ cache hit ở khai/trung cuộc).
   - Thử nước TT TRƯỚC khi sinh nước (staged move gen): nếu TT cắt tỉa thì bỏ qua
     toàn bộ gen_moves / BFS thử tường tại nút đó.
   - Witness mask dạng bitboard 64-bit (own_h_mask, own_v_mask) thay set tuple.
2. Tìm kiếm sâu & An toàn thời gian:
   - Safe LMR (giảm độ sâu 1 tầng cho các nước tường xếp sau ở nút không phải PV,
     không phải killer, không phải tường lãi >= 3 bước, và đối thủ còn > 2 bước).
   - Cắt nhánh tàn cuộc 0 tường ngay trong cây tìm kiếm khi bảng RaceTable đã sẵn
     hoặc chênh khoảng cách >= 4 bước.
   - Ngân sách thời gian thích ứng: 0.54s mềm, gia hạn tới 0.72s nếu nước tốt nhất ở
     gốc vừa đổi ở độ sâu >= 5 (hard cap 0.78s), tắt GC trong lúc suy nghĩ.
3. Đánh giá & Chiến thuật:
   - Bảng giá tường lõm có co giãn theo độ dài cuộc đua (d_me + d_opp): giữ tường
     tốt hơn ở đầu/giữa ván (tránh đốt 5 tường cho nước +1 bước trước 24125014) và
     giảm dần khi gần đích.
   - Xét thêm tối đa 4 nước tường "quiet setup" nối dài/khóa hành lang ở gốc.
   - Phạt lặp thế cờ ở gốc (anti-shuffle contempt) khi đang dẫn, giữ nguyên PLUG_PASS
     và bảng cuộc đua chính xác 0 tường (RaceTable) khi hòa/kém.
"""

import gc
from itertools import islice
import time

# ============================================================================
# 0. CẤU HÌNH
# ============================================================================
SIZE = 9
TIME_SOFT = 0.52          # ngân sách mềm (giây) - giữ biên an toàn cho Colab 2-vCPU
TIME_EXT = 0.60           # gia hạn khi nước tốt nhất ở gốc vừa đổi ở depth >= 5
TIME_HARD = 0.65          # trần cứng để < 0.70s local và < 0.90s trên Colab
MAX_DEPTH = 14
EPS = 1e-3
VULN_STEPS = 8
PROGRESS_BONUS = 0.001
WALL_CANDIDATES_ROOT = 20
WALL_CANDIDATES = 10
QUIET_SETUP_ROOT = 4      # số tường setup nối dài/khóa hành lang xét thêm ở gốc
REVISIT_PENALTY = 40.3308 # phạt bước lại thế cờ đã đi qua (khi không thua)
WALL_SCALE_OFFSET = 3.7033
WALL_SCALE_DIV = 10.4536
WALL_SCALE_MIN = 0.25
WALL_MULT_P1 = 1.1155
INF = 100000.0
WIN_SCORE = 90000.0
MAX_PLY = 64
TT_EXACT = 1
TT_LOWER = 2
TT_UPPER = 3

# ============================================================================
# 0b. HÀM ĐÁNH GIÁ ĐỐI XỨNG & BẢNG GIÁ TƯỜNG THEO ĐỘ DÀI CUỘC ĐUA
# ============================================================================
# Tỷ lệ với dist_diff = 117 điểm/bước:
# - Bảng giá biên tường theo số tường đang cầm (1..10): giữ tường ngang tầm 1.6-2.4 bước
#   ở khai/trung cuộc (tránh đốt 5 tường trước lượt 20 khi gặp 24125014).
WALL_W1 = 300.829
WALL_W10 = 179.6675
WALL_POW = 2.0136
WALL_CUM = []


def rebuild_wall_cum(marginal=None):
    global _WALL_MARGINAL, WALL_CUM
    if marginal is not None:
        _WALL_MARGINAL = tuple(marginal)
    else:
        _WALL_MARGINAL = tuple(
            [0.0] + [WALL_W10 + (WALL_W1 - WALL_W10) * ((1.0 - (k - 1) / 9.0) ** WALL_POW) for k in range(1, 11)]
        )
    WALL_CUM = []
    acc = 0.0
    for mw in _WALL_MARGINAL:
        acc += mw
        WALL_CUM.append(acc)


rebuild_wall_cum()

# Trọng số khi đi trước (P0) và đi sau (P1) — đã tinh chỉnh SPSA trước Top 5 Round 1
WEIGHTS_FIRST = {
    "dist_diff": 117.0000,
    "race_urgency": 112.7696,
    "mobility_diff": 5.4790,
    "center_diff": 8.2752,
    "jump_tempo": 34.3042,
    "tempo": 42.1447,
    "vuln_diff": 29.6652,
}

WEIGHTS_SECOND = {
    "dist_diff": 117.0000,
    "race_urgency": 112.7696,
    "mobility_diff": 5.4790,
    "center_diff": 8.2752,
    "jump_tempo": 34.3042,
    "tempo": 39.9849,
    "vuln_diff": 36.3510,
}


def apply_params(params):
    """Cập nhật động tham số lượng giá & tìm kiếm (dùng khi SPSA/test)."""
    global WALL_W1, WALL_W10, WALL_POW, WALL_SCALE_OFFSET, WALL_SCALE_DIV, WALL_MULT_P1, REVISIT_PENALTY, QUIET_SETUP_ROOT
    if "wall_w1" in params or "wall_w10" in params or "wall_pow" in params:
        w1 = float(params.get("wall_w1", WALL_W1))
        w10 = float(params.get("wall_w10", WALL_W10))
        wp = max(0.3, float(params.get("wall_pow", WALL_POW)))
        WALL_W1, WALL_W10, WALL_POW = w1, w10, wp
        curve = [0.0] + [w10 + (w1 - w10) * ((1.0 - (k - 1) / 9.0) ** wp) for k in range(1, 11)]
        rebuild_wall_cum(curve)
    if "wall_p1_mult" in params:
        WALL_MULT_P1 = max(0.5, float(params["wall_p1_mult"]))
    if "wall_scale_offset" in params:
        WALL_SCALE_OFFSET = float(params["wall_scale_offset"])
    if "wall_scale_div" in params:
        WALL_SCALE_DIV = max(2.0, float(params["wall_scale_div"]))
    if "revisit_pen" in params:
        REVISIT_PENALTY = max(0.0, float(params["revisit_pen"]))
    if "quiet_setup_root" in params:
        QUIET_SETUP_ROOT = max(0, min(10, int(round(params["quiet_setup_root"]))))
    for k in ("race_urgency", "mobility_diff", "center_diff", "jump_tempo"):
        if k in params:
            v = float(params[k])
            WEIGHTS_FIRST[k] = v
            WEIGHTS_SECOND[k] = v
    if "tempo_p0" in params:
        WEIGHTS_FIRST["tempo"] = float(params["tempo_p0"])
    if "tempo_p1" in params:
        WEIGHTS_SECOND["tempo"] = float(params["tempo_p1"])
    if "vuln_p0" in params:
        WEIGHTS_FIRST["vuln_diff"] = float(params["vuln_p0"])
    if "vuln_p1" in params:
        WEIGHTS_SECOND["vuln_diff"] = float(params["vuln_p1"])


def get_weights_for_obs(obs):
    return WEIGHTS_FIRST if obs.get("player_id", 0) == 0 else WEIGHTS_SECOND


# ============================================================================
# 1. HẰNG SỐ BITBOARD 81-BIT & BẢNG ĐỐI XỨNG GƯƠNG
# ============================================================================
MASK_81 = (1 << 81) - 1

if hasattr(int, "bit_count"):
    def popcount81(x):
        return x.bit_count()
else:
    POPCOUNT16 = tuple(bin(i).count("1") for i in range(65536))

    def popcount81(x):
        return (
            POPCOUNT16[x & 0xFFFF]
            + POPCOUNT16[(x >> 16) & 0xFFFF]
            + POPCOUNT16[(x >> 32) & 0xFFFF]
            + POPCOUNT16[(x >> 48) & 0xFFFF]
            + POPCOUNT16[(x >> 64) & 0xFFFF]
            + ((x >> 80) & 1)
        )


NOT_COL0 = 0
NOT_COL8 = 0
ROW_MASKS = [0] * 9
for _r in range(9):
    for _c in range(9):
        _bit = 1 << (_r * 9 + _c)
        ROW_MASKS[_r] |= _bit
        if _c != 0:
            NOT_COL0 |= _bit
        if _c != 8:
            NOT_COL8 |= _bit

BASE_UP = (MASK_81 >> 9) << 9
BASE_DOWN = MASK_81 >> 9
BASE_LEFT = MASK_81 & NOT_COL0
BASE_RIGHT = MASK_81 & NOT_COL8

H_WALL_TOP2 = [0] * 64
H_WALL_BOT2 = [0] * 64
V_WALL_LEFT2 = [0] * 64
V_WALL_RIGHT2 = [0] * 64

H_CONFLICT_H = [0] * 64
V_CONFLICT_V = [0] * 64
WALL_EXTEND_H = [0] * 64   # tường H/V lân cận nối tiếp hoặc tạo góc L với tường H idx
WALL_EXTEND_V = [0] * 64
AROUND_SQ_WALLS = [0] * 81
TRAP_BOX_WALLS = [0] * 81

for _r in range(8):
    for _c in range(8):
        _idx = _r * 8 + _c
        _s1 = _r * 9 + _c
        _s2 = _s1 + 1
        _s3 = _s1 + 9
        _s4 = _s1 + 10
        H_WALL_TOP2[_idx] = (1 << _s1) | (1 << _s2)
        H_WALL_BOT2[_idx] = (1 << _s3) | (1 << _s4)
        V_WALL_LEFT2[_idx] = (1 << _s1) | (1 << _s3)
        V_WALL_RIGHT2[_idx] = (1 << _s2) | (1 << _s4)

        _hc = 1 << _idx
        if _c > 0:
            _hc |= 1 << (_idx - 1)
        if _c < 7:
            _hc |= 1 << (_idx + 1)
        H_CONFLICT_H[_idx] = _hc

        _vc = 1 << _idx
        if _r > 0:
            _vc |= 1 << (_idx - 8)
        if _r < 7:
            _vc |= 1 << (_idx + 8)
        V_CONFLICT_V[_idx] = _vc

        _eh = 0
        for _dc in (-2, 2):
            _nc = _c + _dc
            if 0 <= _nc < 8:
                _eh |= 1 << (_r * 8 + _nc)
        WALL_EXTEND_H[_idx] = _eh

        _ev = 0
        for _dr in (-2, 2):
            _nr = _r + _dr
            if 0 <= _nr < 8:
                _ev |= 1 << (_nr * 8 + _c)
        WALL_EXTEND_V[_idx] = _ev

for _sq in range(81):
    _r, _c = divmod(_sq, 9)
    _m = 0
    for _dr in (-1, 0):
        for _dc in (-1, 0):
            _wr, _wc = _r + _dr, _c + _dc
            if 0 <= _wr < 8 and 0 <= _wc < 8:
                _m |= 1 << (_wr * 8 + _wc)
    AROUND_SQ_WALLS[_sq] = _m
    _tb = 0
    for _dr in (-2, -1, 0, 1):
        for _dc in (-2, -1, 0, 1):
            _wr, _wc = _r + _dr, _c + _dc
            if 0 <= _wr < 8 and 0 <= _wc < 8:
                _tb |= 1 << (_wr * 8 + _wc)
    TRAP_BOX_WALLS[_sq] = _tb

EDGE_WALLS = {}
for _sq in range(81):
    _r, _c = divmod(_sq, 9)
    if _r > 0:
        _lst = []
        for _cc in (_c, _c - 1):
            if 0 <= _cc < 8:
                _lst.append((False, (_r - 1) * 8 + _cc))
        EDGE_WALLS[(_sq, _sq - 9)] = tuple(_lst)
    if _r < 8:
        _lst = []
        for _cc in (_c, _c - 1):
            if 0 <= _cc < 8:
                _lst.append((False, _r * 8 + _cc))
        EDGE_WALLS[(_sq, _sq + 9)] = tuple(_lst)
    if _c > 0:
        _lst = []
        for _rr in (_r, _r - 1):
            if 0 <= _rr < 8:
                _lst.append((True, _rr * 8 + (_c - 1)))
        EDGE_WALLS[(_sq, _sq - 1)] = tuple(_lst)
    if _c < 8:
        _lst = []
        for _rr in (_r, _r - 1):
            if 0 <= _rr < 8:
                _lst.append((True, _rr * 8 + _c))
        EDGE_WALLS[(_sq, _sq + 1)] = tuple(_lst)

# Đối xứng gương ngang: cột c <-> 8 - c (ô r*9+c <-> r*9+(8-c); tường r*8+c <-> r*8+(7-c))
MIR_SQ = [(_sq // 9) * 9 + (8 - (_sq % 9)) for _sq in range(81)]
MIR_WALL_IDX = [(_idx // 8) * 8 + (7 - (_idx % 8)) for _idx in range(64)]
MIR_MOVE = list(range(256))
for _sq in range(81):
    MIR_MOVE[_sq] = MIR_SQ[_sq]
for _idx in range(64):
    MIR_MOVE[128 + _idx] = 128 + MIR_WALL_IDX[_idx]
    MIR_MOVE[192 + _idx] = 192 + MIR_WALL_IDX[_idx]

OPENING_BOOK = {
    (40, 30, 7, 9, 0, 43980466159616, 17179869184): 153,
    (49, 31, 9, 10, 1, 8796093022208, 0): 155,
    (31, 29, 6, 6, 0, 43980549007872, 4194304): 156,
    (40, 30, 8, 9, 1, 43980465635328, 0): 149,
    (30, 29, 6, 7, 0, 43980534972416, 17179869184): 152,
    (48, 31, 9, 9, 1, 17660905521152, 0): 40,
    (21, 16, 2, 3, 0, 72079585428645892, 1245678927872): 167,
    (31, 40, 7, 7, 0, 21990233604096, 137841606656): 49,
}


def _mirror_wall_mask(mask):
    out = 0
    while mask:
        lsb = mask & -mask
        out |= 1 << MIR_WALL_IDX[lsb.bit_length() - 1]
        mask ^= lsb
    return out


def canon_book_key(state):
    """Khóa chuẩn đối xứng gương (không va chạm) cho Opening Book."""
    raw = (
        state.pawns[0], state.pawns[1],
        state.walls_left[0], state.walls_left[1],
        state.side, state.h_mask, state.v_mask,
    )
    mir = (
        MIR_SQ[state.pawns[0]], MIR_SQ[state.pawns[1]],
        state.walls_left[0], state.walls_left[1],
        state.side, _mirror_wall_mask(state.h_mask), _mirror_wall_mask(state.v_mask),
    )
    if mir < raw:
        return mir, True
    return raw, False

# ------------------------------------------------------------------ Zobrist
_Z_SEED = 0x9E3779B97F4A7C15


def _next_rand64():
    global _Z_SEED
    _Z_SEED = (_Z_SEED + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = _Z_SEED
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


ZOBRIST_PAWN = [[_next_rand64() for _ in range(81)] for _ in range(2)]
ZOBRIST_HWALL = [_next_rand64() for _ in range(64)]
ZOBRIST_VWALL = [_next_rand64() for _ in range(64)]
ZOBRIST_WLEFT = [[_next_rand64() for _ in range(11)] for _ in range(2)]
ZOBRIST_SIDE = _next_rand64()

ZOBRIST_PAWN_MIR = [[ZOBRIST_PAWN[p][MIR_SQ[sq]] for sq in range(81)] for p in range(2)]
ZOBRIST_HWALL_MIR = [ZOBRIST_HWALL[MIR_WALL_IDX[i]] for i in range(64)]
ZOBRIST_VWALL_MIR = [ZOBRIST_VWALL[MIR_WALL_IDX[i]] for i in range(64)]


# ============================================================================
# 2. CACHE GIỚI HẠN BẰNG DICT THUẦN (TỐI ƯU TỐC ĐỘ & RAM <= 128 MB)
# ============================================================================
GOAL_LAYERS_CACHE = {}
GOAL_LAYERS_CAP = 32000

VULN_CACHE = {}
VULN_CAP = 48000

TRANSPOSITION_TABLE = {}
TT_CAP = 120000

RACE_CACHE = {}
RACE_CAP = 8

GAME_STATE_COUNTS = {}
KILLERS = [[0, 0] for _ in range(MAX_PLY)]
HISTORY = [[0] * 256 for _ in range(2)]
LAST_TURN = -1


def clear_search_memory():
    GOAL_LAYERS_CACHE.clear()
    VULN_CACHE.clear()
    TRANSPOSITION_TABLE.clear()
    RACE_CACHE.clear()
    GAME_STATE_COUNTS.clear()
    for p in range(MAX_PLY):
        KILLERS[p][0] = 0
        KILLERS[p][1] = 0
    for s in range(2):
        h = HISTORY[s]
        for m in range(256):
            h[m] = 0


def _tt_put(key, val):
    if len(TRANSPOSITION_TABLE) >= TT_CAP:
        # Giữ nửa mới theo thứ tự chèn; clear+update tránh O(N^2) khi pop đầu dict
        keep = list(islice(TRANSPOSITION_TABLE.items(), TT_CAP // 2, None))
        TRANSPOSITION_TABLE.clear()
        TRANSPOSITION_TABLE.update(keep)
    TRANSPOSITION_TABLE[key] = val


def get_goal_layers(h_mask, v_mask, goal_row, up_bb, down_bb, left_bb, right_bb):
    key = (h_mask, v_mask, goal_row)
    cached = GOAL_LAYERS_CACHE.get(key)
    if cached is not None:
        return cached

    frontier = ROW_MASKS[goal_row]
    visited = frontier
    layers = [frontier]
    while frontier:
        nxt = (
            ((frontier << 9) & up_bb)
            | ((frontier >> 9) & down_bb)
            | ((frontier << 1) & left_bb)
            | ((frontier >> 1) & right_bb)
        ) & ~visited
        if not nxt:
            break
        layers.append(nxt)
        visited |= nxt
        frontier = nxt

    res = tuple(layers)
    if len(GOAL_LAYERS_CACHE) >= GOAL_LAYERS_CAP:
        GOAL_LAYERS_CACHE.clear()
    GOAL_LAYERS_CACHE[key] = res
    return res


def dist_from_layers(layers, sq):
    bit = 1 << sq
    for d, l_bb in enumerate(layers):
        if l_bb & bit:
            return d
    return 999


def shortest_dag_analysis(layers, start_sq, d_start, up_bb, down_bb, left_bb, right_bb,
                          need_zone=True):
    if d_start >= 999:
        return 0, 0, 0
    if d_start == 0:
        return AROUND_SQ_WALLS[start_sq], 1, 1

    cur_bb = 1 << start_sq
    next_layer = layers[d_start - 1]
    br_count = 0
    if (up_bb & cur_bb) and ((cur_bb >> 9) & next_layer):
        br_count += 1
    if (down_bb & cur_bb) and ((cur_bb << 9) & next_layer):
        br_count += 1
    if (left_bb & cur_bb) and ((cur_bb >> 1) & next_layer):
        br_count += 1
    if (right_bb & cur_bb) and ((cur_bb << 1) & next_layer):
        br_count += 1

    dag_sq_bb = cur_bb
    for d in range(d_start - 1, -1, -1):
        step_bb = (
            (((cur_bb & up_bb) >> 9)
             | ((cur_bb & down_bb) << 9)
             | ((cur_bb & left_bb) >> 1)
             | ((cur_bb & right_bb) << 1))
            & layers[d]
        )
        dag_sq_bb |= step_bb
        cur_bb = step_bb

    if not need_zone:
        return 0, br_count, popcount81(dag_sq_bb)

    wall_zone = 0
    tmp = dag_sq_bb
    while tmp:
        lsb = tmp & -tmp
        wall_zone |= AROUND_SQ_WALLS[lsb.bit_length() - 1]
        tmp ^= lsb

    return wall_zone, br_count, popcount81(dag_sq_bb)


def reach_steps(start_sq, steps, up_bb, down_bb, left_bb, right_bb):
    """reach[k] = bitboard các ô đi tới được từ start_sq trong <= k bước."""
    cur = 1 << start_sq
    reach = [cur]
    for _ in range(steps):
        cur |= (
            ((cur & up_bb) >> 9)
            | ((cur & down_bb) << 9)
            | ((cur & left_bb) >> 1)
            | ((cur & right_bb) << 1)
        )
        reach.append(cur)
    return reach


def dist_after_wall_fast(reach, step_i, wall_idx, is_vert, layers, up_bb, down_bb, left_bb, right_bb):
    """Tính nhanh khoảng cách mới khi đặt tường chặn bước step_i bằng reach_steps + layers."""
    r, c = wall_idx >> 3, wall_idx & 7
    a = r * 9 + c
    square = 1539 << a  # 4 ô quanh tường: a, a+1, a+9, a+10
    if step_i and (reach[step_i - 1] & square):
        step_i = 0

    k = 0
    max_k = len(layers)
    while k < max_k and not (layers[k] & square):
        k += 1
    if k >= max_k:
        return 999

    if not is_vert:
        n_up = up_bb & ~H_WALL_BOT2[wall_idx]
        n_down = down_bb & ~H_WALL_TOP2[wall_idx]
        n_left = left_bb
        n_right = right_bb
    else:
        n_up = up_bb
        n_down = down_bb
        n_left = left_bb & ~V_WALL_RIGHT2[wall_idx]
        n_right = right_bb & ~V_WALL_LEFT2[wall_idx]

    target = layers[k]
    r_bb = reach[step_i]
    d = step_i
    while not (r_bb & target):
        nxt = (
            r_bb
            | ((r_bb & n_up) >> 9)
            | ((r_bb & n_down) << 9)
            | ((r_bb & n_left) >> 1)
            | ((r_bb & n_right) << 1)
        )
        if nxt == r_bb:
            return 999
        r_bb = nxt
        d += 1
    return d + k


def dist_after_wall(layers, start_sq, d_orig, wall_idx, is_vert, up_bb, down_bb, left_bb, right_bb):
    if d_orig >= 999:
        return 999

    max_d = len(layers) - 1
    if not is_vert:
        t2 = H_WALL_TOP2[wall_idx]
        b2 = H_WALL_BOT2[wall_idx]
        n_up = up_bb & ~b2
        n_down = down_bb & ~t2
        n_left = left_bb
        n_right = right_bb
        affected_bb = t2 | b2
    else:
        l2 = V_WALL_LEFT2[wall_idx]
        r2 = V_WALL_RIGHT2[wall_idx]
        n_up = up_bb
        n_down = down_bb
        n_left = left_bb & ~r2
        n_right = right_bb & ~l2
        affected_bb = l2 | r2

    min_dirty_d = 999
    for d in range(1, max_d + 1):
        cand = layers[d] & affected_bb
        if cand:
            prev_l = layers[d - 1]
            tmp = cand
            broken = False
            while tmp:
                lsb = tmp & -tmp
                tmp ^= lsb
                if not (
                    (((lsb & n_up) >> 9) & prev_l)
                    | (((lsb & n_down) << 9) & prev_l)
                    | (((lsb & n_left) >> 1) & prev_l)
                    | (((lsb & n_right) << 1) & prev_l)
                ):
                    broken = True
                    break
            if broken:
                min_dirty_d = d
                break

    if min_dirty_d == 999 or d_orig < min_dirty_d:
        return d_orig

    valid_prefix = 0
    for d in range(min_dirty_d):
        valid_prefix |= layers[d]

    frontier = layers[min_dirty_d - 1]
    visited = valid_prefix
    cur_d = min_dirty_d - 1
    start_bit = 1 << start_sq

    while frontier:
        cur_d += 1
        nxt = (
            ((frontier << 9) & n_up)
            | ((frontier >> 9) & n_down)
            | ((frontier << 1) & n_left)
            | ((frontier >> 1) & n_right)
        ) & ~visited
        if not nxt:
            break
        if nxt & start_bit:
            return cur_d
        visited |= nxt
        frontier = nxt

    return 999


# ============================================================================
# 3. TRẠNG THÁI BITBOARD & TÌM KIẾM PVS + SAFE LMR
# ============================================================================
class BitboardQuoridorState:
    __slots__ = (
        "up_bb", "down_bb", "left_bb", "right_bb",
        "h_mask", "v_mask",
        "pawns", "goals", "walls_left",
        "side", "wall_mult", "zhash", "zhash_mir", "turn_base", "max_turns",
        "deadline", "nodes", "stop", "weights", "path_zkeys"
    )

    def __init__(self, obs, deadline, weights=None):
        self.weights = weights if weights is not None else get_weights_for_obs(obs)
        self.up_bb = BASE_UP
        self.down_bb = BASE_DOWN
        self.left_bb = BASE_LEFT
        self.right_bb = BASE_RIGHT
        self.h_mask = 0
        self.v_mask = 0

        my_id = obs["player_id"]
        opp_id = 1 - my_id
        you = obs["you"]
        opp = obs["opponent"]

        self.pawns = [0, 0]
        self.goals = [0, 0]
        self.walls_left = [0, 0]

        self.pawns[my_id] = you["position"][0] * 9 + you["position"][1]
        self.pawns[opp_id] = opp["position"][0] * 9 + opp["position"][1]
        self.goals[my_id] = you["goal_row"]
        self.goals[opp_id] = opp["goal_row"]
        self.walls_left[my_id] = you["walls_remaining"]
        self.walls_left[opp_id] = opp["walls_remaining"]

        for r, c in obs["walls"]["horizontal"]:
            idx = r * 8 + c
            self.h_mask |= 1 << idx
            self.down_bb &= ~H_WALL_TOP2[idx]
            self.up_bb &= ~H_WALL_BOT2[idx]

        for r, c in obs["walls"]["vertical"]:
            idx = r * 8 + c
            self.v_mask |= 1 << idx
            self.right_bb &= ~V_WALL_LEFT2[idx]
            self.left_bb &= ~V_WALL_RIGHT2[idx]

        self.side = my_id
        self.wall_mult = WALL_MULT_P1 if my_id == 1 else 1.0
        self.turn_base = obs.get("turn", 0)
        self.max_turns = obs.get("max_turns", 500)
        self.deadline = deadline
        self.nodes = 0
        self.stop = False
        self.path_zkeys = [0] * MAX_PLY

        zh = (
            ZOBRIST_PAWN[0][self.pawns[0]]
            ^ ZOBRIST_PAWN[1][self.pawns[1]]
            ^ ZOBRIST_WLEFT[0][self.walls_left[0]]
            ^ ZOBRIST_WLEFT[1][self.walls_left[1]]
        )
        zm = (
            ZOBRIST_PAWN_MIR[0][self.pawns[0]]
            ^ ZOBRIST_PAWN_MIR[1][self.pawns[1]]
            ^ ZOBRIST_WLEFT[0][self.walls_left[0]]
            ^ ZOBRIST_WLEFT[1][self.walls_left[1]]
        )
        hm = self.h_mask
        while hm:
            lsb = hm & -hm
            i = lsb.bit_length() - 1
            zh ^= ZOBRIST_HWALL[i]
            zm ^= ZOBRIST_HWALL_MIR[i]
            hm ^= lsb
        vm = self.v_mask
        while vm:
            lsb = vm & -vm
            i = lsb.bit_length() - 1
            zh ^= ZOBRIST_VWALL[i]
            zm ^= ZOBRIST_VWALL_MIR[i]
            vm ^= lsb
        if self.side == 1:
            zh ^= ZOBRIST_SIDE
            zm ^= ZOBRIST_SIDE
        self.zhash = zh
        self.zhash_mir = zm

    def dist_of(self, i):
        layers = get_goal_layers(
            self.h_mask, self.v_mask, self.goals[i],
            self.up_bb, self.down_bb, self.left_bb, self.right_bb
        )
        return dist_from_layers(layers, self.pawns[i])

    def path_edges(self, layers, start, d, limit):
        out = []
        if d <= 0 or d >= 999:
            return out
        up, down, left, right = self.up_bb, self.down_bb, self.left_bb, self.right_bb
        a = start
        i = d - 1
        while i >= 0 and len(out) < limit:
            b = -1
            if (up >> a) & 1:
                t = a - 9
                if (layers[i] >> t) & 1:
                    b = t
            if b < 0 and (down >> a) & 1:
                t = a + 9
                if (layers[i] >> t) & 1:
                    b = t
            if b < 0 and (left >> a) & 1:
                t = a - 1
                if (layers[i] >> t) & 1:
                    b = t
            if b < 0 and (right >> a) & 1:
                t = a + 1
                if (layers[i] >> t) & 1:
                    b = t
            if b < 0:
                break
            out.append((a, b))
            a = b
            i -= 1
        return out

    def wall_ok(self, is_vert, idx):
        if is_vert:
            return not ((self.v_mask & V_CONFLICT_V[idx]) or (self.h_mask & (1 << idx)))
        return not ((self.h_mask & H_CONFLICT_H[idx]) or (self.v_mask & (1 << idx)))

    def vuln(self, i, layers, d0):
        if d0 <= 0 or self.walls_left[i ^ 1] == 0:
            return 0
        key = (i, self.pawns[i], self.h_mask, self.v_mask)
        cached = VULN_CACHE.get(key)
        if cached is not None:
            return cached

        up, down, left, right = self.up_bb, self.down_bb, self.left_bb, self.right_bb
        start = self.pawns[i]
        edges = self.path_edges(layers, start, d0, VULN_STEPS)
        reach = reach_steps(start, len(edges), up, down, left, right)
        worst = 0
        for step_i, (a, b) in enumerate(edges):
            for is_vert, idx in EDGE_WALLS[(a, b)]:
                if not self.wall_ok(is_vert, idx):
                    continue
                nd = dist_after_wall_fast(reach, step_i, idx, is_vert, layers, up, down, left, right)
                if nd < 999 and nd - d0 > worst:
                    worst = nd - d0
        if len(VULN_CACHE) >= VULN_CAP:
            VULN_CACHE.clear()
        VULN_CACHE[key] = worst
        return worst

    def _can_straight_jump(self, p1, p2):
        r1, c1 = divmod(p1, 9)
        r2, c2 = divmod(p2, 9)
        if abs(r1 - r2) + abs(c1 - c2) != 1:
            return 0.0
        b1 = 1 << p1
        b2 = 1 << p2
        if r1 == r2 - 1 and (self.down_bb & b1) and (self.down_bb & b2):
            return 1.0
        if r1 == r2 + 1 and (self.up_bb & b1) and (self.up_bb & b2):
            return 1.0
        if c1 == c2 - 1 and (self.right_bb & b1) and (self.right_bb & b2):
            return 1.0
        if c1 == c2 + 1 and (self.left_bb & b1) and (self.left_bb & b2):
            return 1.0
        return 0.0

    def leaf(self, alpha, beta):
        me = self.side
        opp = me ^ 1
        layers_me = get_goal_layers(
            self.h_mask, self.v_mask, self.goals[me],
            self.up_bb, self.down_bb, self.left_bb, self.right_bb
        )
        layers_opp = get_goal_layers(
            self.h_mask, self.v_mask, self.goals[opp],
            self.up_bb, self.down_bb, self.left_bb, self.right_bb
        )
        d_me = dist_from_layers(layers_me, self.pawns[me])
        d_opp = dist_from_layers(layers_opp, self.pawns[opp])
        wl_me = self.walls_left[me]
        wl_opp = self.walls_left[opp]
        p_me = self.pawns[me]
        p_opp = self.pawns[opp]

        # Đếm nhanh số hướng mở (O(1) bitwise thay cho 2 lần quét DAG ở mọi nút lá)
        mob_me = (
            ((self.up_bb >> p_me) & 1)
            + ((self.down_bb >> p_me) & 1)
            + ((self.left_bb >> p_me) & 1)
            + ((self.right_bb >> p_me) & 1)
        )
        mob_opp = (
            ((self.up_bb >> p_opp) & 1)
            + ((self.down_bb >> p_opp) & 1)
            + ((self.left_bb >> p_opp) & 1)
            + ((self.right_bb >> p_opp) & 1)
        )

        # Giá trị tường co giãn nhẹ theo độ dài cuộc đua: tránh đốt tường ở khai cuộc
        # và tránh ôm tường chết khi sắp chạm đích.
        d_sum = (d_me if d_me < 999 else 20) + (d_opp if d_opp < 999 else 20)
        wall_scale = min(1.0, max(WALL_SCALE_MIN, (d_sum - WALL_SCALE_OFFSET) / WALL_SCALE_DIV))

        w = self.weights
        base = (
            w["dist_diff"] * (d_opp - d_me)
            + w["race_urgency"] * ((10.0 / (d_me + 1.0)) - (10.0 / (d_opp + 1.0)))
            + wall_scale * self.wall_mult * (WALL_CUM[wl_me] - WALL_CUM[wl_opp])
            + w["mobility_diff"] * (mob_me - mob_opp)
            + w["center_diff"] * ((4 - abs((p_me % 9) - 4)) - (4 - abs((p_opp % 9) - 4)))
            + w["jump_tempo"] * (self._can_straight_jump(p_me, p_opp) - self._can_straight_jump(p_opp, p_me))
            + w["tempo"]
        )

        wv = w["vuln_diff"]
        swing = 8.0 * wv
        if base + swing <= alpha:
            return base + wv * (self.vuln(opp, layers_opp, d_opp) if wl_me > 0 else 0)
        if base - swing >= beta:
            return base - wv * (self.vuln(me, layers_me, d_me) if wl_opp > 0 else 0)
        v_me = self.vuln(me, layers_me, d_me) if wl_opp > 0 else 0
        v_opp = self.vuln(opp, layers_opp, d_opp) if wl_me > 0 else 0
        return base + wv * (v_opp - v_me)

    def gen_pawn_moves(self):
        me = self.side
        sq = self.pawns[me]
        opp_sq = self.pawns[me ^ 1]
        goal_r = self.goals[me]
        cur_row_d = abs(sq // 9 - goal_r)
        bit = 1 << sq

        out = []
        dirs = (
            (self.up_bb, -9),
            (self.down_bb, 9),
            (self.left_bb, -1),
            (self.right_bb, 1),
        )
        for idx, (dir_bb, delta) in enumerate(dirs):
            if not (dir_bb & bit):
                continue
            nxt = sq + delta
            if nxt != opp_sq:
                prog = cur_row_d - abs(nxt // 9 - goal_r)
                center = 4 - abs((nxt % 9) - 4)
                out.append((580 + prog * 110 + center * 4, nxt))
            else:
                opp_bit = 1 << opp_sq
                if dir_bb & opp_bit:
                    dst = opp_sq + delta
                    prog = cur_row_d - abs(dst // 9 - goal_r)
                    out.append((690 + prog * 110, dst))
                else:
                    perp = (dirs[2], dirs[3]) if idx < 2 else (dirs[0], dirs[1])
                    for p_bb, p_delta in perp:
                        if p_bb & opp_bit:
                            dst = opp_sq + p_delta
                            prog = cur_row_d - abs(dst // 9 - goal_r)
                            out.append((665 + prog * 110, dst))
        return out

    def defense_masks(self, layers_me, d_me):
        def_h = 0
        def_v = 0
        if self.walls_left[self.side ^ 1] == 0 or d_me <= 0:
            return 0, 0
        p_me = self.pawns[self.side]
        zone_me, _, _ = shortest_dag_analysis(
            layers_me, p_me, d_me, self.up_bb, self.down_bb, self.left_bb, self.right_bb
        )
        cm = zone_me
        while cm:
            lsb = cm & -cm
            idx = lsb.bit_length() - 1
            cm ^= lsb
            if self.wall_ok(False, idx):
                nd = dist_after_wall(
                    layers_me, p_me, d_me, idx, False,
                    self.up_bb, self.down_bb, self.left_bb, self.right_bb
                )
                if nd < 999 and nd - d_me >= 2:
                    def_v |= lsb
                    def_h |= H_CONFLICT_H[idx]
                    r_idx = idx >> 3
                    if r_idx > 0:
                        def_v |= 1 << (idx - 8)
                    if r_idx < 7:
                        def_v |= 1 << (idx + 8)
            if self.wall_ok(True, idx):
                nd = dist_after_wall(
                    layers_me, p_me, d_me, idx, True,
                    self.up_bb, self.down_bb, self.left_bb, self.right_bb
                )
                if nd < 999 and nd - d_me >= 2:
                    def_h |= lsb
                    def_v |= V_CONFLICT_V[idx]
                    c_idx = idx & 7
                    if c_idx > 0:
                        def_h |= 1 << (idx - 1)
                    if c_idx < 7:
                        def_h |= 1 << (idx + 1)
        return def_h, def_v

    def _is_legal_tt_wall(self, mv):
        is_vert = mv >= 192
        idx = mv - 192 if is_vert else mv - 128
        if not self.wall_ok(is_vert, idx):
            return False
        for p in (0, 1):
            layers = get_goal_layers(
                self.h_mask, self.v_mask, self.goals[p],
                self.up_bb, self.down_bb, self.left_bb, self.right_bb
            )
            d = dist_from_layers(layers, self.pawns[p])
            nd = dist_after_wall(
                layers, self.pawns[p], d, idx, is_vert,
                self.up_bb, self.down_bb, self.left_bb, self.right_bb
            )
            if nd >= 999:
                return False
        return True

    def gen_moves(self, ply, tt_move, is_root=False, root_legal_pawn_set=None, root_legal_walls=None):
        """Sinh danh sách (mv, det_opp): det_opp = mức làm chậm đối thủ (0 nếu đi quân/hộ giá)."""
        me = self.side
        opp = me ^ 1
        pawn_moves = self.gen_pawn_moves()
        if is_root and root_legal_pawn_set is not None:
            pawn_moves = [(sc, mv) for sc, mv in pawn_moves if mv in root_legal_pawn_set]

        if self.walls_left[me] == 0:
            if tt_move:
                for i, (_, mv) in enumerate(pawn_moves):
                    if mv == tt_move:
                        pawn_moves[i] = (1000000, mv)
                        break
            pawn_moves.sort(reverse=True)
            return [(mv, 0) for _, mv in pawn_moves]

        p_me = self.pawns[me]
        p_opp = self.pawns[opp]
        layers_me = get_goal_layers(
            self.h_mask, self.v_mask, self.goals[me],
            self.up_bb, self.down_bb, self.left_bb, self.right_bb
        )
        layers_opp = get_goal_layers(
            self.h_mask, self.v_mask, self.goals[opp],
            self.up_bb, self.down_bb, self.left_bb, self.right_bb
        )
        d_me = dist_from_layers(layers_me, p_me)
        d_opp = dist_from_layers(layers_opp, p_opp)

        # Bitmask 64-bit các tường chạm 1 đường ngắn nhất của mình (thay set tuple)
        own_h_mask = 0
        own_v_mask = 0
        for a, b in self.path_edges(layers_me, p_me, d_me, d_me):
            for is_vert, idx in EDGE_WALLS[(a, b)]:
                if is_vert:
                    own_v_mask |= 1 << idx
                else:
                    own_h_mask |= 1 << idx

        cands = []
        opp_cand_h = 0
        opp_cand_v = 0
        for a, b in self.path_edges(layers_opp, p_opp, d_opp, d_opp):
            for is_vert, idx in EDGE_WALLS[(a, b)]:
                bit = 1 << idx
                if is_vert:
                    if not (opp_cand_v & bit):
                        opp_cand_v |= bit
                        cands.append((True, idx))
                else:
                    if not (opp_cand_h & bit):
                        opp_cand_h |= bit
                        cands.append((False, idx))

        def_h = 0
        def_v = 0
        setup_h = 0
        setup_v = 0
        if is_root:
            zone_opp, _, _ = shortest_dag_analysis(
                layers_opp, p_opp, d_opp, self.up_bb, self.down_bb, self.left_bb, self.right_bb
            )
            def_h, def_v = self.defense_masks(layers_me, d_me)
            # Ở gốc thêm vùng DAG đối thủ + hộp bẫy + tường hộ giá + tường nối dài quanh tường đã đặt
            setup_area = zone_opp | TRAP_BOX_WALLS[p_opp]
            hm_cur = self.h_mask
            while hm_cur:
                lsb = hm_cur & -hm_cur
                setup_h |= WALL_EXTEND_H[lsb.bit_length() - 1]
                hm_cur ^= lsb
            vm_cur = self.v_mask
            while vm_cur:
                lsb = vm_cur & -vm_cur
                setup_v |= WALL_EXTEND_V[lsb.bit_length() - 1]
                vm_cur ^= lsb
            setup_h &= setup_area
            setup_v &= setup_area

            for extra_h in (setup_area, def_h, setup_h):
                cm = extra_h
                while cm:
                    lsb = cm & -cm
                    idx = lsb.bit_length() - 1
                    cm ^= lsb
                    if not (opp_cand_h & lsb):
                        opp_cand_h |= lsb
                        cands.append((False, idx))
            for extra_v in (setup_area, def_v, setup_v):
                cm = extra_v
                while cm:
                    lsb = cm & -cm
                    idx = lsb.bit_length() - 1
                    cm ^= lsb
                    if not (opp_cand_v & lsb):
                        opp_cand_v |= lsb
                        cands.append((True, idx))

        wall_scored = []
        quiet_setups = []
        for is_vert, idx in cands:
            if not self.wall_ok(is_vert, idx):
                continue
            bit = 1 << idx
            is_def = ((def_v if is_vert else def_h) & bit) != 0
            is_setup = is_root and (((setup_v if is_vert else setup_h) & bit) != 0)
            nd_opp = dist_after_wall(
                layers_opp, p_opp, d_opp, idx, is_vert,
                self.up_bb, self.down_bb, self.left_bb, self.right_bb
            )
            if nd_opp >= 999:
                continue
            det_opp = nd_opp - d_opp
            if det_opp <= 0 and not is_def and not is_setup:
                continue
            det_me = 0
            if ((own_v_mask if is_vert else own_h_mask) & bit) != 0:
                nd_me = dist_after_wall(
                    layers_me, p_me, d_me, idx, is_vert,
                    self.up_bb, self.down_bb, self.left_bb, self.right_bb
                )
                if nd_me >= 999:
                    continue
                det_me = nd_me - d_me
            if (is_def or is_setup) and det_me > 0:
                continue

            mv = (192 + idx) if is_vert else (128 + idx)
            if det_opp > 0 or is_def:
                sc = det_opp * 150 - det_me * 155 + (260 if is_def else 0)
                wall_scored.append((sc, mv, det_opp))
            elif is_setup:
                # Ưu tiên tường nằm giữa đối thủ và đích của đối thủ
                wr = idx >> 3
                wc = idx & 7
                r_opp, c_opp = divmod(p_opp, 9)
                ahead = (wr >= r_opp) if self.goals[opp] == 8 else (wr <= r_opp)
                dist_q = abs(wr - r_opp) + abs(wc - c_opp)
                sc = (220 if ahead else 120) - dist_q * 12
                quiet_setups.append((sc, mv, 0))

        wall_scored.sort(reverse=True)
        chosen_walls = wall_scored[:WALL_CANDIDATES_ROOT if is_root else WALL_CANDIDATES]
        if is_root and quiet_setups:
            quiet_setups.sort(reverse=True)
            chosen_walls.extend(quiet_setups[:QUIET_SETUP_ROOT])

        # Gộp nước quân + tường
        combined = [(sc, mv, 0) for sc, mv in pawn_moves]
        combined.extend(chosen_walls)

        if is_root and root_legal_walls is not None:
            lh_mask, lv_mask = root_legal_walls
            keep = []
            for sc, mv, det in combined:
                if mv < 128:
                    keep.append((sc, mv, det))
                elif mv < 192:
                    if (lh_mask >> (mv - 128)) & 1:
                        keep.append((sc, mv, det))
                elif (lv_mask >> (mv - 192)) & 1:
                    keep.append((sc, mv, det))
            combined = keep

        k0, k1 = KILLERS[ply]
        h = HISTORY[me]
        combined.sort(key=lambda it: (it[0], h[it[1]] if it[1] >= 128 else 0), reverse=True)
        for a in (k1, k0, tt_move):
            if a:
                for i, (_, mv, _) in enumerate(combined):
                    if mv == a:
                        combined.insert(0, combined.pop(i))
                        break
        return [(mv, det) for _, mv, det in combined]

    def make_move(self, mv):
        me = self.side
        opp = me ^ 1
        zh = self.zhash
        zm = self.zhash_mir

        if mv < 128:
            prev_sq = self.pawns[me]
            self.pawns[me] = mv
            self.zhash = zh ^ ZOBRIST_PAWN[me][prev_sq] ^ ZOBRIST_PAWN[me][mv] ^ ZOBRIST_SIDE
            self.zhash_mir = zm ^ ZOBRIST_PAWN_MIR[me][prev_sq] ^ ZOBRIST_PAWN_MIR[me][mv] ^ ZOBRIST_SIDE
            self.side = opp
            return (prev_sq, 0, 0)

        w_left = self.walls_left[me]
        self.walls_left[me] = w_left - 1
        self.side = opp
        wz_delta = ZOBRIST_WLEFT[me][w_left] ^ ZOBRIST_WLEFT[me][w_left - 1] ^ ZOBRIST_SIDE

        if mv < 192:
            idx = mv - 128
            self.h_mask |= 1 << idx
            prev_u, prev_d = self.up_bb, self.down_bb
            self.down_bb &= ~H_WALL_TOP2[idx]
            self.up_bb &= ~H_WALL_BOT2[idx]
            self.zhash = zh ^ wz_delta ^ ZOBRIST_HWALL[idx]
            self.zhash_mir = zm ^ wz_delta ^ ZOBRIST_HWALL_MIR[idx]
            return (w_left, prev_u, prev_d)

        idx = mv - 192
        self.v_mask |= 1 << idx
        prev_l, prev_r = self.left_bb, self.right_bb
        self.right_bb &= ~V_WALL_LEFT2[idx]
        self.left_bb &= ~V_WALL_RIGHT2[idx]
        self.zhash = zh ^ wz_delta ^ ZOBRIST_VWALL[idx]
        self.zhash_mir = zm ^ wz_delta ^ ZOBRIST_VWALL_MIR[idx]
        return (w_left, prev_l, prev_r)

    def unmake_move(self, mv, prev_zh, prev_zm, undo):
        opp = self.side
        me = opp ^ 1
        self.side = me
        self.zhash = prev_zh
        self.zhash_mir = prev_zm

        if mv < 128:
            self.pawns[me] = undo[0]
            return

        w_left, b1, b2 = undo
        self.walls_left[me] = w_left
        if mv < 192:
            idx = mv - 128
            self.h_mask ^= 1 << idx
            self.up_bb, self.down_bb = b1, b2
        else:
            idx = mv - 192
            self.v_mask ^= 1 << idx
            self.left_bb, self.right_bb = b1, b2

    def negamax(self, depth, alpha, beta, ply, is_pv=False):
        if (self.nodes & 63) == 0 and time.perf_counter() >= self.deadline:
            self.stop = True
        if self.stop:
            return 0.0

        self.nodes += 1
        me = self.side
        opp = me ^ 1

        if self.pawns[me] // 9 == self.goals[me]:
            return WIN_SCORE - ply
        if self.pawns[opp] // 9 == self.goals[opp]:
            return -WIN_SCORE + ply
        if self.turn_base + ply >= self.max_turns:
            return 0.0

        # Kiểm tra lặp trên đường tìm kiếm hiện tại (phát hiện thế hòa lặp)
        zh = self.zhash
        zm = self.zhash_mir
        if ply >= 2:
            for prev_i in range(ply - 2, -1, -2):
                if self.path_zkeys[prev_i] == zh:
                    return 0.0
        self.path_zkeys[ply] = zh

        # Tàn cuộc 0 tường trong cây: tra RaceTable nếu có sẵn, hoặc cutoff an toàn khi dẫn >= 4 bước
        if self.walls_left[0] == 0 and self.walls_left[1] == 0:
            rkey = (self.h_mask, self.v_mask, self.goals[0], self.goals[1])
            rtab = RACE_CACHE.get(rkey)
            if rtab is not None:
                p0, p1 = self.pawns[0], self.pawns[1]
                rv = rtab[(p0 * 81 + p1) * 2 + me]
                if rv > 0:
                    return WIN_SCORE - ply - (RACE_WIN - rv)
                if rv < 0:
                    return -(WIN_SCORE - ply - (RACE_WIN + rv))
                return 0.0
            d_me = self.dist_of(me)
            d_opp = self.dist_of(opp)
            if d_me < 999 and d_opp < 999:
                if d_me <= d_opp - 4:
                    return WIN_SCORE - ply - d_me * 2
                if d_opp <= d_me - 4:
                    return -(WIN_SCORE - ply - d_opp * 2)

        if depth <= 0 or ply >= MAX_PLY - 2:
            return self.leaf(alpha, beta)

        orig_alpha = alpha
        if zh <= zm:
            canon_z = zh
            mir = False
        else:
            canon_z = zm
            mir = True

        tt_move = 0
        tt_entry = TRANSPOSITION_TABLE.get(canon_z)
        if tt_entry is not None:
            tt_depth, tt_flag, tt_score, raw_mv = tt_entry
            tt_move = MIR_MOVE[raw_mv] if (mir and raw_mv) else raw_mv
            if tt_score > 80000:
                tt_score -= ply
            elif tt_score < -80000:
                tt_score += ply
            if tt_depth >= depth and not is_pv:
                if tt_flag == TT_EXACT:
                    return tt_score
                if tt_flag == TT_LOWER and tt_score >= beta:
                    return tt_score
                if tt_flag == TT_UPPER and tt_score <= alpha:
                    return tt_score

        best_score = -INF
        best_move = 0
        searched_tt = False

        # Staged move gen: thử tt_move trước khi sinh toàn bộ nước tường
        if tt_move:
            valid_tt = True
            if tt_move < 128:
                # Kiểm tra nhanh xem tt_move có nằm trong các nước đi quân hợp lệ không
                valid_tt = any(mv == tt_move for _, mv in self.gen_pawn_moves())
            else:
                valid_tt = self.walls_left[me] > 0 and self._is_legal_tt_wall(tt_move)

            if valid_tt:
                searched_tt = True
                undo = self.make_move(tt_move)
                score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, is_pv)
                self.unmake_move(tt_move, zh, zm, undo)
                if self.stop:
                    return 0.0
                best_score = score
                best_move = tt_move
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        st_mv = MIR_MOVE[best_move] if mir else best_move
                        sv = best_score + ply if best_score > 80000 else (best_score - ply if best_score < -80000 else best_score)
                        _tt_put(canon_z, (depth, TT_LOWER, sv, st_mv))
                        return best_score

        moves = self.gen_moves(ply, tt_move if searched_tt else 0)
        if not moves:
            return self.leaf(alpha, beta)
        if best_move == 0:
            best_move = moves[0][0]

        k0, k1 = KILLERS[ply]
        quiets = []
        opp_has_walls = self.walls_left[opp] > 0
        d_opp_cur = self.dist_of(opp) if (not is_pv and depth >= 3 and opp_has_walls) else 99
        wall_idx = 0

        for i, (mv, det_opp) in enumerate(moves):
            if searched_tt and mv == tt_move:
                continue

            is_wall = mv >= 128
            do_lmr = (
                is_wall
                and opp_has_walls
                and not is_pv
                and depth >= 3
                and wall_idx >= 3
                and d_opp_cur > 2
                and det_opp < 3
                and mv != k0
                and mv != k1
            )
            if is_wall:
                wall_idx += 1

            undo = self.make_move(mv)
            if not searched_tt and i == 0:
                score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, is_pv)
            elif do_lmr:
                red = 2 if (depth >= 5 and wall_idx >= 6) else 1
                score = -self.negamax(depth - 1 - red, -alpha - EPS, -alpha, ply + 1, False)
                if not self.stop and score > alpha:
                    score = -self.negamax(depth - 1, -alpha - EPS, -alpha, ply + 1, False)
                    if not self.stop and alpha < score < beta:
                        score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, True)
            else:
                score = -self.negamax(depth - 1, -alpha - EPS, -alpha, ply + 1, False)
                if not self.stop and alpha < score < beta:
                    score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, True)
            self.unmake_move(mv, zh, zm, undo)

            if self.stop:
                return 0.0

            if score > best_score:
                best_score = score
                best_move = mv
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if is_wall:
                            if k0 != mv:
                                KILLERS[ply][1] = k0
                                KILLERS[ply][0] = mv
                            bonus = depth * depth * 4
                            HISTORY[me][mv] += bonus
                            for qm in quiets:
                                HISTORY[me][qm] -= bonus
                        break
            if is_wall:
                quiets.append(mv)

        if not self.stop:
            store_score = best_score
            if store_score > 80000:
                store_score += ply
            elif store_score < -80000:
                store_score -= ply
            flag = TT_UPPER if best_score <= orig_alpha else (TT_LOWER if best_score >= beta else TT_EXACT)
            st_mv = MIR_MOVE[best_move] if (mir and best_move) else best_move
            _tt_put(canon_z, (depth, flag, store_score, st_mv))

        return best_score


# ============================================================================
# 4. CUỘC ĐUA CHÍNH XÁC 0 TƯỜNG + LUẬT GIỮ CHỐT
# ============================================================================
RACE_WIN = 100000
PLUG_PASS = True
PLUG_PASS_MAX = 0.0


def race_adjacency(up_bb, down_bb, left_bb, right_bb):
    adj = []
    for sq in range(81):
        bit = 1 << sq
        out = []
        if up_bb & bit:
            out.append(sq - 9)
        if down_bb & bit:
            out.append(sq + 9)
        if left_bb & bit:
            out.append(sq - 1)
        if right_bb & bit:
            out.append(sq + 1)
        adj.append(tuple(out))
    return adj


def race_pawn_moves(adj, me, opp):
    out = []
    for nxt in adj[me]:
        if nxt != opp:
            out.append(nxt)
            continue
        jump = opp + opp - me
        if jump in adj[opp]:
            out.append(jump)
        else:
            for side in adj[opp]:
                if side != me:
                    out.append(side)
    return out


def race_table(adj, goal0, goal1):
    size = 81 * 81 * 2
    val = [0] * size
    cnt = [0] * size
    preds = [[] for _ in range(size)]
    frontier = []
    for p0 in range(81):
        if p0 // 9 == goal0:
            continue
        for p1 in range(81):
            if p1 == p0 or p1 // 9 == goal1:
                continue
            base = (p0 * 81 + p1) * 2
            moves0 = race_pawn_moves(adj, p0, p1)
            moves1 = race_pawn_moves(adj, p1, p0)
            for side, moves, goal in ((0, moves0, goal0), (1, moves1, goal1)):
                idx = base + side
                if side == 0:
                    kids = [(y * 81 + p1) * 2 + 1 for y in moves]
                    kids.append(base + 1)
                else:
                    kids = [(p0 * 81 + y) * 2 for y in moves]
                    kids.append(base)
                cnt[idx] = len(kids)
                for k in kids:
                    preds[k].append(idx)
                if any(y // 9 == goal for y in moves):
                    val[idx] = RACE_WIN - 1
                    frontier.append(idx)

    def kids_of(idx):
        pair, side = divmod(idx, 2)
        p0, p1 = divmod(pair, 81)
        if side == 0:
            return [(y * 81 + p1) * 2 + 1 for y in race_pawn_moves(adj, p0, p1)] + [pair * 2 + 1]
        return [(p0 * 81 + y) * 2 for y in race_pawn_moves(adj, p1, p0)] + [pair * 2]

    while frontier:
        nxt_frontier = []
        for idx in frontier:
            v = val[idx]
            if v > 0:
                for parent in preds[idx]:
                    if val[parent]:
                        continue
                    cnt[parent] -= 1
                    if cnt[parent] == 0:
                        worst = min(val[k] for k in kids_of(parent) if val[k])
                        val[parent] = -(worst - 1)
                        nxt_frontier.append(parent)
            else:
                for parent in preds[idx]:
                    if val[parent]:
                        continue
                    val[parent] = RACE_WIN - ((RACE_WIN + v) + 1)
                    nxt_frontier.append(parent)
        frontier = nxt_frontier
    return val


def race_action(state, legal_moves):
    key = (state.h_mask, state.v_mask, state.goals[0], state.goals[1])
    table = RACE_CACHE.get(key)
    if table is None:
        adj = race_adjacency(state.up_bb, state.down_bb, state.left_bb, state.right_bb)
        table = race_table(adj, state.goals[0], state.goals[1])
        if len(RACE_CACHE) >= RACE_CAP:
            RACE_CACHE.pop(next(iter(RACE_CACHE)))
        RACE_CACHE[key] = table

    side = state.side
    p0, p1 = state.pawns[0], state.pawns[1]
    goal_row = state.goals[side]
    best = None
    for r, c in legal_moves:
        y = r * 9 + c
        if y == state.pawns[side ^ 1]:
            continue
        if side == 0:
            score = -table[(y * 81 + p1) * 2 + 1]
        else:
            score = -table[(p0 * 81 + y) * 2]
        rank = (score, 1, -abs(y // 9 - goal_row))
        if best is None or rank > best[0]:
            best = (rank, {"type": "move", "to": [r, c]})

    score = -table[(p0 * 81 + p1) * 2 + (side ^ 1)]
    rank = (score, 0, -abs(state.pawns[side] // 9 - goal_row))
    if best is None or rank > best[0]:
        best = (rank, {"type": "pass"})
    return best[1]


def plug_hold(adj, me, opp, goal_opp):
    seen = [False] * 81
    seen[opp] = True
    stack = [opp]
    while stack:
        cell = stack.pop()
        if cell // 9 == goal_opp:
            return False
        for nxt in adj[cell]:
            if nxt != me:
                outs = (nxt,)
            else:
                jump = nxt + nxt - cell
                outs = (jump,) if jump in adj[nxt] else [z for z in adj[nxt] if z != cell]
            for y in outs:
                if not seen[y]:
                    seen[y] = True
                    stack.append(y)
    return True


# ============================================================================
# 5. GIAO TIẾP VỚI ARENA
# ============================================================================
def _encode_move(mv):
    if mv < 128:
        return {"type": "move", "to": [mv // 9, mv % 9]}
    if mv < 192:
        idx = mv - 128
        return {"type": "wall", "orientation": "H", "row": idx // 8, "col": idx % 8}
    idx = mv - 192
    return {"type": "wall", "orientation": "V", "row": idx // 8, "col": idx % 8}


LAST_INFO = {}


def choose_action_with_info(observation, time_budget=TIME_SOFT):
    global LAST_TURN
    t0 = time.perf_counter()
    soft_deadline = t0 + time_budget
    ext_deadline = t0 + min(TIME_EXT, time_budget * 1.33)
    hard_deadline = t0 + min(TIME_HARD, time_budget * 1.44)

    legal_moves = observation.get("legal_moves") or []
    legal_walls = observation.get("legal_walls") or []
    if not legal_moves and not legal_walls:
        return {"type": "pass"}, 0.0

    goal_row = observation["you"]["goal_row"]
    for r, c in legal_moves:
        if r == goal_row:
            return {"type": "move", "to": [r, c]}, WIN_SCORE

    if legal_moves:
        best_fb = min(legal_moves, key=lambda rc: (abs(rc[0] - goal_row), abs(rc[1] - 4)))
        fallback = {"type": "move", "to": best_fb}
    else:
        w0 = legal_walls[0]
        fallback = {"type": "wall", "orientation": w0["orientation"], "row": w0["row"], "col": w0["col"]}

    turn = observation.get("turn", 0)
    if turn <= 1 or turn < LAST_TURN:
        clear_search_memory()
    LAST_TURN = turn

    was_gc = gc.isenabled()
    gc.disable()
    try:
        state = BitboardQuoridorState(observation, soft_deadline, weights=get_weights_for_obs(observation))
        me = state.side
        GAME_STATE_COUNTS[state.zhash] = GAME_STATE_COUNTS.get(state.zhash, 0) + 1
        root_legal_pawn_set = {r * 9 + c for r, c in legal_moves}

        # 4a. Cả hai hết tường -> giải chính xác bằng bảng duyệt ngược
        if state.walls_left[0] <= 0 and state.walls_left[1] <= 0 and legal_moves:
            try:
                LAST_INFO.clear()
                LAST_INFO.update(depth=0, nodes=0, race=True)
                return race_action(state, legal_moves), 0.0
            except Exception:
                pass

        lh_mask = 0
        lv_mask = 0
        for w in legal_walls:
            idx = w["row"] * 8 + w["col"]
            if w["orientation"] == "V":
                lv_mask |= 1 << idx
            else:
                lh_mask |= 1 << idx

        if OPENING_BOOK:
            bkey, bmir = canon_book_key(state)
            bmv = OPENING_BOOK.get(bkey)
            if bmv is not None:
                if bmir:
                    bmv = MIR_MOVE[bmv]
                is_legal = (
                    (bmv in root_legal_pawn_set) if bmv < 128 else
                    (((lh_mask >> (bmv - 128)) & 1) if bmv < 192 else ((lv_mask >> (bmv - 192)) & 1))
                )
                if is_legal:
                    LAST_INFO.clear()
                    LAST_INFO.update(depth=0, nodes=0, book=True)
                    return _encode_move(bmv), 0.0

        canon_root = min(state.zhash, state.zhash_mir)
        tt_entry = TRANSPOSITION_TABLE.get(canon_root)
        tt_move = 0
        if tt_entry is not None and tt_entry[3]:
            tt_move = MIR_MOVE[tt_entry[3]] if (state.zhash_mir < state.zhash) else tt_entry[3]

        root_list = state.gen_moves(
            0, tt_move, is_root=True,
            root_legal_pawn_set=root_legal_pawn_set,
            root_legal_walls=(lh_mask, lv_mask)
        )
        root_moves = [mv for mv, _ in root_list]
        for sq in root_legal_pawn_set:
            if sq not in root_moves:
                root_moves.append(sq)

        if not root_moves:
            return fallback, 0.0
        if len(root_moves) == 1:
            return _encode_move(root_moves[0]), 0.0

        LAST_INFO.clear()

        d0_me = state.dist_of(me)
        # Hết tường thì ưu tiên các nước thực sự rút ngắn đường đi ngắn nhất tới đích
        if state.walls_left[me] <= 0:
            layers_root = get_goal_layers(
                state.h_mask, state.v_mask, state.goals[me],
                state.up_bb, state.down_bb, state.left_bb, state.right_bb
            )
            ahead = [mv for mv in root_moves if mv < 128 and dist_from_layers(layers_root, mv) < d0_me]
            if ahead:
                root_moves = ahead

        best_move = root_moves[0]
        best_score = -INF

        held = False
        if PLUG_PASS:
            try:
                adj = race_adjacency(state.up_bb, state.down_bb, state.left_bb, state.right_bb)
                held = plug_hold(adj, state.pawns[me], state.pawns[me ^ 1], state.goals[me ^ 1])
            except Exception:
                held = False

        # Phạt lặp thế cờ ở gốc để tránh hòa vô ích khi đang dẫn
        revisit_pen = {}
        for mv in root_moves:
            if mv < 128:
                zh = state.zhash
                zm = state.zhash_mir
                undo = state.make_move(mv)
                cnt = GAME_STATE_COUNTS.get(state.zhash, 0)
                state.unmake_move(mv, zh, zm, undo)
                if cnt > 0:
                    revisit_pen[mv] = REVISIT_PENALTY * cnt

        cur_deadline = soft_deadline
        prev_best = best_move
        for depth in range(1, MAX_DEPTH + 1):
            if time.perf_counter() >= cur_deadline:
                break
            state.deadline = min(cur_deadline, hard_deadline)
            alpha = -INF
            cur_best = -1
            interrupted = False

            for i, mv in enumerate(root_moves):
                if time.perf_counter() >= state.deadline:
                    interrupted = True
                    break
                zh = state.zhash
                zm = state.zhash_mir
                undo = state.make_move(mv)
                bonus = PROGRESS_BONUS * (d0_me - state.dist_of(me)) - revisit_pen.get(mv, 0.0)
                target = alpha - bonus
                if cur_best >= 0:
                    v = -state.negamax(depth - 1, -target - EPS, -target, 1, False)
                    if not state.stop and v > target:
                        v = -state.negamax(depth - 1, -INF, -target, 1, True)
                else:
                    v = -state.negamax(depth - 1, -INF, -target, 1, True)
                state.unmake_move(mv, zh, zm, undo)

                if state.stop:
                    interrupted = True
                    break
                if v > target:
                    alpha = v + bonus
                    cur_best = mv
                    if depth >= 5 and mv != prev_best and cur_deadline < ext_deadline:
                        cur_deadline = ext_deadline
                        state.deadline = min(cur_deadline, hard_deadline)

            if interrupted:
                if cur_best >= 0 and cur_best != root_moves[0]:
                    best_move = cur_best
                    best_score = alpha
                break

            if cur_best >= 0:
                best_move = cur_best
                best_score = alpha
                prev_best = cur_best
                root_moves.remove(cur_best)
                root_moves.insert(0, cur_best)
            LAST_INFO.update(depth=depth, nodes=state.nodes, time=round(time.perf_counter() - t0, 3))
            if best_score > WIN_SCORE - 100:
                break

        if held and best_score <= PLUG_PASS_MAX:
            LAST_INFO["plug_pass"] = best_score
            return {"type": "pass"}, best_score
        return _encode_move(best_move), best_score
    except Exception:
        return fallback, 0.0
    finally:
        if was_gc:
            gc.enable()


def choose_action(observation):
    action, _ = choose_action_with_info(observation, time_budget=TIME_SOFT)
    return action
