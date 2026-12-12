"""[2주차 · 나승빈] count_by_position 검증 — 정답을 아는 가짜 로그로 "맞게 세는지" 확인

리허설(simulate_live)은 가상 학생이 칸과 상관없이 누르므로 "고르게 나오는 경우"만 확인됩니다.
그래서 클릭 칸을 미리 아는 가짜 로그를 두 가지 규칙으로 만들어, 세기 결과가 정답과 1건도 안 틀리는지 봅니다.

  규칙 위치 : i번째 칸(1부터) 클릭 확률 = p0 / i, p0 = 0.35  (1주차 공통 가정)
  규칙 고르게: 모든 칸 같은 확률 = 위치 규칙의 1인당 기대 클릭 / 12  (1인당 기대 클릭을 같게 맞춤)
  → 바꾼 것: 클릭이 칸에 퍼지는 모양 하나. 고정: 200명, 1인당 기대 클릭 1.09, 화면 12칸, 시드 config.SEED+0~4

    python 실험/나승빈_2주차_검증.py                                    # 표 1~4 → 실험/결과_2주차_클릭위치_검증.md
    python 실험/나승빈_2주차_검증.py --log artifacts/logs/sim_events.jsonl   # 리허설·실제 로그 점검 (11/4 이후)
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

# 파일 이름이 숫자로 시작해 import 문으로는 못 불러오므로 경로로 불러옴
_spec = importlib.util.spec_from_file_location("click_pos", ROOT / "실험" / "2주차_클릭위치.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
count_by_position = _mod.count_by_position

N_POS, P0, N_USERS, N_SEEDS, N_BOOT = 12, 0.35, 200, 5, 1000
DUP_RATE = 0.2                                                    # 표 3 (나): 더블클릭 비율
SEEDS = [C.SEED + k for k in range(N_SEEDS)]
H = sum(1 / i for i in range(1, N_POS + 1))                      # 1 + 1/2 + ... + 1/12
RULES = {
    "위치(p0/i)": [P0 / i for i in range(1, N_POS + 1)],
    "고르게": [P0 * H / N_POS] * N_POS,
}


def theory_top6(probs):
    return sum(probs[:6]) / sum(probs)


def make_log(probs, n_users, seed):
    """가짜 로그 + 정답(칸별 진짜 클릭 수). 세면 안 되는 줄(session/pick/impression/like)도 섞음."""
    rng = np.random.default_rng(seed)
    lines, truth = [], [0] * N_POS
    for u in range(n_users):
        uid = f"u{seed}_{u:03d}"
        lines.append({"anon_id": uid, "event": "session", "item_id": None, "position": None, "source": None})
        for _ in range(5):
            lines.append({"anon_id": uid, "event": "pick", "item_id": "x", "position": None, "source": None})
        for pos in range(1, N_POS + 1):
            lines.append({"anon_id": uid, "event": "impression", "item_id": f"i{pos}", "position": pos,
                          "source": "A" if pos % 2 else "B"})
        for pos in range(1, N_POS + 1):
            if rng.random() < probs[pos - 1]:
                lines.append({"anon_id": uid, "event": "click", "item_id": f"i{pos}", "position": pos, "source": "A"})
                truth[pos - 1] += 1
                if rng.random() < 0.3:      # 찜도 position을 갖지만 클릭으로 세면 안 됨
                    lines.append({"anon_id": uid, "event": "like", "item_id": f"i{pos}", "position": pos, "source": "A"})
    return lines, truth


def top6_share(counts):
    t = sum(counts)
    return sum(counts[:6]) / t if t else float("nan")


def boot_top6(lines, seed):
    """사람 단위 복원추출로 위 6칸 비율 95% 구간 (한 사람의 클릭끼리는 독립이 아니므로 줄 단위가 아니라 사람 단위)."""
    per, seen = {}, set()
    for r in lines:
        p = r.get("position")
        key = (r.get("anon_id"), r.get("item_id"))
        if r.get("event") == "click" and isinstance(p, int) and 1 <= p <= N_POS and key not in seen:
            seen.add(key)                            # count_by_position과 같은 규칙: 같은 사람·같은 상품은 한 번만
            top, tot = per.get(r["anon_id"], (0, 0))
            per[r["anon_id"]] = (top + (p <= 6), tot + 1)
    users = sorted({r["anon_id"] for r in lines})   # set 순서는 실행마다 바뀜 → 정렬해야 같은 시드에서 같은 구간
    arr = np.array([per.get(u, (0, 0)) for u in users], dtype=float).reshape(-1, 2)   # 빈 로그여도 [0, 2] 모양 유지
    if arr[:, 1].sum() == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(N_BOOT, len(arr)))
    s = arr[idx].sum(1)
    ok = s[:, 1] > 0
    r = s[ok, 0] / s[ok, 1]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def naive_hint(lines, n_pos=N_POS):
    """비교용: 과제 HINT 그대로 (범위 검사 없음)"""
    counts = [0] * n_pos
    for r in lines:
        if r["event"] == "click" and r["position"] is not None:
            counts[r["position"] - 1] += 1
    return counts


def run_tables():
    out = []
    # 표 1: 시드별 정답 맞히기
    out += [f"고정 조건(표 1~3): {N_USERS}명, 12칸, p0 = {P0}, 1인당 기대 클릭 {P0 * H:.2f}, 부트스트랩 {N_BOOT}번. "
            f"표 1·2는 시드 {SEEDS[0]}~{SEEDS[-1]}, 표 3은 시드 {SEEDS[0]}", "",
            "### 표 1. 정답을 아는 가짜 로그로 세기 (200명, 시드별)", "",
            "| 규칙 | 시드 | 넣은 클릭(정답) | 함수가 센 클릭 | 칸별 12개 모두 일치 | 위 6칸 비율 | 95% 구간(사람 단위 부트스트랩) |",
            "|---|---|---|---|---|---|---|"]
    summary = {}
    for name, probs in RULES.items():
        for s in SEEDS:
            lines, truth = make_log(probs, N_USERS, s)
            got = count_by_position(lines)
            lo, hi = boot_top6(lines, s)
            sh = top6_share(got)
            summary.setdefault(name, []).append((got == truth, sh, lo, hi, sum(got)))
            out.append(f"| {name} | {s} | {sum(truth)} | {sum(got)} | {'O' if got == truth else 'X'} "
                       f"| {sh:.1%} | {lo:.1%} ~ {hi:.1%} |")
    # 표 2: 시드 5개 요약
    out += ["", f"### 표 2. 시드 {N_SEEDS}개 요약 (200명)", "",
            "| 규칙 | 이론 위 6칸 비율 | 위 6칸 비율 평균 (최소~최대) | 1인당 클릭 평균 | 정답 일치 | 95% 구간 폭 평균 |",
            "|---|---|---|---|---|---|"]
    for name, probs in RULES.items():
        rows = summary[name]
        sh = [r[1] for r in rows]
        w = [r[3] - r[2] for r in rows]
        clicks = [r[4] / N_USERS for r in rows]
        out.append(f"| {name} | {theory_top6(probs):.1%} | {np.mean(sh):.1%} ({min(sh):.1%}~{max(sh):.1%}) "
                   f"| {np.mean(clicks):.2f} | {sum(r[0] for r in rows)}/{N_SEEDS} | ±{np.mean(w) / 2:.1%} |")
    # 표 3: 로그가 잘못 찍혔을 때 대조 — (가) position이 0부터, (나) 더블클릭으로 클릭이 두 번 찍힘
    lines, truth = make_log(RULES["위치(p0/i)"], N_USERS, SEEDS[0])
    shifted = [dict(r, position=r["position"] - 1) if r["position"] is not None else r for r in lines]
    rng = np.random.default_rng(C.SEED)
    doubled, n_dup = [], 0
    for r in lines:
        doubled.append(r)
        if r["event"] == "click" and rng.random() < DUP_RATE:   # 같은 줄이 한 번 더 찍힘
            doubled.append(dict(r))
            n_dup += 1

    def row(case, name, f, data):
        try:
            c = f(data)
            return f"| {case} | {name} | {sum(c)} | {c[0]} | {c[11]} | {top6_share(c):.1%} |"
        except ValueError as e:
            return f"| {case} | {name} | 멈춤: {e} | - | - | - |"
    t = f"| {{}} | 정답 | {sum(truth)} | {truth[0]} | {truth[11]} | {top6_share(truth):.1%} |"
    out += ["", f"### 표 3. 대조: 로그가 잘못 찍혔다면 (위치 규칙, 시드 {SEEDS[0]})", "",
            f"(가) position이 0부터 찍힘 · (나) 클릭 중 {DUP_RATE:.0%}가 더블클릭으로 한 번 더 찍힘 (이번엔 {n_dup}줄)", "",
            "| 상황 | 세는 방법 | 센 클릭 | 1번째 칸 | 12번째 칸 | 위 6칸 비율 |", "|---|---|---|---|---|---|",
            t.format("(가) 0부터"),
            row("(가) 0부터", "HINT 그대로", naive_hint, shifted),
            row("(가) 0부터", "내 코드", count_by_position, shifted),
            t.format("(나) 더블클릭"),
            row("(나) 더블클릭", "HINT 그대로", naive_hint, doubled),
            row("(나) 더블클릭", "내 코드", count_by_position, doubled),
            "", "(가) HINT 그대로면 에러 없이 총 클릭 수가 정답과 같아서 못 알아챔(0번 칸 클릭이 counts[-1] = 12번째 칸으로 감). 내 코드는 바로 멈춤.",
            "(나) 서버(/api/event)는 중복 클릭을 막지 않음. HINT 그대로면 더블클릭만큼 부풀고, 내 코드는 같은 사람·같은 상품을 한 번만 세서 정답과 같음."]
    out += power_table()
    text = "\n".join(out)
    print(text)
    dst = ROOT / "실험" / "결과_2주차_클릭위치_검증.md"
    dst.write_text(text + "\n", encoding="utf-8")
    print(f"\n저장: {dst}")


POWER_A = [0.0, 0.25, 0.5, 1.0]        # 위치 효과 세기: 클릭 확률 ∝ 1 / i^a (a=0 효과 없음, a=1 1주차 가정)
POWER_N = [20, 50, 100, 200]
POWER_REPS = 300


def probs_for(a):
    """1인당 기대 클릭을 위치 규칙(1.09)과 같게 맞춘 1/i^a 모양"""
    w = [1 / i ** a for i in range(1, N_POS + 1)]
    scale = P0 * H / sum(w)
    return [scale * x for x in w]


def power_table():
    """몇 명이 오면 위 칸 효과를 잡아내나: 95% 구간 아래 끝이 50%를 넘은 비율 (a=0 칸은 잘못 잡은 비율)"""
    out = ["", f"### 표 4. 추가: 몇 명이 오면 위치 효과를 잡아내나 — 검정력(power), 칸마다 {POWER_REPS}번 반복", "",
           f"효과 세기 a: i번째 칸 클릭 확률 ∝ 1/i^a (1인당 기대 클릭은 {P0 * H:.2f}로 고정). "
           "a = 0이면 위치 효과 없음(위 6칸 50%), a = 1이면 1주차 가정 p0/i(위 6칸 79%)", "",
           "칸 = 검정력(power): 95% 구간 아래 끝이 50%를 넘어 \"위 칸이 더 눌린다\"고 맞게 판정한 비율. "
           "a = 0 줄만 1종 오류(거짓 양성): 효과가 없는데 있다고 잘못 판정한 비율(낮을수록 좋음)", "",
           f"고정 조건(표 4): 12칸, 1인당 기대 클릭 {P0 * H:.2f}, 부트스트랩 {N_BOOT}번, 반복마다 다른 시드(config.SEED에서 정해짐)", "",
           "| 효과 세기 a | 이론 위 6칸 비율 | " + " | ".join(f"{n}명" for n in POWER_N) + " |",
           "|---|---|" + "---|" * len(POWER_N)]
    for a in POWER_A:
        probs = probs_for(a)
        cells = []
        for n in POWER_N:
            hit = 0
            for r in range(POWER_REPS):
                s = C.SEED * 1000 + int(a * 100) * 10000 + n * 7 + r
                lines, _ = make_log(probs, n, s)
                lo, _hi = boot_top6(lines, s)
                hit += lo > 0.5
            cells.append(f"{hit / POWER_REPS:.0%}")
        out.append(f"| {a} | {theory_top6(probs):.1%} | " + " | ".join(cells) + " |")
    return out


def p_max_at_least(n, m, k=N_POS):
    """각 칸 1/k로 고르게 n건이 떨어질 때 가장 많은 칸이 m건 이상일 확률. 난수 없이 정확 계산.
    P(모든 칸 <= m-1) = n!/k^n * [x^n] (sum_{j<m} x^j/j!)^k"""
    from fractions import Fraction
    from math import factorial
    if m <= 0:
        return 1.0
    base = [Fraction(1, factorial(j)) for j in range(min(m, n + 1))]
    poly = [Fraction(1)]
    for _ in range(k):
        new = [Fraction(0)] * min(len(poly) + len(base) - 1, n + 1)
        for i, a in enumerate(poly):
            for j, b in enumerate(base):
                if i + j > n:
                    break
                new[i + j] += a * b
        poly = new
    coef = poly[n] if n < len(poly) else Fraction(0)
    return float(1 - coef * factorial(n) / Fraction(k) ** n)


def check_log(path):
    lines = [json.loads(s) for s in open(path, encoding="utf-8") if s.strip()]
    clicks = [r for r in lines if r.get("event") == "click"]
    ints = [r.get("position") for r in clicks if isinstance(r.get("position"), int)]
    n_none = sum(r.get("position") is None for r in clicks)
    bad = [p for p in ints if not 1 <= p <= N_POS] + [r.get("position") for r in clicks
                                                      if r.get("position") is not None and not isinstance(r.get("position"), int)]
    users = {r.get("anon_id") for r in lines}
    print(f"로그: {path}")
    print(f"사람 {len(users)}명 · 클릭 {len(clicks)}건 · 빈 position 클릭 {n_none}건(안 셈) · 1~{N_POS} 밖 position 클릭 {len(bad)}건")
    if bad:
        if 0 in ints:
            print("경고: position 0이 있음 → 로그가 0부터 찍히는지 server.py log_event 확인")
        print(f"범위 밖 position 예: {bad[:5]} → count_by_position이 멈추므로 원인부터 확인")
        return
    counts = count_by_position(lines)
    n_dup = len(clicks) - n_none - sum(counts)
    if sum(counts) == 0:
        print("센 클릭 0건 → 위 6칸 비율을 구할 수 없음")
        return
    lo, hi = boot_top6(lines, C.SEED)
    print(f"센 클릭 {sum(counts)}건 (같은 사람·같은 상품 중복 클릭 {n_dup}건은 한 번만 셈)")
    print(f"위 6칸 비율 {top6_share(counts):.1%} (95% 구간 {lo:.1%} ~ {hi:.1%})")
    print(f"비교 기준: 위치 효과 없음 50.0% · 1주차 가정(p0/i) {theory_top6(RULES['위치(p0/i)']):.1%}")
    top = max(counts)
    print(f"가장 많은 칸: {counts.index(top) + 1}번째 {top}건 → 위치 효과가 없어도 12칸 중 한 칸이 {top}건 이상 나올 확률 "
          f"{p_max_at_least(sum(counts), top):.1%} (정확 계산)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="점검할 로그 파일 (없으면 가짜 로그로 표 1~4)")
    a = ap.parse_args()
    if a.log:
        check_log(a.log)
    else:
        run_tables()


if __name__ == "__main__":
    main()
