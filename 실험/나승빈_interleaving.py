"""[6팀 ①] 섞는 방법의 공정성 실험 (A/A 실험) — 나승빈

실력이 같은 두 안(A/A)을 섞었을 때 B 승률이 0.5로 나오는지 비교합니다.
  (가) Team-Draft        : 라운드마다 동전으로 먼저 넣을 팀을 정함
  (나) 단순 번갈아 넣기   : 항상 A 먼저 (A1, B1, A2, B2, ...)
  [대조] 항상 B 먼저      : (나)를 뒤집은 것. 편향 방향이 뒤집히는지 확인
클릭 규칙 두 가지
  위치별 : i번째(0부터) 칸 클릭 확률 = 0.35 / (1 + i)   ← 과제 공통 규칙
  위치무관: 모든 칸 0.1                                    ← 원인 확인용 대조

실행 (kku-recsys-student 폴더에서):
    python 실험/나승빈_interleaving.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))         # 실험/ (sim_common)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # 프로젝트 루트
import config as C  # noqa: E402
from experiment.interleaving import team_draft  # noqa: E402
from sim_common import simulate, position_click, constant_click  # noqa: E402

N_USERS = 2000
N_SEEDS = 5   # 시드 C.SEED, C.SEED+1, ... 로 반복해서 오차 범위 확인


# ── (나) 단순 번갈아 넣기 ─────────────────────────────────────
def make_alternate(first):
    """team_draft와 똑같고, 딱 한 줄(먼저 넣을 팀)만 고정한 섞기 함수를 만든다."""
    second = "B" if first == "A" else "A"

    def alternate(list_a, list_b, k, rng):   # rng는 안 쓰지만 simulate 형식에 맞춰 받음
        lists = {"A": list_a, "B": list_b}
        ptr = {"A": 0, "B": 0}
        shown = set()
        out = []

        def next_new(team):
            lst = lists[team]
            while ptr[team] < len(lst) and lst[ptr[team]] in shown:
                ptr[team] += 1
            if ptr[team] < len(lst):
                item = lst[ptr[team]]
                ptr[team] += 1
                return item
            return None

        while len(out) < k:
            order = [first, second]          # ★ team_draft와 다른 유일한 줄 (동전 없음)
            added = False
            for team in order:
                if len(out) >= k:
                    break
                item = next_new(team)
                if item is None:
                    team = second if team == first else first
                    item = next_new(team)
                if item is None:
                    continue
                shown.add(item)
                out.append((item, team))
                added = True
            if not added:
                break
        return out

    return alternate


METHODS = [
    ("(가) Team-Draft", team_draft),
    ("(나) 번갈아 넣기 (A 먼저)", make_alternate("A")),
    ("[대조] 번갈아 넣기 (B 먼저)", make_alternate("B")),
]
CLICKS = [
    ("위치별 0.35/(1+i)", position_click(0.35)),
    ("위치무관 0.1", constant_click(0.1)),
]


def main():
    # 표 1: 과제 표 (기본 시드, 위치별 클릭)
    print(f"[표 1] A/A 실험, 사용자 {N_USERS}명, seed={C.SEED}, 클릭 = 위치별 0.35/(1+i)")
    print("| 섞는 방법 | B 승률 | 무승부 비율 | 승부 난 사람 |")
    print("|---|---|---|---|")
    for name, fn in METHODS[:2]:
        r = simulate(fn, n_users=N_USERS, seed=C.SEED)
        print(f"| {name} | {r['b_win_rate']:.3f} | {r['tie_rate']:.3f} | {r['decided']} |")

    # 표 2: 원인 확인 (섞는 방법 × 클릭 규칙)
    print(f"\n[표 2] 원인 확인: B 승률 (seed={C.SEED})")
    print("| 섞는 방법 | " + " | ".join(c for c, _ in CLICKS) + " |")
    print("|---|" + "---|" * len(CLICKS))
    for name, fn in METHODS:
        cells = [f"{simulate(fn, n_users=N_USERS, click_prob=cp, seed=C.SEED)['b_win_rate']:.3f}"
                 for _, cp in CLICKS]
        print(f"| {name} | " + " | ".join(cells) + " |")

    # 표 3: 시드 반복 (위치별 클릭) — 0.5에서 벗어난 게 오차인지 편향인지
    seeds = [C.SEED + s for s in range(N_SEEDS)]
    print(f"\n[표 3] 시드 {N_SEEDS}개 반복 (seed {seeds[0]}~{seeds[-1]}), 클릭 = 위치별")
    print("| 섞는 방법 | " + " | ".join(f"seed {s}" for s in seeds) + " | 평균 |")
    print("|---|" + "---|" * (N_SEEDS + 1))
    for name, fn in METHODS[:2]:
        rates = [simulate(fn, n_users=N_USERS, seed=s)["b_win_rate"] for s in seeds]
        print(f"| {name} | " + " | ".join(f"{x:.3f}" for x in rates) + f" | {np.mean(rates):.3f} |")


if __name__ == "__main__":
    main()
