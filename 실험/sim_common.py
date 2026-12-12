"""[전환 분석 · 6팀] 공통 시뮬레이션 함수 — 가상 사용자로 interleaving 승부를 반복

위치: 실험/sim_common.py
같은 실험/ 폴더 안의 스크립트에서 이렇게 씁니다.

    from sim_common import simulate, position_click, constant_click
    from experiment.interleaving import team_draft

    res = simulate(team_draft)                                   # 기본: p0/(1+i), 2,000명
    res = simulate(team_draft, click_prob=constant_click(0.1))   # ③: 위치 무관 고정 확률
    print(res["b_win_rate"], res["tie_rate"], res["clicks_per_user"])

공통 규칙 (과제 문서 기준)
  - A안·B안 목록 = 같은 상품 100개 중 무작위 12개씩 (= 두 안의 실력이 같음)
  - i번째(0부터) 칸을 누를 확률 = click_prob(i), 기본 p0 / (1 + i), p0 = 0.35
  - 두 목록에 모두 있는 상품은 서버(server.py)와 똑같이 "both"로 바꿔 승부에서 제외
  - 반복 횟수 최소 2,000번, 시드는 config.SEED
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from experiment.interleaving import team_draft, winner  # noqa: E402

N_ITEMS = 100
K = C.K   # 12


# ── 클릭 규칙 ────────────────────────────────────────────────
def position_click(p0=0.35):
    """화면 위쪽일수록 많이 누름: i번째(0부터) 칸 클릭 확률 = p0 / (1 + i)."""
    return lambda i: p0 / (1 + i)


def constant_click(p):
    """위치와 상관없이 모든 칸을 같은 확률 p로 누름 (③ 무승부 실험용)."""
    return lambda i: p


# ── 승자 판정 ────────────────────────────────────────────────
def _temp_winner(sources):
    """②의 winner가 완성되기 전까지 쓰는 임시 판정 (규칙은 같음)."""
    na, nb = sources.count("A"), sources.count("B")
    return "A" if na > nb else "B" if nb > na else "tie"


try:
    winner(["A"])
    judge = winner              # ②가 winner를 채웠으면 그걸 씀
except NotImplementedError:
    judge = _temp_winner


# ── 한 명 시뮬레이션 ─────────────────────────────────────────
def make_lists(rng, n_items=N_ITEMS, k=K):
    """같은 상품 풀에서 A안·B안 목록을 무작위로 k개씩 뽑음."""
    a = [int(x) for x in rng.choice(n_items, k, replace=False)]
    b = [int(x) for x in rng.choice(n_items, k, replace=False)]
    return a, b


def label_sources(mixed, a, b):
    """server.py와 같은 규칙: 양쪽 목록에 다 있는 상품은 "both"."""
    in_a, in_b = set(a), set(b)
    return [(iid, "both" if (iid in in_a and iid in in_b) else team) for iid, team in mixed]


def simulate(mix_fn=team_draft, n_users=2000, click_prob=None, seed=C.SEED,
             n_items=N_ITEMS, k=K):
    """가상 사용자 n_users명에게 A·B를 섞어 보여 주고 승부를 셈.

    mix_fn: (list_a, list_b, k, rng) -> [(item_id, "A"|"B")]
            team_draft 또는 직접 만든 섞기 함수 (rng를 안 써도 인자는 받아야 함)
    click_prob: i -> 클릭 확률. None이면 position_click(0.35)

    반환 dict
      A, B, tie        : 승·무 사람 수
      decided          : 승부 난 사람 수 (A + B)
      b_win_rate       : B / decided  (무승부 제외, decided=0이면 nan)
      tie_rate         : tie / n_users
      clicks_per_user  : 1인당 평균 클릭 수 ("both" 상품 클릭 포함)
    """
    if click_prob is None:
        click_prob = position_click()
    # 목록·섞기·클릭에 난수를 따로 씀 → 섞는 방법만 바꿔도 같은 목록, 같은 클릭 난수로 비교됨
    rng_list, rng_mix, rng_click = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    counts = {"A": 0, "B": 0, "tie": 0}
    total_clicks = 0

    for _ in range(n_users):
        a, b = make_lists(rng_list, n_items, k)
        shown = label_sources(mix_fn(a, b, k, rng_mix), a, b)
        u = rng_click.random(k)              # 칸마다 난수 하나 (목록이 짧아도 개수 고정)
        clicked = [src for i, (_, src) in enumerate(shown) if u[i] < click_prob(i)]
        total_clicks += len(clicked)
        counts[judge(clicked)] += 1

    decided = counts["A"] + counts["B"]
    return {
        **counts,
        "n_users": n_users,
        "decided": decided,
        "b_win_rate": counts["B"] / decided if decided else float("nan"),
        "tie_rate": counts["tie"] / n_users,
        "clicks_per_user": total_clicks / n_users,
    }


if __name__ == "__main__":
    # 동작 확인용: python 실험/sim_common.py
    r = simulate(team_draft)
    print(f"Team-Draft A/A: B 승률 {r['b_win_rate']:.3f}, 무승부 {r['tie_rate']:.3f}, "
          f"1인당 클릭 {r['clicks_per_user']:.2f}, 승부 난 사람 {r['decided']}/{r['n_users']}")
