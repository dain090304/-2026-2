"""[전환 분석 · 6팀 ④] 판정 기준 검증 실험 — 유지연

실력이 같은 두 안(p = 0.5)에서 승부 난 사람이 n명일 때,
부트스트랩 95% 신뢰구간이 "B 우세" 또는 "A 우세"라고 잘못 판정하는 비율을 잰다.

실행 (kku-recsys-student 폴더에서):
    python 실험/유지연_판정기준.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))         # 실험/ 폴더 (sim_common)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # 프로젝트 맨 위 폴더 (config, experiment)
import config as C  # noqa: E402
from experiment.interleaving import team_draft  # noqa: E402
from sim_common import make_lists, label_sources, position_click, judge  # noqa: E402

N_LIST = [5, 10, 20, 50, 100]     # 승부 난 사람 수
REPEAT = 1000                     # n마다 반복 횟수 (④ 과제: 1,000번)
N_BOOT = 2000                     # 부트스트랩 다시 뽑기 횟수
K = C.K                           # 화면 칸 수 (12)
CLICK = position_click(0.35)      # 공통 클릭 규칙

# 난수를 용도별로 나눔. 시드는 config.SEED (42)
rng_list, rng_mix, rng_click, rng_boot = (
    np.random.default_rng(s) for s in np.random.SeedSequence(C.SEED).spawn(4))


def one_user():
    """가상 학생 1명: 섞인 화면 12칸을 보고 클릭 → "A" / "B" / "tie"."""
    a, b = make_lists(rng_list)                                # A안·B안 12개씩 (실력 같음)
    shown = label_sources(team_draft(a, b, K, rng_mix), a, b)  # 섞기 + 공통 상품은 "both"
    u = rng_click.random(K)
    clicked = [src for i, (_, src) in enumerate(shown) if u[i] < CLICK(i)]
    return judge(clicked)


def collect_decisive(n):
    """승부 난 학생이 n명 모일 때까지 받음 (무승부는 버림). 1 = B 승, 0 = A 승.
    두 번째 값은 그동안 온 전체 학생 수."""
    results, visitors = [], 0
    while len(results) < n:
        visitors += 1
        w = one_user()
        if w != "tie":
            results.append(1 if w == "B" else 0)
    return np.array(results), visitors


def bootstrap_ci(results):
    """n명에서 n명을 복원추출해 B 승률을 N_BOOT번 다시 계산 → 아래 2.5%, 위 2.5% 지점."""
    n = len(results)
    idx = rng_boot.integers(0, n, size=(N_BOOT, n))
    rates = results[idx].mean(axis=1)
    return np.percentile(rates, [2.5, 97.5])


def main():
    print("| n | 잘못 판정한 비율 |")
    print("|---|---|")
    visitors_per = {}
    for n in N_LIST:
        wrong, visitors = 0, 0
        for _ in range(REPEAT):
            results, v = collect_decisive(n)
            visitors += v
            lo, hi = bootstrap_ci(results)
            if lo > 0.5 or hi < 0.5:      # "B 우세" 또는 "A 우세" → 실력이 같으니 잘못 판정
                wrong += 1
        visitors_per[n] = visitors / REPEAT
        print(f"| {n} | {wrong / REPEAT:.1%} |")

    # 결정의 근거: 승부 난 사람 n명을 모으려면 평균 몇 명이 와야 하나
    print(f"\n승부 난 사람 20명 → 평균 {visitors_per[20]:.0f}명 필요, 50명 → 평균 {visitors_per[50]:.0f}명 필요")


if __name__ == "__main__":
    main()