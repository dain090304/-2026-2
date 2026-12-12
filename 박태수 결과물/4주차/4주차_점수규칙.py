"""[4주차 · 박태수] 공통 상품 배치와 클릭 위치 효과에 따른 점수 규칙 비교.

    python 실험/3주차_점수규칙.py --both 0.126 --position 0
    python 실험/3주차_점수규칙.py --both 0.126 --position 0.1

각 화면의 12칸을 독립 생성한다. 공통 상품은 위 여섯 칸에 더 자주 놓이며,
공통 클릭의 귀속은 A/B 동전으로 정한다. 위치 k의 클릭률은
기본 클릭률 × (1 - position) ** (k - 1), B 전용은 여기에 lift를 곱한다.
위치 효과 외 조건을 동일하게 비교하도록 난수 스트림을 분리한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment.interleaving import win_rate_ci


def common_probabilities(both: float, placement: str = "top") -> np.ndarray:
    """위·아래의 평균을 both로 보존한다. 0.126이면 위 15.9%, 아래 9.3%."""
    if not np.isfinite(both) or not 0 <= both <= 1:
        raise ValueError("both must be between 0 and 1")
    if placement not in ("top", "uniform"):
        raise ValueError("placement must be top or uniform")
    # 나승빈 시드 42의 위 15.9%, 아래 9.3%, 전체 12.6%를 기준으로 비율 보존.
    delta = min((11 / 42) * both, 1 - both) if placement == "top" else 0.0
    return np.array([both + delta] * 6 + [both - delta] * 6, dtype=float)


def click_probabilities(click: float, lift: float, position: float):
    if not (0 <= click <= 1 and 0 <= position <= 1 and lift >= 0):
        raise ValueError("click and position must be in [0,1]; lift must be nonnegative")
    decay = (1 - position) ** np.arange(12)
    # 3주차 멘토 코드는 위치 감쇠 전에 B의 기본 클릭 확률을 1로 제한했다.
    return click * decay, min(1.0, click * lift) * decay


def one(rng, n, both, p, lift, position=0, placement="top"):
    """동일 가상 클릭에 두 규칙을 적용해 (B승,A승) 두 쌍을 반환한다."""
    if n <= 0:
        raise ValueError("n must be positive")
    cp = common_probabilities(both, placement)
    pa, pb = click_probabilities(p, lift, position)
    common = rng.random((n, 12)) < cp
    exclusive_b = rng.random((n, 12)) < .5
    random_click = rng.random((n, 12))
    # 공통 상품은 A와 B 사이 품질 차이 없이 기본 클릭 확률을 사용한다.
    clicked = random_click < np.where(common | ~exclusive_b, pa, pb)
    ac = (clicked & ~common & ~exclusive_b).sum(axis=1)
    bc = (clicked & ~common & exclusive_b).sum(axis=1)
    coin = rng.random((n, 12)) < .5
    common_a = (clicked & common & coin).sum(axis=1)
    common_b = (clicked & common & ~coin).sum(axis=1)
    return ((int((bc > ac).sum()), int((ac > bc).sum())),
            (int((bc + common_b > ac + common_a).sum()),
             int((ac + common_a > bc + common_b).sum())))


def run(both, position, seed, reps=400, click=.1, placement="top"):
    common_probabilities(both, placement)
    click_probabilities(click, 1, position)
    if reps <= 0 or seed < 0:
        raise ValueError("reps must be positive and seed nonnegative")
    sample_rng = np.random.default_rng(seed)
    ci_rng = np.random.default_rng(np.random.SeedSequence([seed, 82431]))
    rows = []
    for n in (50, 100, 200):
        for lift in (1.0, 1.25, 1.5, 2.0):
            decisive = [0, 0]
            b_flags = [[], []]
            a_flags = [[], []]
            for _ in range(reps):
                outcomes = one(sample_rng, n, both, click, lift, position, placement)
                seeds = ci_rng.integers(0, 2**32, size=2, dtype=np.uint32)
                for k, (b, a) in enumerate(outcomes):
                    decisive[k] += b + a
                    flag_b = flag_a = False
                    if b + a >= 20:
                        _, lo, hi = win_rate_ci(b, a, n_boot=500, seed=int(seeds[k]))
                        flag_b, flag_a = bool(lo > .5), bool(hi < .5)
                    b_flags[k].append(int(flag_b))
                    a_flags[k].append(int(flag_a))
            rows.append({"students": n, "lift": lift, "reps": reps,
                         "exclude_decisive_sum": decisive[0], "credit_decisive_sum": decisive[1],
                         "exclude_b_count": sum(b_flags[0]), "credit_b_count": sum(b_flags[1]),
                         "exclude_a_count": sum(a_flags[0]), "credit_a_count": sum(a_flags[1]),
                         "paired_b_flags": list(map(list, zip(*b_flags)))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--both', type=float, default=.46)
    ap.add_argument('--position', type=float, default=0, help='위치 감쇠율(0~1)')
    ap.add_argument('--click', type=float, default=.10)
    ap.add_argument('--reps', type=int, default=400)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--placement', choices=['top', 'uniform'], default='top')
    ap.add_argument('--out-dir', type=Path, default=ROOT / '실험' / '박태수_4주차_결과')
    a = ap.parse_args()
    try:
        rows = run(a.both, a.position, a.seed, a.reps, a.click, a.placement)
    except ValueError as e:
        ap.error(str(e))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    key = f'both{a.both:.3f}_pos{a.position:.3f}_seed{a.seed}_{a.placement}'.replace('.', 'p')
    metadata = {'both': a.both, 'position': a.position, 'seed': a.seed,
                'reps': a.reps, 'click': a.click, 'placement': a.placement,
                'common_probabilities': common_probabilities(a.both, a.placement).tolist(),
                'rows': rows}
    (a.out_dir / (key + '.json')).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['| 학생 수 | lift | 제외: 평균 승부 | 제외: B 우세 | 제외: A 우세 | 넣은 쪽: 평균 승부 | 넣은 쪽: B 우세 | 넣은 쪽: A 우세 |',
             '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['students']} | {r['lift']:.2f} | {r['exclude_decisive_sum']/a.reps:.1f} | {r['exclude_b_count']}/{a.reps} ({100*r['exclude_b_count']/a.reps:.2f}%) | {r['exclude_a_count']}/{a.reps} | {r['credit_decisive_sum']/a.reps:.1f} | {r['credit_b_count']}/{a.reps} ({100*r['credit_b_count']/a.reps:.2f}%) | {r['credit_a_count']}/{a.reps} |")
    probs = common_probabilities(a.both, a.placement)
    header = (f"# 4주차 점수 규칙: 공통 {a.both:.1%}, 위치 감쇠 {a.position}, 시드 {a.seed}\n\n"
              f"배치 {a.placement}, 위 6칸 공통 확률 {probs[0]:.3%}, 아래 6칸 {probs[6]:.3%}; "
              f"클릭 기준 {a.click}, 반복 {a.reps}, 부트스트랩 500회, 최소 승부 20명.\n\n")
    path = a.out_dir / (key + '.md')
    path.write_text(header + '\n'.join(lines) + '\n', encoding='utf-8')
    print(path.read_text(encoding='utf-8'))
    print('저장:', path)


if __name__ == '__main__':
    main()
