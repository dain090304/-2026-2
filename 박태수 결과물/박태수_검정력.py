"""6팀 ②: B안 우세를 찾아내는 검정력 실험 (1주차).

실행: python 실험/담당2_검정력.py

- 승부가 난 사용자 n명의 B 승리 횟수 X ~ Binomial(n, p)
- 95% 양측 Wilson 점수 신뢰구간을 직접 계산
- 하한(lo) > 0.5인 경우에만 'B 우세'로 판단
- 각 (p, n)마다 1,000회 실험, config.SEED로 재현성 보장

참고: p=0.50에서는 '검정력'이 아니라 실제로는 잘못 B 우세라고
판정한 비율(단측 제1종 오류)을 측정한다.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import config as C

PROBABILITIES = (0.50, 0.55, 0.60, 0.65)
SAMPLE_SIZES = (10, 20, 50, 100, 200, 400)
N_RUNS = 1000
Z_975 = 1.959963984540054  # 표준정규분포 97.5% 분위수 (양측 95% CI)


def wilson_ci_95(wins_b: np.ndarray, n: int):
    """성공 횟수 배열과 시행 수 n으로 Wilson 95% 신뢰구간 계산.

    scipy 의존 없이 numpy 수식으로 구현하며 배열 연산을 지원한다.
    """
    if n <= 0:
        raise ValueError("n은 양수여야 합니다.")
    p_hat = np.asarray(wins_b, dtype=float) / n
    z2 = Z_975 ** 2
    denominator = 1 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denominator
    half_width = (Z_975 / denominator) * np.sqrt(
        p_hat * (1 - p_hat) / n + z2 / (4 * n * n)
    )
    return np.maximum(center - half_width, 0.0), np.minimum(center + half_width, 1.0)


def simulate_power(seed: int = C.SEED):
    rng = np.random.default_rng(seed)
    power = {}
    for p in PROBABILITIES:
        power[p] = {}
        for n in SAMPLE_SIZES:
            # 각 반복: 승부가 난 사용자 n명을 모집, B 승리 인원 측정
            wins_b = rng.binomial(n=n, p=p, size=N_RUNS)
            ci_lo, _ = wilson_ci_95(wins_b, n)
            power[p][n] = float(np.mean(ci_lo > 0.5))
    return power


def main():
    power = simulate_power()
    print(f"방식: Wilson 양측 95% CI / B 우세 판정: 하한 > 0.5")
    print(f"시드: {C.SEED} / 조건별 반복: {N_RUNS:,}회")
    print("| 실제 B 승률(p) / 승부 인원(n) | " + " | ".join(map(str, SAMPLE_SIZES)) + " |")
    print("|:--|" + "--:|" * len(SAMPLE_SIZES))
    for p in PROBABILITIES:
        label = f"{p:.2f}" + (" (B 우세 오탐률)" if p == 0.5 else "")
        print("| " + label + " | " + " | ".join(f"{power[p][n]:.1%}" for n in SAMPLE_SIZES) + " |")


if __name__ == "__main__":
    main()
