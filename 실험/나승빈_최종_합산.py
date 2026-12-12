"""[최종 보고서 · 나승빈] 4주차 리허설 시드 5개를 합쳐 보면 — '차이 없음'은 차이가 없어서인가, 사람이 적어서인가

새 실험이 아니다. 4주차에 이미 낸 결과(최종 조합 모델, 시뮬레이션 시드 42~46, 가상 학생 200명씩)를 다시 묶어 계산한다.

  입력: 실험/나승빈_4주차.md 2-2 표의 승부 숫자 (= 실험/나승빈_4주차/결과_seed*.md 를 코드로 옮긴 값)
  무승부 = 200 - A 승 - B 승 (클릭이 없거나 A·B 클릭 수가 같은 사람)

    python 실험/나승빈_최종_합산.py            # 표 1~4 → 실험/결과_나승빈_최종_합산.md
    python 실험/나승빈_최종_합산.py --check    # 결과 파일 5개를 직접 읽어 아래 입력 숫자와 같은지 확인

  표 1: 입력 확인 — 시드별 B 승률을 다시 계산해 4주차 md에 적힌 값과 맞는지
  표 2: 시드 5개 합산(가상 학생 1,000명) B 승률과 95% 구간, 판정
  표 3: 검출력 — 합산 비율이 참이라고 놓고, N명 리허설을 한 번 했을 때 'B 우세'로 잡힐 확률
  표 4: 200명 리허설 한 번으로 80% 이상 잡으려면 B 승률이 얼마여야 하나
판정 규칙은 팀과 같다: 승부 난 사람을 2,000번 다시 뽑는 부트스트랩 95% 구간이 전부 0.5 위면 'B 우세',
전부 0.5 아래면 'A 우세', 0.5를 포함하면 '차이 없음', 승부 인원 20명 미만이면 '표본 부족'.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

SEED = 42                      # config.SEED와 같은 값 (이 스크립트는 프로젝트 폴더 밖에서도 돌도록 직접 적음)
N_BOOT = 2000                  # 부트스트랩 재표집 횟수 (3주차 보충 스크립트와 같음)
N_REP = 1000                   # 검출력 계산에서 가상 리허설을 반복하는 횟수
N_PER_SEED = 200               # 시드 하나당 가상 학생 수
RULES = ("공통 상품 제외", "넣은 쪽 점수")

# 시드: {규칙: (A 승, B 승)}  — 실험/나승빈_4주차.md 2-2 표
SEED_RESULTS = {
    42: {"공통 상품 제외": (49, 65), "넣은 쪽 점수": (56, 66)},
    43: {"공통 상품 제외": (51, 70), "넣은 쪽 점수": (54, 73)},
    44: {"공통 상품 제외": (55, 64), "넣은 쪽 점수": (56, 66)},
    45: {"공통 상품 제외": (51, 56), "넣은 쪽 점수": (57, 60)},
    46: {"공통 상품 제외": (54, 69), "넣은 쪽 점수": (62, 69)},
}
# 4주차 md 2-2에 적힌 값 (승부 인원, B 승률, 95% 구간) — 표 1에서 입력이 맞는지 대조
MD_REPORTED = {
    42: {"공통 상품 제외": (114, 0.570, 0.482, 0.658), "넣은 쪽 점수": (122, 0.541, 0.459, 0.631)},
    43: {"공통 상품 제외": (121, 0.579, 0.488, 0.661), "넣은 쪽 점수": (127, 0.575, 0.488, 0.654)},
    44: {"공통 상품 제외": (119, 0.538, 0.445, 0.630), "넣은 쪽 점수": (122, 0.541, 0.459, 0.631)},
    45: {"공통 상품 제외": (107, 0.523, 0.430, 0.617), "넣은 쪽 점수": (117, 0.513, 0.419, 0.598)},
    46: {"공통 상품 제외": (123, 0.561, 0.472, 0.650), "넣은 쪽 점수": (131, 0.527, 0.443, 0.611)},
}
RESULT_FILES = {42: "결과_seed42_1회.md", 43: "결과_seed43.md", 44: "결과_seed44.md",
                45: "결과_seed45.md", 46: "결과_seed46.md"}


def counts(a, b, n=N_PER_SEED):
    return np.array([a, b, n - a - b])


def boot_ci(c, rng, reps=N_BOOT):
    """c = [A 승, B 승, 무승부]. 승부 난 사람(A 승 + B 승)을 복원추출해 B 승률의 95% 구간.
    한 명씩 다시 뽑아 B 승을 세는 것 = 이항분포(승부 인원, B 승률)에서 뽑는 것과 같아서 그렇게 계산한다."""
    n = int(c[0] + c[1])
    r = rng.binomial(n, c[1] / n, size=reps) / n
    lo, hi = np.percentile(r, [2.5, 97.5])
    return c[1] / n, float(lo), float(hi)


def verdict(lo, hi, n_dec):
    if n_dec < 20:
        return "표본 부족"
    return "B 우세" if lo > 0.5 else "A 우세" if hi < 0.5 else "차이 없음"


def power(p, n_people, rng, reps=N_REP):
    """학생 한 명이 A 승/B 승/무승부일 확률이 p일 때, n_people명 리허설 한 번에서 'B 우세'로 판정되는 비율"""
    hit = 0
    for _ in range(reps):
        c = rng.multinomial(n_people, p)
        if c[0] + c[1] < 20:
            continue
        _, lo, hi = boot_ci(c, rng)
        hit += verdict(lo, hi, c[0] + c[1]) == "B 우세"
    return hit / reps


def check_files(folder):
    """결과 파일 5개에서 직접 승부 숫자를 읽어 SEED_RESULTS와 비교"""
    ok = True
    for s, name in RESULT_FILES.items():
        p = Path(folder) / name
        if not p.exists():
            print(f"없음: {p}")
            ok = False
            continue
        t = p.read_text(encoding="utf-8")
        rows = re.findall(r"^\| (공통 상품 제외|넣은 쪽 점수) \| (\d+) \| (\d+) \| (\d+) \|", t, re.M)
        if sorted(r[0] for r in rows) != sorted(RULES):
            print(f"형식 다름: {p.name}에서 두 규칙 줄을 찾지 못함 → 직접 열어 확인")
            ok = False
        for rule, a, b, tie in rows:
            got = (int(a), int(b))
            exp = SEED_RESULTS[s][rule]
            same = got == exp and int(a) + int(b) + int(tie) == N_PER_SEED
            ok &= same
            print(f"{'OK ' if same else '다름'} 시드 {s} {rule}: 파일 A {a} · B {b} · 무승부 {tie} / 입력 {exp}")
    print("결과 파일과 입력 숫자 일치" if ok else "일치하지 않는 곳이 있음 → 입력 숫자를 결과 파일 기준으로 고칠 것")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="실험/나승빈_4주차/결과_seed*.md 를 읽어 입력 숫자 확인")
    ap.add_argument("--folder", default=str(Path(__file__).resolve().parent / "나승빈_4주차"))
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check_files(a.folder) else 1)

    rng = np.random.default_rng(SEED)
    out = ["고정 조건: 4주차 최종 조합 모델(학습 10회·온도 0.10·번호 가림 0.5), 실제 H&M 표본(지문 v1-3cb229cf2f), "
           f"시뮬레이션 시드 42~46 × 가상 학생 {N_PER_SEED}명, 부트스트랩 {N_BOOT}번, 검출력 반복 {N_REP}번, 난수 시드 {SEED}",
           "가상 학생은 칸 위치와 상관없이 고른 옷의 색을 보고 누르도록 만들어져 있다. 아래 숫자는 모두 이 가상 학생 안에서의 결과다.", ""]

    # 표 1: 입력 확인
    out += ["### 표 1. 입력 확인 — 시드별 B 승률 다시 계산 (4주차 md 2-2와 같아야 함)", "",
            "| 시드 | 규칙 | A 승 · B 승 · 무승부 | 승부 인원 | B 승률 | 4주차 md | 95% 구간 (이번 계산) | 4주차 md 구간 | 판정 |",
            "|---|---|---|---|---|---|---|---|---|"]
    all_match = True
    for s in SEED_RESULTS:
        for rule in RULES:
            c = counts(*SEED_RESULTS[s][rule])
            rate, lo, hi = boot_ci(c, rng)
            n_md, r_md, lo_md, hi_md = MD_REPORTED[s][rule]
            match = (c[0] + c[1] == n_md) and round(rate, 3) == r_md
            all_match &= match
            out.append(f"| {s} | {rule} | {c[0]} · {c[1]} · {c[2]} | {c[0] + c[1]} | {rate:.3f} | {r_md:.3f}{'' if match else ' (다름)'} "
                       f"| {lo:.3f}~{hi:.3f} | {lo_md:.3f}~{hi_md:.3f} | {verdict(lo, hi, c[0] + c[1])} |")
    out.append("")
    out.append("승부 인원·B 승률 10칸 모두 4주차 md와 같음" if all_match else "4주차 md와 다른 칸이 있음 (표에 '(다름)')")
    out.append("구간은 부트스트랩이라 끝값이 한 칸(1/승부 인원) 정도 다를 수 있다. 판정은 10칸 모두 4주차와 같이 '차이 없음'.")

    # 표 2: 합산
    pooled = {rule: sum(counts(*SEED_RESULTS[s][rule]) for s in SEED_RESULTS) for rule in RULES}
    out += ["", "### 표 2. 시드 5개 합산 (가상 학생 1,000명)", "",
            "| 규칙 | A 승 · B 승 · 무승부 | 승부 인원 | B 승률 (95% 구간) | 판정 |", "|---|---|---|---|---|"]
    for rule in RULES:
        c = pooled[rule]
        rate, lo, hi = boot_ci(c, rng)
        out.append(f"| {rule} | {c[0]} · {c[1]} · {c[2]} | {c[0] + c[1]} | {rate:.3f} ({lo:.3f}~{hi:.3f}) | {verdict(lo, hi, c[0] + c[1])} |")
    out.append("")
    out.append("두 규칙은 같은 클릭 로그를 다르게 센 것이라 서로 독립된 근거가 아니다(시드 5개 = 독립 근거 5개).")

    # 표 3: 검출력
    ns = [200, 500, 1000, 1500, 2000]
    out += ["", "### 표 3. 검출력 — 합산 비율이 참이라면, N명 리허설 한 번에서 'B 우세'로 잡힐 확률", "",
            "학생 한 명이 A 승/B 승/무승부일 확률 = 표 2의 합산 비율. 그 확률로 N명을 뽑아 위와 같은 판정을 "
            f"{N_REP}번 반복.", "",
            "| 규칙 | 참 B 승률 | 무승부 비율 | " + " | ".join(f"{n:,}명" for n in ns) + " | 80%를 처음 넘는 인원 |",
            "|---|---|---|" + "---|" * len(ns) + "---|"]
    for rule in RULES:
        c = pooled[rule]
        p = c / c.sum()
        pw = {n: power(p, n, rng) for n in range(200, 3001, 100)}     # 100명 간격으로 한 번씩만 계산해 표와 기준을 같은 값으로
        cells = [f"{pw[n]:.1%}" for n in ns]
        need = next((f"약 {n:,}명" for n in sorted(pw) if pw[n] >= 0.8), "3,000명 초과")
        out.append(f"| {rule} | {c[1] / (c[0] + c[1]):.3f} | {p[2]:.1%} | " + " | ".join(cells) + f" | {need} |")

    # 표 4: 200명으로 잡을 수 있는 차이
    c = pooled["공통 상품 제외"]
    tie = c[2] / c.sum()
    out += ["", f"### 표 4. 200명 리허설 한 번으로 'B 우세'를 잡을 확률 — 참 B 승률별 (무승부 비율 {tie:.1%} 고정, 공통 상품 제외 기준)", "",
            "| 참 B 승률 | 0.55 | 0.60 | 0.65 | 0.70 |", "|---|---|---|---|---|"]
    pw = {}
    for k in range(55, 81):                     # 참 B 승률 0.55~0.80, 0.01 간격으로 한 번씩만 계산
        pb = k / 100
        pw[k] = power(np.array([(1 - tie) * (1 - pb), (1 - tie) * pb, tie]), 200, rng)
    out.append("| 'B 우세'로 잡힐 확률 | " + " | ".join(f"{pw[k]:.1%}" for k in (55, 60, 65, 70)) + " |")
    first80 = next((k / 100 for k in sorted(pw) if pw[k] >= 0.8), None)
    out.append("")
    out.append(f"200명(승부 약 {200 * (1 - tie):.0f}명)으로 80% 이상 잡으려면 참 B 승률이 약 {first80:.2f} 이상이어야 한다 "
               "(0.01 간격으로 찾음)." if first80 else "0.80까지 80%를 넘지 못함")


    text = "\n".join(out)
    print(text)
    dst = Path(__file__).resolve().parent / "결과_나승빈_최종_합산.md"
    dst.write_text(text + "\n", encoding="utf-8")
    print(f"\n저장: {dst}")


if __name__ == "__main__":
    main()
