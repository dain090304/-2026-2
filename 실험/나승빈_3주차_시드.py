"""[3주차 · 나승빈] 공통 상품 비율 — 시드 반복 + 원인 대조 (멘토 스크립트 3주차_공통상품.py 보충)

왜 필요한가: server.py는 참여 ID를 secrets.token_hex(3)(매번 랜덤)로 만들고, 섞기 동전 시드를 그 ID에서 가져옵니다.
그래서 `simulate_live --n 200` → `3주차_공통상품.py`를 같은 시드로 다시 돌려도 표가 바뀝니다.
이 스크립트는 서버 코드는 그대로 두고, 이 프로세스 안에서만 ID를 시드에서 만들도록 바꿔 결과를 재현 가능하게 합니다.

    python 실험/나승빈_3주차_시드.py             # 표 1~4 → 실험/결과_나승빈_3주차_시드.md (약 2분)

  표 1: 기본(모델 시드 42, 시뮬레이션 시드 42) 칸별 공통 상품 비율 — 3주차_공통상품.py와 같은 계산
  표 2: 시뮬레이션 시드만 42~46 (모델 고정)        → 가상 학생·동전 때문에 흔들리는 정도
  표 3: 모델 학습 시드만 42~46 (시뮬레이션 시드 42) → 모델 학습 때문에 흔들리는 정도
  표 4: 원인 대조 — 같은 A·B 목록을 순서만 섞고 Team-Draft. 위쪽 몰림이 "두 모델이 공통 상품을 위에 둬서"인지,
        "섞는 방식 자체 때문"인지 떼어 봄
끝나면 실행 전에 백업해 둔 모델 파일과 시드 42 로그를 되살려 artifacts를 원래 상태로 돌려 둡니다(다시 학습하지 않음).
"""
import json
import random
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w3 import C, save, train  # noqa: E402
from experiment.interleaving import team_draft, win_rate_ci, winner  # noqa: E402

SEEDS = [C.SEED + k for k in range(5)]     # 42~46
N_USERS = 200
LOG = C.ART_DIR / "logs" / "sim_events.jsonl"
KEEP = C.ART_DIR / "logs" / "나승빈_3주차"   # 시드별 로그 보관 (팀원이 같은 로그로 확인할 수 있게)


def fixed_ids(seed):
    """secrets.token_hex(3) 대신: 시드에서 정해지는 서로 다른 6자리 16진수 ID"""
    r, used = random.Random(seed), set()

    def token_hex(_n=3):
        while True:
            t = f"{r.getrandbits(24):06x}"
            if t not in used and not t.isdigit():   # 숫자만으로 된 ID는 pandas가 숫자로 바꿀 수 있어 피함
                used.add(t)
                return t
    return token_hex


def simulate(sim_seed):
    import experiment.simulate_live as SL
    secrets.token_hex = fixed_ids(sim_seed)
    old, C.SEED = C.SEED, sim_seed
    argv, sys.argv = sys.argv, ["simulate_live", "--n", str(N_USERS)]
    try:
        SL.main()
    finally:
        C.SEED, sys.argv = old, argv
    return [json.loads(s) for s in open(LOG, encoding="utf-8") if s.strip()]


def analyze(lines):
    """3주차_공통상품.py와 같은 규칙 (전환 = click·like, 같은 사람·같은 상품은 한 번만)"""
    imp = [r for r in lines if r["event"] == "impression"]
    seen, cv = set(), []
    for r in lines:
        k = (r["anon_id"], r["item_id"])
        if r["event"] in ("click", "like") and k not in seen:
            seen.add(k)
            cv.append(r)
    by_pos = [np.mean([r["source"] == "both" for r in imp if r["position"] == p]) for p in range(1, C.K + 1)]
    users = sorted({r["anon_id"] for r in imp})
    out = {"by_pos": by_pos, "all": np.mean([r["source"] == "both" for r in imp]),
           "top6": np.mean(by_pos[:6]), "bot6": np.mean(by_pos[6:]),
           "conv_both": np.mean([r["source"] == "both" for r in cv]) if cv else float("nan")}
    per = {u: [] for u in users}
    for r in cv:
        per[r["anon_id"]].append(r)
    for name, key in (("ex", "source"), ("tm", "team")):
        res = [winner([r[key] for r in per[u]]) for u in users]
        a, b, t = res.count("A"), res.count("B"), res.count("tie")
        rate, lo, hi = win_rate_ci(b, a)
        out[name] = (a, b, t, rate, lo, hi)
    return out


def verdict(lo, hi, n):
    if n < 20:
        return "표본 부족"
    return "B 우세" if lo > 0.5 else "A 우세" if hi < 0.5 else "차이 없음"


def rule_cells(o, key):
    a, b, t, rate, lo, hi = o[key]
    return f"{a + b} | {rate:.3f} ({lo:.3f}~{hi:.3f}) | {verdict(lo, hi, a + b)}"


def seed_table(title, label, rows):
    out = ["", title, "",
           f"| {label} | 전체 공통 비율 | 위 6칸 | 아래 6칸 | 전환 중 공통 | 공통 제외: 승부 인원 | B 승률 (95% 구간) | 판정 "
           "| 넣은 쪽: 승부 인원 | B 승률 (95% 구간) | 판정 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, o in rows:
        out.append(f"| {s} | {o['all']:.1%} | {o['top6']:.1%} | {o['bot6']:.1%} | {o['conv_both']:.1%} "
                   f"| {rule_cells(o, 'ex')} | {rule_cells(o, 'tm')} |")
    allv = [o["all"] for _, o in rows]
    out.append(f"\n전체 공통 비율 평균 {np.mean(allv):.1%} (최소 {min(allv):.1%} ~ 최대 {max(allv):.1%})")
    return out


def control(lines, seed):
    """표 4: 학생이 고른 5개로 A·B 목록을 다시 만들고 (가) 그대로 / (나) 각 목록 순서만 무작위로 섞은 뒤 Team-Draft.
    두 경우 목록에 든 상품(공통 상품 수)은 같고, 바뀐 것은 목록 안의 순서 하나."""
    from ranking.live import LiveRecommender
    A, B = LiveRecommender("A"), LiveRecommender("B")
    picks = {}
    for r in lines:
        if r["event"] == "pick":
            picks.setdefault(r["anon_id"], []).append(r["item_id"])
    rng = np.random.default_rng(seed)
    res = {"orig": np.zeros(C.K), "shuf": np.zeros(C.K)}
    ranks, n_common = [], []
    for u in sorted(picks):
        a, b = A.recommend_from_items(picks[u]), B.recommend_from_items(picks[u])
        common = set(a) & set(b)
        n_common.append(len(common))
        ranks += [(a.index(i) + 1 + b.index(i) + 1) / 2 for i in common]
        for case, (la, lb) in (("orig", (a, b)), ("shuf", (list(rng.permutation(a)), list(rng.permutation(b))))):
            coin = np.random.default_rng(int(seed * 10007 + len(ranks)))
            for p, (iid, _team) in enumerate(team_draft(la, lb, C.K, coin)):
                res[case][p] += iid in common
    n = len(picks)
    return res["orig"] / n, res["shuf"] / n, np.mean(n_common), np.mean(ranks) if ranks else float("nan")


def main():
    KEEP.mkdir(parents=True, exist_ok=True)
    backup = {}
    for v in "AB":
        for name in (f"tt{v}_test.pt", f"recs_tt{v}_test.parquet", f"cands_tt{v}_test.parquet"):
            p = C.ART_DIR / name
            if p.exists():
                backup[p] = p.read_bytes()

    head = (f"고정 조건: 데이터 지문 {fingerprint()}, 가상 학생 {N_USERS}명, 모델 학습은 3주차 기본값(temp 0.05, epochs 5, "
            f"id-drop 0.5, --split test), 섞기 동전 = 참여 ID(시드에서 만듦), 부트스트랩 2000번")
    out = [head]

    # 표 1·2: 모델 시드 42 고정, 시뮬레이션 시드 42~46
    train("A", "test", seed=C.SEED)
    train("B", "test", seed=C.SEED)
    sim_rows, base_lines = [], None
    for s in SEEDS:
        lines = simulate(s)
        shutil.copy(LOG, KEEP / f"sim_events_model42_sim{s}.jsonl")
        if s == C.SEED:
            base_lines = lines
        sim_rows.append((s, analyze(lines)))
    base = sim_rows[0][1]
    out += ["", "### 표 1. 칸별 공통 상품 비율 (모델 시드 42, 시뮬레이션 시드 42)", "",
            "| 칸 | " + " | ".join(str(p) for p in range(1, C.K + 1)) + " |", "|---|" + "---|" * C.K,
            "| 공통 비율 | " + " | ".join(f"{x:.0%}" for x in base["by_pos"]) + " |"]
    out += seed_table("### 표 2. 시뮬레이션 시드만 바꿈 (모델 시드 42 고정)", "시뮬 시드", sim_rows)

    # 표 4는 모델 시드 42일 때 해야 하므로 여기서
    orig, shuf, n_common, mean_rank = control(base_lines, C.SEED)

    # 표 3: 모델 시드 42~46, 시뮬레이션 시드 42
    model_rows = [(C.SEED, base)]
    for s in SEEDS[1:]:
        train("A", "test", seed=s)
        train("B", "test", seed=s)
        lines = simulate(C.SEED)
        shutil.copy(LOG, KEEP / f"sim_events_model{s}_sim42.jsonl")
        model_rows.append((s, analyze(lines)))
    out += seed_table("### 표 3. 모델 학습 시드만 바꿈 (시뮬레이션 시드 42 고정)", "모델 시드", model_rows)

    out += ["", "### 표 4. 원인 대조: 목록 순서를 섞으면 위쪽 몰림이 사라지나 (모델 시드 42, 학생 200명의 고른 상품)", "",
            f"한 사람당 A·B 목록(각 12개)의 공통 상품 평균 {n_common:.1f}개, 공통 상품의 두 목록 평균 순위 {mean_rank:.1f}위 "
            f"(무작위라면 6.5위)", "",
            "| 경우 | " + " | ".join(str(p) for p in range(1, C.K + 1)) + " | 위 6칸 | 아래 6칸 |", "|---|" + "---|" * (C.K + 2)]
    for name, v in (("(가) 모델 순서 그대로", orig), ("(나) 목록 안 순서만 무작위", shuf)):
        out.append(f"| {name} | " + " | ".join(f"{x:.0%}" for x in v) + f" | {v[:6].mean():.1%} | {v[6:].mean():.1%} |")

    # 원래 상태로 되돌림 (백업해 둔 시드 42 모델 파일, 시드 42 로그)
    for p, b in backup.items():
        p.write_bytes(b)
    shutil.copy(KEEP / "sim_events_model42_sim42.jsonl", LOG)
    save("결과_나승빈_3주차_시드.md", "\n".join(out))


def fingerprint():
    try:
        m = json.loads((C.PROC_DIR / "split_meta.json").read_text(encoding="utf-8"))
        return f"{m['version']}-{m['fingerprint']}"
    except Exception:
        return "(지문은 python -m common.split 출력 참고)"


if __name__ == "__main__":
    main()
