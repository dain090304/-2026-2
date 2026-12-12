"""[전환 분석 · 6팀] 가상 학생으로 실사용 테스트 리허설 — 진짜 200명 전에 화면·로그·분석이 끝까지 도는지 확인

    python -m experiment.simulate_live --n 200
    python -m experiment.simulate_live --n 200 --seed 42   # 4주차: 같은 명령이면 같은 결과 (리허설 재현용)
    python -m experiment.analyze_live --log artifacts/logs/sim_events.jsonl

가상 학생은 좋아하는 색 2가지를 갖고, 그 색 상품을 위주로 5개를 고른 뒤
추천 중 같은 색 상품을 높은 확률로 클릭합니다. (결과 수치는 리허설용이며 실제 결론이 아님)
"""
import argparse
import random
import secrets
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def colour(text: str) -> str:
    """상품 설명에서 색 단어를 꺼냄 (H&M·가짜 데이터 모두 colour가 text에 포함됨)."""
    parts = [p.strip() for p in str(text).split(".")]
    return parts[2].lower() if len(parts) > 2 else ""


def fixed_ids(seed):
    """[4주차 · 나승빈] secrets.token_hex(3) 대신: 시드에서 정해지는 서로 다른 6자리 16진수 ID (3주차 보충 스크립트와 같은 규칙)"""
    r, used = random.Random(seed), set()

    def token_hex(_n=3):
        while True:
            t = f"{r.getrandbits(24):06x}"
            if t not in used and not t.isdigit():   # 숫자만으로 된 ID는 pandas가 숫자로 바꿀 수 있어 피함
                used.add(t)
                return t
    return token_hex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None,
                    help="리허설 재현용: 주면 참여 ID와 가상 학생을 이 시드로 만듦 (안 주면 지금처럼 참여 ID 무작위)")
    a = ap.parse_args()
    if a.seed is not None:
        secrets.token_hex = fixed_ids(a.seed)   # 이 실행 안에서만 바꿈. server.py와 실제 시연 서버는 그대로 무작위 ID
    seed = C.SEED if a.seed is None else a.seed
    import experiment.server as S
    S.LOG_PATH = C.ART_DIR / "logs" / "sim_events.jsonl"
    if S.LOG_PATH.exists():
        S.LOG_PATH.unlink()
    from fastapi.testclient import TestClient

    rng = np.random.default_rng(seed)
    with TestClient(S.app) as cl:
        items = S.STATE["items"]
        ob = [it["item_id"] for it in cl.get("/api/onboarding").json()["items"]]
        ob_col = {i: colour(items.loc[i, "text"]) for i in ob}
        palette = sorted(set(ob_col.values()))
        for _ in range(a.n):
            likes = set(rng.choice(palette, 2, replace=False))
            pref = [i for i in ob if ob_col[i] in likes]
            other = [i for i in ob if ob_col[i] not in likes]
            picks = list(rng.choice(pref, min(4, len(pref)), replace=False)) if pref else []
            picks += list(rng.choice(other, 5 - len(picks), replace=False))
            anon = cl.post("/api/session").json()["anon_id"]
            recs = cl.post("/api/recommend", json={"anon_id": anon, "picks": picks}).json()["items"]
            for r in recs:
                p = 0.5 if colour(r["text"]) in likes else 0.05
                if rng.random() < p:
                    cl.post("/api/event", json={"anon_id": anon, "item_id": r["item_id"], "event": "click"})
                    if rng.random() < 0.4:
                        cl.post("/api/event", json={"anon_id": anon, "item_id": r["item_id"], "event": "like"})
    print(f"가상 학생 {a.n}명 완료 → {S.LOG_PATH}")


if __name__ == "__main__":
    main()
