"""6팀 ③ 클릭 확률에 따른 무승부 비율 실험.

프로젝트 최상위 폴더에서 실행:
    python 실험/6팀3_무승부비율.py

결과는 화면에 Markdown 표로 출력되고
artifacts/6팀3_무승부비율.csv에도 저장된다.
"""
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR))

import config as C  # noqa: E402
from experiment.interleaving import team_draft  # noqa: E402
from sim_common import constant_click, simulate  # noqa: E402


P_VALUES = (0.05, 0.10, 0.20, 0.40)
N_USERS = 2_000
OUTPUT = C.ART_DIR / "6팀3_무승부비율.csv"


def run_experiment():
    rows = []
    for p in P_VALUES:
        result = simulate(
            team_draft,
            n_users=N_USERS,
            click_prob=constant_click(p),
            seed=C.SEED,
        )
        rows.append(
            {
                "p": p,
                "clicks_per_user": result["clicks_per_user"],
                "tie_rate": result["tie_rate"],
                "decisive_out_of_200": round(200 * (1 - result["tie_rate"])),
                "A": result["A"],
                "B": result["B"],
                "tie": result["tie"],
            }
        )
    return rows


def save_csv(rows):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    print(f"사용자 수={N_USERS}, seed={C.SEED}")
    print("| p | 1인당 평균 클릭 | 무승부 비율 | 200명 중 예상 승부 인원 |")
    print("|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['p']:.2f} | {row['clicks_per_user']:.3f} | "
            f"{row['tie_rate']:.3f} | {row['decisive_out_of_200']}명 |"
        )
    print(f"\nCSV 저장: {OUTPUT}")


if __name__ == "__main__":
    experiment_rows = run_experiment()
    save_csv(experiment_rows)
    print_table(experiment_rows)
