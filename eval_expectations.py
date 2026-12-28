"""Compare a generated plan.json against human-labeled duplicate expectations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _base_key(name: str) -> str:
    m = re.match(r"(\d{8}_\d{6})", name)
    return m.group(1) if m else Path(name).stem


def _parse_expected_labels(exp_dir: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for p in sorted(exp_dir.iterdir()):
        if not p.is_file():
            continue
        key = _base_key(p.name)
        lower = p.name.lower()
        if "delete" in lower or "duplicate" in lower:
            labels[key] = "delete"
        elif "keep" in lower:
            labels[key] = "keep"
        else:
            labels[key] = "review"
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate plan.json groups against labeled expectations.")
    parser.add_argument("--plan", required=True, help="Path to plan.json")
    parser.add_argument("--expectations", required=True, help="Path to labeled expectations folder")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    exp_labels = _parse_expected_labels(Path(args.expectations))

    print(f"Groups in plan: {len(plan.get('groups', []))}")
    print(f"Flagged unique: {len(plan.get('flagged_unique', []))}")
    print()

    for grp in plan.get("groups", []):
        items = grp["photos"]
        names = [f"{Path(i['path']).name}({i.get('review_label','?')})" for i in items]
        keeper = next((i for i in items if i.get("is_keeper")), None)
        keeper_key = _base_key(Path(keeper["path"]).name) if keeper else ""
        keeper_exp = exp_labels.get(keeper_key, "?")
        print(
            f"{grp['group_id']} | avg_scene={grp['avg_scene_sim']:.3f} | max_face={grp['max_face_sim']} | "
            f"keeper_expected={keeper_exp} | {names}"
        )

    flagged = plan.get("flagged_unique", [])
    if flagged:
        print("\nFlagged unique photos (review only, not moved):")
        for item in flagged:
            name = Path(item["path"]).name
            exp = exp_labels.get(_base_key(name), "?")
            print(f"  {name} [expected={exp}] badges={item.get('badges', [])}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
