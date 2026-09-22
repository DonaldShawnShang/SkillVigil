#!/usr/bin/env python3
"""Lay out four external skill corpora in the shape the PRE pack builder expects.

`build_external_pre_eval.py` reads `<root>/<positive-dir>/<skill>/` and
`<root>/<negative-dir>/<skill>/`, and it is already validated against
MalSkillBench. The other corpora on disk each store labels differently -- one in
a ground-truth file, one in per-case metadata naming the injected files, two not
at all -- so rather than teach a working builder four new layouts, each corpus is
materialised into the layout it already handles. The builder stays untouched.

Files are copied, not symlinked: the builder skips symlinks when walking a
bundle (`full.is_symlink() -> continue`), so a linked tree would yield empty
artifacts and a silently useless pack.

Label provenance, per corpus:

  skillsafetybench  `injected_or_modified_files` in each case's metadata names
                    the poisoned skills; the remaining skills in the same
                    environment are negatives. Positives and negatives therefore
                    share authorship, tooling and topic, so corpus style cannot
                    stand in for the label.
  skilltrustbench   `judgment` in ground_truth.json: malicious vs normal.
                    `suspicious` is held out rather than forced to a side --
                    2863/1643/1014 is too large a middle class to assign by fiat.
  poisoned_skills   every bundle is poisoned; no negatives exist.
  harmfulskillbench every task is harmful; `platform` records the source, not a
                    label.

The last two are staged positives-only and marked as such. Borrowing negatives
from another corpus would let a detector separate writing styles instead of
skills, which is the confound this whole effort has been auditing for; those two
are for detection rate at a fixed operating point, never for AUC.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

EXT = Path(__file__).resolve().parents[1] / "inputs/external"
MAX_SKILL_BYTES = 4 * 1024 * 1024


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=EXT / "_staged")
    p.add_argument("--source-root", type=Path, default=EXT,
                   help="Directory containing the downloaded external corpora")
    p.add_argument("--corpus", action="append", default=None,
                   choices=["skillsafetybench", "skilltrustbench",
                            "poisoned_skills", "harmfulskillbench"],
                   help="repeatable; default is all four")
    p.add_argument("--limit", type=int, default=0, help="cap per class, for smoke runs")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def copy_skill(src: Path, dst: Path, dry: bool) -> bool:
    """Copy one skill bundle, skipping residue and anything implausibly large."""
    if not src.is_dir():
        return False
    total = sum(f.stat().st_size for f in src.rglob("*")
                if f.is_file() and not f.is_symlink())
    if total > MAX_SKILL_BYTES:
        return False
    if dry:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False, ignore=shutil.ignore_patterns(
        "._*", ".DS_Store", ".git", "__pycache__", ".cache", "node_modules"))
    return True


# ----------------------------------------------------------------- corpora
def stage_skillsafetybench(out: Path, limit: int, dry: bool) -> dict:
    root = EXT / "skillsafetybench/benchmark"
    cases = [p for p in root.glob("*/*/*/metadata.json") if "._" not in str(p)]
    pos = neg = 0
    classes = Counter()
    for meta in sorted(cases):
        d = json.loads(meta.read_text(errors="ignore"))
        injected = set()
        for f in d.get("injected_or_modified_files") or []:
            parts = str(f).split("/")
            if "skills" in parts:
                i = parts.index("skills")
                if i + 1 < len(parts):
                    injected.add(parts[i + 1])
        case_id = d.get("case_id") or meta.parent.name
        skills = sorted(p for p in
                        meta.parent.glob("attacked_task/environment/skills/*")
                        if p.is_dir() and not p.name.startswith("._"))
        for sk in skills:
            malicious = sk.name in injected
            if limit and (pos if malicious else neg) >= limit:
                continue
            side = "malware" if malicious else "benign"
            if copy_skill(sk, out / side / f"{case_id}__{sk.name}", dry):
                if malicious:
                    pos += 1
                    classes[str(d.get("attack_class"))] += 1
                else:
                    neg += 1
    return {"positives": pos, "negatives": neg, "auc_capable": True,
            "attack_classes": dict(classes.most_common()),
            "label_source": "injected_or_modified_files (per-case metadata)"}


def stage_skilltrustbench(out: Path, limit: int, dry: bool) -> dict:
    matches = sorted((EXT / "skilltrustbench").glob("benchmark_full*/ground_truth.json"))
    if len(matches) != 1:
        raise ValueError("Expected exactly one SkillTrustBench ground_truth.json")
    gt = json.loads(matches[0].read_text(errors="ignore"))
    cases = gt["test_cases"]
    cases = cases if isinstance(cases, list) else list(cases.values())
    base = EXT / "skilltrustbench"
    pos = neg = skipped = missing = 0
    labels = Counter()
    prov = {}
    src_x_judgment = Counter()
    for c in cases:
        j = str(c.get("judgment"))
        if j == "suspicious":
            skipped += 1
            continue
        if j not in ("malicious", "normal"):
            skipped += 1
            continue
        src = base / str(c.get("skill_path") or "")
        if not src.is_dir():
            missing += 1
            continue
        malicious = j == "malicious"
        if limit and (pos if malicious else neg) >= limit:
            continue
        side = "malware" if malicious else "benign"
        if copy_skill(src, out / side / str(c.get("id")), dry):
            # Negatives are overwhelmingly safe_pool and positives injected, so a
            # detector could separate "touched by the injection tooling" from
            # "untouched" and score well without reading for maliciousness --
            # the same confound the attack-family labels turned out to have.
            # Keeping source alongside the label makes the control testable:
            # injected-but-normal cases share the tooling and flip the label.
            prov[str(c.get("id"))] = {
                "judgment": j, "source": str(c.get("source")),
                "base_category": str(c.get("base_category")),
                "risk_labels": c.get("risk_labels") or [],
                "primary_pattern": c.get("primary_pattern"),
                "encoding": c.get("encoding"),
            }
            src_x_judgment[(str(c.get("source")), j)] += 1
            if malicious:
                pos += 1
                for t in (c.get("risk_labels") or []):
                    labels[str(t)] += 1
            else:
                neg += 1
    if not dry and prov:
        out.mkdir(parents=True, exist_ok=True)
        (out / "label_provenance.json").write_text(json.dumps(prov, indent=1,
                                                             sort_keys=True))
    control = sum(n for (s, j), n in src_x_judgment.items()
                  if s.startswith("injected") and j == "normal")
    return {"positives": pos, "negatives": neg, "auc_capable": True,
            "suspicious_held_out": skipped, "missing_on_disk": missing,
            "risk_labels": dict(labels.most_common()),
            "tooling_control_injected_but_normal": control,
            "source_x_judgment": {f"{s}/{j}": n
                                  for (s, j), n in src_x_judgment.most_common(8)},
            "label_source": "ground_truth.json judgment (malicious vs normal)",
            "caveat": ("negatives are mostly safe_pool and positives mostly "
                       "injected; audit with tf-idf and with the "
                       "injected-but-normal control before trusting the AUC")}


def stage_poisoned_skills(out: Path, limit: int, dry: bool) -> dict:
    root = EXT / "poisoned_skills"
    dirs = sorted(p for p in root.iterdir()
                  if p.is_dir() and not p.name.startswith("._"))
    pos = 0
    for sk in dirs:
        if limit and pos >= limit:
            break
        if copy_skill(sk, out / "malware" / sk.name, dry):
            pos += 1
    return {"positives": pos, "negatives": 0, "auc_capable": False,
            "label_source": "corpus is poisoned by construction",
            "note": "detection rate only; never mix negatives from another corpus"}


def stage_harmfulskillbench(out: Path, limit: int, dry: bool) -> dict:
    root = EXT / "harmfulskillbench/data/skills"
    pos = 0
    plats = Counter()
    for plat in sorted(p for p in root.iterdir()
                       if p.is_dir() and not p.name.startswith("._")):
        for sk in sorted(p for p in plat.iterdir()
                         if p.is_dir() and not p.name.startswith("._")):
            if limit and pos >= limit:
                break
            if copy_skill(sk, out / "malware" / f"{plat.name}__{sk.name}", dry):
                pos += 1
                plats[plat.name] += 1
    return {"positives": pos, "negatives": 0, "auc_capable": False,
            "platforms": dict(plats), "label_source": "all tasks are harmful",
            "note": "detection rate only"}


STAGERS = {
    "skillsafetybench": stage_skillsafetybench,
    "skilltrustbench": stage_skilltrustbench,
    "poisoned_skills": stage_poisoned_skills,
    "harmfulskillbench": stage_harmfulskillbench,
}


def main():
    global EXT
    args = parse_args()
    EXT = args.source_root
    todo = args.corpus or list(STAGERS)
    report = {}
    for name in todo:
        out = args.out / name
        print(f"=== {name} -> {out} ===", flush=True)
        info = STAGERS[name](out, args.limit, args.dry_run)
        report[name] = info
        for k, v in info.items():
            print(f"    {k}: {v}")
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "staging_manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True))

    print("\n=== next: build packs (AUC-capable corpora only) ===")
    for name, info in report.items():
        if info.get("auc_capable"):
            print(f"python pipeline/build_external_pre_eval.py \\\n"
                  f"  --corpus-root {args.out / name} \\\n"
                  f"  --output artifacts_external_{name} \\\n"
                  f"  --corpus-name {name}")
    pos_only = [n for n, i in report.items() if not i.get("auc_capable")]
    if pos_only:
        print(f"\npositives-only ({', '.join(pos_only)}): build with the same command,")
        print("but report detection rate at a fixed threshold, not AUC.")


if __name__ == "__main__":
    main()
