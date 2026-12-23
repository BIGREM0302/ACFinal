"""Local reports only. Does not connect to the drone, camera or network."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"sim_results"


def write(path, rows):
    if not rows:
        raise SystemExit("No matching runs. Check session ID and input directory.")
    OUT.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(path)


def bench_rows():
    for name in ("batch_results","batch_stress","batch_transfer","demo_vision_results"):
        path = OUT/f"round4_{name}.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path.name}. Run all four bench commands in README.")
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for code in sorted(set(r["code"] for r in rows)):
            group = [r for r in rows if r["code"]==code]
            done = [r for r in group if r["phase"]=="LAND"]
            def average(key, absolute=False):
                values = [float(r[key]) for r in done if r[key] and math.isfinite(float(r[key]))]
                if values:
                    return round(mean(abs(x) if absolute else x for x in values), 2)
            def passed(r):
                return r["observed_B"]==r["observed_C"]=="True" and float(r["guard_gap_cm"])>0
            yield dict(suite=name,code=code,n=len(group),land=len(done),
                       both_boxes_clear=sum(map(passed,done)),
                       whole_deck=sum(r["whole_deck"]=="True" for r in done),
                       both_clear_and_on=sum(passed(r) and r["whole_deck"]=="True" for r in done),
                       align_timeout=sum(r["timeout"]=="True" for r in done),
                       mean_abs_depth_cm=average("depth_err_cm",True),
                       mean_abs_x_cm=average("dx_cm",True),
                       mean_touch_s=average("est_touch_s"),mean_red_est_cm=average("rmse_est_cm"),
                       min_gap_cm=round(min(float(r["guard_gap_cm"]) for r in group),2))


def drift(samples, start, end):
    """Effective velocity residual, NOT an independent measurement of distance."""
    if start is None or end is None or end-start<.35:
        return None
    def depth(t):
        w = [float(r["ema"]) for s,r in samples if t-.18<s<t+.02 and r["ema"] and r["valid"]=="1"]
        if len(w)>=3:
            ref = next((float(r["deck_ref_px"]) for _,r in samples if r.get("deck_ref_px")),0.)
            if ref and min(w)>0:
                return 365*(ref*55.55/55.65/median(w)-1)
    a,b = depth(start),depth(end)
    cmd = [float(r["rc_b"]) for s,r in samples if start-.7<=s<end-.7]
    if a is not None and b is not None and cmd:
        return round((b-a)/(end-start)-mean(cmd),2)


def session_rows(folder, session):
    for path in sorted(folder.iterdir()):
        config = path/"config.yaml"
        if not config.exists():
            continue
        cfg = yaml.safe_load(config.read_text(encoding="utf8"))
        if str(cfg["project"].get("session_id"))!=session:
            continue
        file = path/"summary.json"
        result = json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
        e = result.get("events",{})
        g, a, l = (e.get(k) for k in ("GUIDE","ALIGN","LAND"))
        samples = []
        if (path/"data.csv").exists():
            with (path/"data.csv").open(encoding="utf8") as f:
                samples = [(float(r["race_s"]),r) for r in csv.DictReader(f) if r.get("race_s")]
        mid = next((t for t,r in samples if g is not None and a is not None and g<t<a
                    and r.get("z") and float(r["z"])>-178 and r["valid"]=="1"),None)
        def duration(cond):
            return round(sum(tb-ta for (ta,r),(tb,_) in zip(samples,samples[1:])
                             if 0<tb-ta<.15 and r["phase"] in ("GUIDE","ALIGN") and cond(r)),3)
        note = path/"outcome.txt"
        yield dict(run=path.name,mode=result.get("mode",path.name.split("_")[-1]),
                   code=cfg["project"].get("trial"),reason=result.get("reason","no_summary"),
                   red_est_cm=result.get("red_rmse_est_cm"),unknown_s=result.get("red_unknown_s"),
                   guide_start_s=g,align_s=a,land_s=l,flag_s=result.get("flag_key_s"),
                   timeout=e.get("alignment_timeout"),gap_est_cm=result.get("min_guard_gap_est_cm"),
                   back14_s=duration(lambda r: float(r["rc_b"])<=-14),
                   missing_s=duration(lambda r: not r.get("span") or r["valid"]!="1"),
                   drift_upper=drift(samples,g,mid),drift_lower=drift(samples,mid,a),drift_align=drift(samples,a,l),
                   sim_whole_deck=result.get("whole_deck_est"),
                   observed=note.read_text(encoding="utf-8-sig").strip() if note.exists() else "unknown")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--bench",action="store_true")
    group.add_argument("--session")
    p.add_argument("--logs",type=Path,default=ROOT/"logs")
    args = p.parse_args()
    if args.bench:
        write(OUT/"summary.csv",list(bench_rows()))
    else:
        if not args.session.replace("_","").isdecimal():
            p.error("Use a session ID like 20261224_034320")
        write(OUT/f"{args.session}.csv",list(session_rows(args.logs,args.session)))
