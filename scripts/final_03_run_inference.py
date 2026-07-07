#!/usr/bin/env python3
"""
final_03_run_inference.py

Batch driver: loops over all spec_npz files in --specdir (or rows of a mock
catalog) and calls final_03_fit_single_spec.py as a subprocess. Tracks
progress, ETA, and a per-target skip behavior based on ingestion_hash.

CAMPFIRE usage
--------------
  python final_03_run_inference.py \
      --specdir  Data/runs/campfire_20260520/spec_npz \
      --cfg      cfg/cfg_campfire_bayes.yml \
      --igm_lut  Data/runs/campfire_20260520/igm_lut \
      --out_root Data/runs/campfire_20260520 \
      --fit_script final_03_fit_single_spec.py

Mock usage (--mock_catalog instead of --specdir)
------------------------------------------------
  python final_03_run_inference.py \
      --mock_catalog Data/runs/paramrec_XXX/mock_catalogs/paramrec_mock_catalog.parquet \
      --cfg      cfg/cfg_paramrec_bayes.yml \
      --igm_lut  Data/runs/paramrec_XXX/igm_lut \
      --out_root Data/runs/paramrec_XXX \
      --fit_script final_03_fit_single_spec.py

Skip logic
----------
Default: always re-run. With --skip_if_hash_matches, skip a job if the
existing summary.json's ingestion_hash equals the current spec_npz's
ingestion_hash (only meaningful for CAMPFIRE since mocks may not store this).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.resolve()))
import final_utils as fu


def fmt_dt(sec):
    sec = float(sec)
    if not np.isfinite(sec) or sec < 0:
        return "?"
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    if h: return f"{h}h{m:02d}m{s:02d}s"
    if m: return f"{m}m{s:02d}s"
    return f"{s}s"


def list_spec_paths(specdir, mock_catalog):
    """Return list of (target_or_combo_tag, subdir, spec_path) tuples."""
    if mock_catalog is not None:
        cat = (pd.read_parquet(mock_catalog)
               if str(mock_catalog).endswith(".parquet")
               else pd.read_csv(mock_catalog))
        out = []
        for _, row in cat.iterrows():
            combo = str(row["combo_tag"])
            spec_no = int(row["spec_no"])
            sp = str(row["spec_path"])
            out.append((f"{combo}_spec{spec_no:04d}", f"{combo}/spec_{spec_no:04d}", sp))
        return out

    if specdir is None:
        raise ValueError("Must provide either --specdir or --mock_catalog")
    out = []
    for p in sorted(Path(specdir).glob("*.npz")):
        tid = p.stem
        out.append((tid, tid, str(p)))
    return out


def existing_hash(outdir):
    p = Path(outdir) / "run_info.json"
    if not p.exists():
        return None
    try:
        info = json.loads(p.read_text())
        return str(info.get("ingestion_hash", "")) or None
    except Exception:
        return None


def current_hash(spec_path):
    try:
        _, _, _, meta = fu.load_spectrum(spec_path)
        h = str(meta.get("ingestion_hash", ""))
        return h or None
    except Exception:
        return None


def run_one(python_exec, fit_script, spec_path, cfg, outdir, igm_lut, logdir, tag):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    Path(logdir).mkdir(parents=True, exist_ok=True)
    cmd = [python_exec, fit_script, "--spec", str(spec_path),
           "--cfg", str(cfg), "--outdir", str(outdir)]
    if igm_lut:
        cmd += ["--igm_lut", str(igm_lut)]

    stdout = Path(logdir) / f"{tag}.stdout.log"
    stderr = Path(logdir) / f"{tag}.stderr.log"
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    stdout.write_text(proc.stdout or "")
    stderr.write_text(proc.stderr or "")
    return proc.returncode, dt, " ".join(cmd)


def load_summary(outdir):
    sp = Path(outdir) / "summary.json"
    if not sp.exists():
        return {}
    try:
        return json.loads(sp.read_text())
    except Exception:
        return {}


def load_run_info(outdir):
    rp = Path(outdir) / "run_info.json"
    if not rp.exists():
        return {}
    try:
        return json.loads(rp.read_text())
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specdir", default=None)
    ap.add_argument("--mock_catalog", default=None)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--igm_lut", default=None)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--fit_script", default="final_03_fit_single_spec.py")
    ap.add_argument("--python_exec", default=sys.executable)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--print_every", type=int, default=5)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--skip_if_hash_matches", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    inf_root = out_root / "inference"
    tab_root = out_root / "tables"
    log_root = out_root / "logs"
    for d in (inf_root, tab_root, log_root):
        d.mkdir(parents=True, exist_ok=True)

    jobs_all = list_spec_paths(args.specdir, args.mock_catalog)
    if args.start is not None or args.stop is not None:
        i0 = 0 if args.start is None else int(args.start)
        i1 = len(jobs_all) if args.stop is None else int(args.stop)
        jobs_all = jobs_all[i0:i1]

    n_total = len(jobs_all)
    print(f"[INFO] {n_total} spectra; nproc={args.nproc}; skip_if_hash_matches={args.skip_if_hash_matches}")

    # Build job list, skipping where requested
    jobs = []
    for tag, subdir, spec_path in jobs_all:
        outdir = inf_root / subdir
        if args.skip_if_hash_matches:
            eh = existing_hash(outdir)
            ch = current_hash(spec_path)
            if eh is not None and ch is not None and eh == ch:
                jobs.append({"tag": tag, "subdir": subdir, "spec_path": spec_path,
                             "outdir": outdir, "status": "skipped_hash"})
                continue
        jobs.append({"tag": tag, "subdir": subdir, "spec_path": spec_path,
                     "outdir": outdir, "status": "queued"})

    n_to_run = sum(j["status"] == "queued" for j in jobs)
    n_skip = sum(j["status"] == "skipped_hash" for j in jobs)
    print(f"[INFO] queued={n_to_run}  skipped_hash={n_skip}")

    results = []
    t_all = time.time()
    n_done = 0
    n_ok = 0
    n_fail = 0

    def _runner(job):
        if job["status"] == "skipped_hash":
            return job, 0, 0.0, "(skipped - hash match)"
        rc, dt, cmd = run_one(
            python_exec=args.python_exec,
            fit_script=args.fit_script,
            spec_path=job["spec_path"],
            cfg=args.cfg,
            outdir=job["outdir"],
            igm_lut=args.igm_lut,
            logdir=log_root,
            tag=job["tag"],
        )
        return job, rc, dt, cmd

    with ThreadPoolExecutor(max_workers=int(args.nproc)) as ex:
        futs = [ex.submit(_runner, j) for j in jobs]
        for fut in as_completed(futs):
            job, rc, dt, cmd = fut.result()
            n_done += 1
            row = {"tag": job["tag"], "subdir": job["subdir"], "spec_path": job["spec_path"],
                   "outdir": str(job["outdir"]), "returncode": int(rc),
                   "runtime_sec": float(dt), "cmd": cmd}
            if job["status"] == "skipped_hash":
                row["status"] = "skipped_hash"
            elif rc == 0:
                row["status"] = "ok"
                n_ok += 1
            else:
                row["status"] = "failed"
                n_fail += 1

            info = load_run_info(job["outdir"])
            for k in ("acceptance_fraction", "n_samples", "Muv", "R_obs", "z", "ingestion_hash"):
                if k in info:
                    row[f"info_{k}"] = info[k]
            summ = load_summary(job["outdir"])
            for pname in ("EW", "DV", "logRbub", "logNHI", "fcov"):
                if pname in summ:
                    for q in ("p16", "p50", "p84"):
                        row[f"{pname}_{q}"] = summ[pname][q]
            if "R_bub_cMpc" in summ:
                for q in ("p16", "p50", "p84"):
                    row[f"R_bub_cMpc_{q}"] = summ["R_bub_cMpc"][q]
            results.append(row)

            elapsed = time.time() - t_all
            rate = elapsed / max(n_done, 1)
            eta = rate * (n_total - n_done)
            if n_done % int(args.print_every) == 0 or n_done == n_total or row["status"] == "failed":
                print(f"[{n_done:4d}/{n_total}] {row['status']:12s} tag={row['tag']:30s} | "
                      f"ok={n_ok} fail={n_fail} skip={n_skip} | elapsed={fmt_dt(elapsed)} eta={fmt_dt(eta)}")
                pd.DataFrame(results).to_csv(tab_root / "progress.csv", index=False)

    df = pd.DataFrame(results)
    df.to_csv(tab_root / "master.csv", index=False)
    try:
        df.to_parquet(tab_root / "master.parquet", index=False)
    except Exception:
        pass
    print(f"\n[DONE] total={n_total}  ok={n_ok}  fail={n_fail}  skip={n_skip}  elapsed={fmt_dt(time.time()-t_all)}")
    print(f"[OK] wrote {tab_root / 'master.csv'}")


if __name__ == "__main__":
    main()
