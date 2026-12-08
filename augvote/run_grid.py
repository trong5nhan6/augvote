"""Run the experiment grid with several eval processes sharing one GPU, and push results to Drive.

    python -m augvote.run_grid --data-root /content/data --out /content/results \
        --datasets deepglobe isic chest fss1000 suim --backbones dinov3_vitb16 \
        --shots 1 5 --seeds 0 1 2 --parallel 3 --drive-folder <FOLDER_ID>

Why parallel: one episode is ~10 small images, far too little work to fill an A100/H100. Running
2-4 independent jobs at once keeps the GPU busy while the other jobs decode images on the CPU.
Finished jobs (jsonl already holds --episodes lines) are skipped, so the grid can be resumed.
"""
from __future__ import annotations

import argparse
import itertools
import os
import shlex
import subprocess
import sys
import time


def n_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--backbones", nargs="+", default=["dinov3_vitb16"])
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--parallel", type=int, default=3, help="concurrent eval processes on the GPU")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader workers per process (0 = cpu_count // parallel)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", default="", help="extra flags passed to augvote.eval")
    ap.add_argument("--drive-folder", default=None, help="Google Drive folder ID to sync results to")
    ap.add_argument("--drive-subdir", default="results")
    args = ap.parse_args()

    workers = args.workers or max(1, (os.cpu_count() or 2) // args.parallel)
    jobs = []
    # largest backbone first so the slowest jobs start early
    for bb, ds, k, s in itertools.product(args.backbones, args.datasets, args.shots, args.seeds):
        if not os.path.isdir(os.path.join(args.data_root, ds)):
            print(f"skip {ds}: not in {args.data_root}")
            continue
        stem = f"{k}shot_seed{s}" + (f"_{args.tag}" if args.tag else "")
        if n_lines(os.path.join(args.out, ds, bb, stem + ".jsonl")) >= args.episodes:
            continue
        cmd = [sys.executable, "-m", "augvote.eval", "--data-root", args.data_root, "--dataset", ds,
               "--backbone", bb, "--shots", str(k), "--seed", str(s), "--episodes", str(args.episodes),
               "--out", args.out, "--workers", str(workers)]
        if args.tag:
            cmd += ["--tag", args.tag]
        cmd += shlex.split(args.extra)
        jobs.append((f"{ds}/{bb}/{stem}", cmd))
    print(f"{len(jobs)} jobs to run, {args.parallel} at a time, {workers} loader workers each")

    svc = None
    if args.drive_folder:
        from . import gdrive
        svc = gdrive.service()

    def push():
        if svc is not None:
            from . import gdrive
            try:
                n = gdrive.sync_up(svc, args.out, args.drive_folder, args.drive_subdir)
                print(f"  drive: {n} files uploaded")
            except Exception as e:  # never kill the grid because of a sync hiccup
                print(f"  drive sync failed ({e}); will retry after the next job")

    os.makedirs(os.path.join(args.out, "_logs"), exist_ok=True)
    running, t0, finished = [], time.time(), 0
    queue = list(jobs)
    while queue or running:
        while queue and len(running) < args.parallel:
            name, cmd = queue.pop(0)
            log = open(os.path.join(args.out, "_logs", name.replace("/", "__") + ".log"), "w")
            running.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"[start] {name}")
        time.sleep(5)
        for item in list(running):
            name, proc, log = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            finished += 1
            status = "ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}, see _logs)"
            print(f"[{finished}/{len(jobs)}] {name}: {status}  elapsed {(time.time() - t0) / 60:.1f} min")
            push()
    if svc is not None:
        subprocess.run([sys.executable, "-m", "augvote.analysis", args.out, "--md",
                        os.path.join(args.out, "report.md")], check=False)
        push()
    print(f"grid done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
