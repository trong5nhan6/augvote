"""Run the experiment grid with several eval processes sharing one GPU.

    python -m augvote.run_grid --data-root /content/data --out /content/results \
        --datasets deepglobe isic chest fss1000 suim --backbones dinov3_vitb16 \
        --shots 1 5 --seeds 0 1 2 --parallel 3

Why parallel: one episode is ~10 small images, far too little work to fill a GPU. Running
several independent jobs at once keeps the GPU busy while the other jobs decode images.

Several machines (e.g. Colab notebooks on different Google accounts) can run the same command
on the same shared --out folder (a mounted Google Drive folder) and split the work:
  * a finished job (its jsonl holds --episodes lines) is skipped;
  * a job being run elsewhere is skipped: the runner writes <out>/_locks/<job>.lock and refreshes
    it every --beat seconds; a lock older than --lock-ttl (crashed / disconnected machine) is taken
    over and the job resumes from its partial jsonl;
  * --wait keeps the runner alive until every job is finished by someone (used for tuning, whose
    result is needed before the main grid can start).
Drive syncs with some delay, so start a second machine a few minutes after the first.

Order: seed first, then backbone (largest first), dataset, shot, so a complete seed-0 table exists
early if the session ends.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shlex
import socket
import subprocess
import sys
import time

SIZE_ORDER = ["vith16plus", "vitl16", "vitl14", "vitb16", "vitb14", "vits16", "vits14"]


def n_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    try:
        with open(path) as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def size_rank(bb: str) -> int:
    for i, s in enumerate(SIZE_ORDER):
        if s in bb:
            return i
    return len(SIZE_ORDER)


def read_lock(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_lock(path: str, owner: str, name: str):
    tmp = f"{path}.{owner}.tmp"
    with open(tmp, "w") as f:
        json.dump({"owner": owner, "job": name, "beat": time.time()}, f)
    os.replace(tmp, path)


def parse_variants(args):
    """[(tag, extra)] from --variants JSON or the single --tag/--extra pair."""
    if args.variants:
        v = json.loads(args.variants)
        return [(str(t), str(e)) for t, e in v]
    return [(args.tag, args.extra)]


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
    ap.add_argument("--variants", default="",
                    help='JSON list of [tag, extra] pairs run as separate jobs, e.g. for tuning')
    ap.add_argument("--owner", default="", help="name of this machine in lock files")
    ap.add_argument("--lock-ttl", type=float, default=900, help="seconds before a silent lock is stale")
    ap.add_argument("--beat", type=float, default=120, help="seconds between lock refreshes")
    ap.add_argument("--wait", action="store_true",
                    help="stay until all jobs are finished, also those run by other machines")
    args = ap.parse_args()

    owner = args.owner or f"{socket.gethostname()}-{os.getpid()}-{random.randrange(10**6):06d}"
    workers = args.workers or max(1, (os.cpu_count() or 2) // args.parallel)
    lock_dir = os.path.join(args.out, "_locks")
    log_dir = os.path.join(args.out, "_logs")
    os.makedirs(lock_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    jobs = []
    backbones = sorted(args.backbones, key=size_rank)
    for s in args.seeds:
        for bb in backbones:
            for ds in args.datasets:
                if not os.path.isdir(os.path.join(args.data_root, ds)):
                    if s == args.seeds[0] and bb == backbones[0]:
                        print(f"skip {ds}: not in {args.data_root}")
                    continue
                for k in args.shots:
                    for tag, extra in parse_variants(args):
                        stem = f"{k}shot_seed{s}" + (f"_{tag}" if tag else "")
                        name = f"{ds}/{bb}/{stem}"
                        cmd = [sys.executable, "-m", "augvote.eval", "--data-root", args.data_root,
                               "--dataset", ds, "--backbone", bb, "--shots", str(k), "--seed", str(s),
                               "--episodes", str(args.episodes), "--out", args.out,
                               "--workers", str(workers)]
                        if tag:
                            cmd += ["--tag", tag]
                        cmd += shlex.split(extra)
                        jobs.append({"name": name, "cmd": cmd,
                                     "jsonl": os.path.join(args.out, ds, bb, stem + ".jsonl"),
                                     "lock": os.path.join(lock_dir, name.replace("/", "__") + ".lock")})

    done, failed = set(), set()

    def state(job):
        if job["name"] in done:
            return "done"
        if n_lines(job["jsonl"]) >= args.episodes:
            done.add(job["name"])
            return "done"
        lk = read_lock(job["lock"])
        if lk and lk.get("owner") != owner and time.time() - float(lk.get("beat", 0)) < args.lock_ttl:
            return "busy"
        return "free"

    n_done0 = sum(state(j) == "done" for j in jobs)
    print(f"{len(jobs)} jobs: {n_done0} already finished; this machine ({owner}) runs up to "
          f"{args.parallel} at a time with {workers} loader workers each")

    running, t0, last_beat, last_wait_msg = [], time.time(), time.time(), 0.0
    while True:
        # fill free GPU slots with jobs nobody else is running
        if len(running) < args.parallel:
            mine = {r[0]["name"] for r in running}
            for job in jobs:
                if len(running) >= args.parallel:
                    break
                if job["name"] in mine or job["name"] in failed or state(job) != "free":
                    continue
                write_lock(job["lock"], owner, job["name"])
                time.sleep(3)  # let a concurrent claimer show up, then check who won
                lk = read_lock(job["lock"])
                if lk and lk.get("owner") != owner:
                    continue
                log = open(os.path.join(log_dir, job["name"].replace("/", "__") + ".log"), "a")
                proc = subprocess.Popen(job["cmd"], stdout=log, stderr=subprocess.STDOUT)
                running.append((job, proc, log))
                mine.add(job["name"])
                print(f"[start] {job['name']}  (resumes at {n_lines(job['jsonl'])} episodes)", flush=True)

        time.sleep(5)
        if time.time() - last_beat > args.beat:
            for job, _, _ in running:
                write_lock(job["lock"], owner, job["name"])
            last_beat = time.time()

        for item in list(running):
            job, proc, log = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            try:
                os.remove(job["lock"])
            except OSError:
                pass
            if proc.returncode == 0:
                done.add(job["name"])
                status = "ok"
            else:
                failed.add(job["name"])
                status = f"FAILED (exit {proc.returncode}, see {log_dir})"
            n = sum(state(j) == "done" for j in jobs)
            print(f"[{n}/{len(jobs)} done] {job['name']}: {status}  "
                  f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)

        if running:
            continue
        states = [state(j) for j in jobs if j["name"] not in failed]
        if "free" in states:
            continue
        busy = [j["name"] for j in jobs if j["name"] not in failed and state(j) == "busy"]
        if busy and args.wait:
            if time.time() - last_wait_msg > 600:
                print(f"waiting for {len(busy)} job(s) running on other machines: "
                      + ", ".join(busy[:4]) + (" ..." if len(busy) > 4 else ""), flush=True)
                last_wait_msg = time.time()
            time.sleep(55)
            continue
        if busy:
            print(f"{len(busy)} job(s) still running on other machines: " + ", ".join(busy))
        break
    if failed:
        print("failed here:", ", ".join(sorted(failed)))
    print(f"grid done in {(time.time() - t0) / 60:.1f} min "
          f"({sum(state(j) == 'done' for j in jobs)}/{len(jobs)} jobs finished overall)")


if __name__ == "__main__":
    main()
