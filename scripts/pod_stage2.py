"""Plan locally by default. --execute deploys a single stage after its recorded gates."""

import argparse
import fcntl
import json
import shlex
import subprocess
import sys
import time
import uuid
import re
from pathlib import Path
from common import (
    heldout_design,
    CAPS as CALIBRATION_CAPS,
    MODELS,
    ROOT,
    dump,
    load,
    require_predecessors,
    digest,
    records,
)
from pod_deadline import actual_rate
import math
import shutil
import os
from tempfile import TemporaryDirectory

CAPS = {**CALIBRATION_CAPS, "b": 48, "c": 15, "d": 18, "regrade": 20, "e": 60}

GPU = "NVIDIA A100-SXM4-80GB"
MAX_COMPUTE_HOURLY = 2.19  # Reviewed on-demand A100 rate, USD/h.
DISK_GB = 280
RESERVE = 420  # Leave time for final data transfer and API termination.


def stage_name(stage):
    if stage not in CAPS:
        raise ValueError("invalid milestone")
    if stage == "regrade":
        return "jmlr4-s2-regrade"
    return "jmlr4-s2" + stage + ("-v2" if stage == "a" else "")


class PodNotFound(RuntimeError):
    """Explicit provider not-found response to an ID lookup."""


class Pod:
    def __init__(self, stage, folder, root=ROOT):
        self.stage = stage
        self.name = stage_name(stage)
        self.folder = Path(folder)
        self.root = Path(root)
        self.remote = "/workspace/jmlr4-s2" + stage
        intent = self.folder / "create_requested.json"
        if intent.exists():
            requested = load(intent)["name"]
            if not re.fullmatch(re.escape(self.name) + r"-[0-9a-f]{32}", requested):
                raise ValueError("invalid request identity")
            self.name = requested
        self.folder.mkdir(parents=True, exist_ok=True)

    def command(self, args, timeout=60, capture=False):
        with (self.folder / "run.log").open("a") as f:
            print(time.time(), shlex.join([str(v) for v in args]), file=f, flush=True)
            result = subprocess.run(
                args,
                cwd=self.root,
                stdout=subprocess.PIPE if capture else f,
                stderr=subprocess.PIPE if capture else f,
                text=True,
                timeout=max(1, timeout),
            )
            print("exit", result.returncode, file=f)
        if result.returncode:
            if (
                args[:2] == ["runpodctl", "pod"]
                and args[2] in ("get", "delete")
                and re.search(
                    r"(?i)\b404\b|\bNOT_FOUND\b|\bpod (?:was )?not found\b",
                    (result.stderr or "") + " " + (result.stdout or ""),
                )
            ):
                raise PodNotFound(args[3])
            raise RuntimeError(
                f"{args[0]} returned {result.returncode}; see {self.folder / 'run.log'}"
            )
        return result.stdout

    def cli(self, *args):
        text = self.command(["runpodctl", *args], capture=True)
        return json.loads(text) if text.strip() else None

    def inventory(self):
        return self.cli("pod", "list", "--all")

    def arm_watchdog(self):
        with (self.folder / "watchdog.log").open("a") as log:
            subprocess.Popen(
                [sys.executable, __file__, self.stage, "--watch", str(self.folder)],
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    def remember(self, p, intent):
        if (
            not p.get("id")
            or p.get("name") != intent["name"]
            or p["id"] in intent["before_ids"]
        ):
            raise ValueError("create result outside the request identity")
        try:
            rate = actual_rate(p, DISK_GB * 0.1 / 720)
        except (TypeError, ValueError):
            rate = None
        approved = rate is not None and rate <= intent["rate_ceiling"]
        end = min(
            intent["delete_by"],
            intent["created"]
            + intent["budget"] * 3600 / (rate or intent["rate_ceiling"])
            - 30,
        )
        meta = dict(
            stage=self.stage,
            name=intent["name"],
            id=p["id"],
            start=intent["created"],
            rate=rate or intent["rate_ceiling"],
            rate_approved=approved,
            budget=intent["budget"],
            stop_at=end - RESERVE if approved else time.time(),
            delete_by=end,
        )
        with (self.folder / "ownership.lock").open("a+") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            path = self.folder / "pod.json"
            if path.exists():
                prior = load(path)
                if prior["id"] != meta["id"]:
                    raise ValueError("conflicting ownership receipts")
                if not prior["rate_approved"] or (
                    approved and prior["delete_by"] <= meta["delete_by"]
                ):
                    return prior
            dump(path, meta)
        return meta

    def reconcile(self):
        intent = load(self.folder / "create_requested.json")
        found = [
            p
            for p in self.inventory()
            if p["name"] == intent["name"] and p["id"] not in intent["before_ids"]
        ]
        if len(found) > 1:
            raise RuntimeError("ambiguous ownership; multiple pods match request")
        return self.remember(found[0], intent) if found else None

    def owned(self):
        meta = load(self.folder / "pod.json")
        if meta["name"] != self.name or meta["stage"] != self.stage:
            raise ValueError("receipt/role mismatch")
        obj = self.cli("pod", "get", meta["id"])
        if obj["id"] != meta["id"] or obj["name"] != self.name:
            raise ValueError("pod identity mismatch")
        return obj

    def accept_rate(self, meta):
        if not meta["rate_approved"]:
            self.finish(timed_out=True)
            raise ValueError("created pod rejected at actual rate ceiling")
        return meta

    def create(self, remaining):
        intentpath = self.folder / "create_requested.json"
        if intentpath.exists():
            meta = self.reconcile()
            if meta:
                return self.accept_rate(meta)
            raise RuntimeError("creation unresolved; refusing a second create")
        offers = [
            p
            for p in self.cli("gpu", "list")
            if p["gpuId"] == GPU
            and p.get("securePricePerHr")
            and p.get("stockStatus") != "None"
        ]
        if not offers:
            raise RuntimeError("A100 80 GB unavailable")
        quote = float(offers[0]["securePricePerHr"])
        disk = DISK_GB * 0.1 / 720
        ceiling = min(
            MAX_COMPUTE_HOURLY + disk, remaining * 3600 / (RESERVE + 120 + 50)
        )
        if not math.isfinite(quote) or quote <= 0 or quote + disk > ceiling:
            raise ValueError("quote exceeds hourly ceiling for allocation and cleanup")
        start = time.time()
        before = self.inventory()
        base = stage_name(self.stage)
        if any(p["name"] == base or p["name"].startswith(base + "-") for p in before):
            raise RuntimeError("an existing stage allocation requires reconciliation")
        if self.stage == "e" and any(
            p["name"].startswith("jmlr4-") and p.get("status") not in ("EXITED","TERMINATED")
            for p in before
        ):
            raise RuntimeError("an active jmlr4 pod already exists")
        token = uuid.uuid4().hex
        self.name = base + "-" + token
        end = start + remaining / ceiling * 3600 - 30
        intent = dict(
            name=self.name,
            token=token,
            created=start,
            budget=remaining,
            quote=quote,
            rate_ceiling=ceiling,
            delete_by=end,
            before_ids=[p["id"] for p in before],
        )
        dump(intentpath, intent)
        self.arm_watchdog()
        script = (self.root / "scripts/pod_deadline.py").read_text()
        boot = (
            "python3 -c "
            + shlex.quote(script)
            + " >/tmp/stage2-budget.log 2>&1 & exec /start.sh"
        )
        try:
            p = self.cli(
                "pod",
                "create",
                "--name",
                self.name,
                "--template-id",
                "runpod-torch-v280",
                "--gpu-id",
                GPU,
                "--gpu-count",
                "1",
                "--min-cuda-version",
                "12.8",
                "--container-disk-in-gb",
                "80",
                "--volume-in-gb",
                "200",
                "--ports",
                "22/tcp",
                "--ssh",
                "--env",
                json.dumps(
                    {
                        "S2_DELETE_BY": str(int(end) - 20),
                        "S2_REMAINING_USD": str(remaining),
                        "S2_REQUEST_START": str(start),
                        "S2_RATE_CEILING": str(ceiling),
                        "S2_DISK_HOURLY": str(disk),
                        "S2_REQUEST_NAME": self.name,
                    }
                ),
                "--docker-args",
                json.dumps({"entrypoint": ["/bin/bash"], "cmd": ["-c", boot]}),
            )
            meta = self.remember(p, intent)
        except (
            RuntimeError,
            subprocess.TimeoutExpired,
            ValueError,
            TypeError,
            AttributeError,
        ):
            for delay in (0, 1, 2, 4, 8):
                time.sleep(delay)
                try:
                    meta = self.reconcile()
                except (RuntimeError, subprocess.TimeoutExpired):
                    continue
                if meta:
                    break
            else:
                raise RuntimeError(
                    "ambiguous create remains under reconciliation; no second allocation requested"
                )
        return self.accept_rate(meta)

    def ssh_base(self):
        c = load(self.folder / "ssh.json")
        if c["id"] != load(self.folder / "pod.json")["id"]:
            raise ValueError("stale SSH target")
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self.folder}/known_hosts",
            "-i",
            c["key"],
            "-p",
            str(c["port"]),
        ]

    def host(self):
        return "root@" + load(self.folder / "ssh.json")["ip"]

    def ssh(self, cmd, **kw):
        return self.command(self.ssh_base() + [self.host(), cmd], **kw)

    def connect(self):
        end = min(time.time() + 480, load(self.folder / "pod.json")["stop_at"])
        while time.time() < end:
            p = self.owned()
            cfg = p.get("ssh") or {}
            if cfg.get("ip") and cfg.get("port"):
                dump(
                    self.folder / "ssh.json",
                    dict(
                        id=p["id"],
                        ip=cfg["ip"],
                        port=cfg["port"],
                        key=cfg["ssh_key"]["path"],
                    ),
                )
                try:
                    self.ssh("test -s /tmp/stage2-budget-guard", timeout=15)
                    return
                except (RuntimeError, subprocess.TimeoutExpired):
                    pass
            time.sleep(5)
        raise RuntimeError("SSH did not become ready")

    def rsync(self, src, dst, seconds, extra=()):
        self.command(
            [
                "rsync",
                "-rltz",
                "--partial-dir=.rsync-partial",
                "-e",
                shlex.join(self.ssh_base()),
                *extra,
                str(src),
                str(dst),
            ],
            timeout=seconds,
        )

    @property
    def checkpoint_root(self):
        if self.stage == "e":
            return self.root / "runs/stage_e"
        if self.stage == "regrade":
            return self.root / ".build/regrade-worker/runs"
        # A retries can only import snapshots received from an A worker.
        return (
            self.folder.parent / "calibration-checkpoint"
            if self.stage == "a"
            else self.root / "runs"
        )

    def record_calibration_checkpoint(self):
        meta = load(self.folder / "pod.json")
        dump(
            self.folder.parent / "calibration-origin.json",
            dict(
                stage=self.stage,
                attempt=self.folder.name,
                id=meta["id"],
                name=meta["name"],
            ),
        )

    def calibration_bundle(self, dest):
        runtime = (
            "run_stage2a.py",
            "remote.sh",
            "checkpoint.py",
            "stage_a.py",
            "study.py",
            "common.py",
            "scoring.py",
            "grader.py",
            "semantic_math.py",
            "pools.py",
            "certify.py",
            "observations.py",
            "costing.py",
            "heldout.py",
        )

        def bind(source, relative):
            target = dest / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)

        for name in runtime:
            bind(self.root / "scripts" / name, Path("scripts") / name)
        path = self.root / "inputs" / "splits_manifest.json"
        full = load(path)
        folds = {}
        for domain in ("kk", "math"):
            for fold in ("cal1", "cal2"):
                name = f"{domain}_{fold}.jsonl"
                bind(self.root / "inputs" / name, Path("inputs") / name)
                folds[name] = {
                    k: full["folds"][name][k] for k in ("n", "sha256", "strata")
                }
                if (
                    digest((dest / "inputs" / name).read_bytes())
                    != folds[name]["sha256"]
                ):
                    raise ValueError("calibration input changed")
        dump(
            dest / "inputs" / "splits_manifest.json",
            dict(folds=folds, full_manifest_sha256=digest(path.read_bytes())),
        )
        known = load(self.root / "scripts/semantic_answer_forms.json")
        calibration_ids = {row["id"] for path in folds for row in records(dest / "inputs" / path)}
        dump(dest / "scripts/semantic_answer_forms.json",
             {key:value for key,value in known.items() if key in calibration_ids})
        resume = self.checkpoint_root
        if resume.is_dir():
            origin = load(self.folder.parent / "calibration-origin.json")
            if not re.fullmatch(r"attempt-\d+", origin["attempt"]):
                raise ValueError("unknown calibration checkpoint origin")
            meta = load(self.folder.parent / origin["attempt"] / "pod.json")
            if (
                origin["stage"] != "a"
                or meta["stage"] != "a"
                or (meta["name"], meta["id"]) != (origin["name"], origin["id"])
            ):
                raise ValueError("calibration checkpoint provenance mismatch")
            top = [
                "identity.json",
                "qwen.sqlite",
                "hermes.sqlite",
                "bounded_preflight.json",
                "cal1_spending_gate.json",
                "cost_ledger.json",
                "frozen_predictions.json",
            ]
            family = [
                "math_protocol.json",
                "kk_protocol.json",
                "cal1_theorem2.json",
                "cal2_theorem2.json",
                "cal2_frame.json",
                "weight_rule.json",
                "cal1_plan.json",
                "cal1_judgments.json",
                "cal1_frames.json",
                "cal1_vectors.json",
                "cal2_vectors.json",
                "cal2_bernstein_R3.json",
                "cal2_bernstein_R6.json",
            ]
            family += [
                f"{fold}_{kind}.json"
                for fold in ("cal1", "cal2")
                for kind in ("banks", "generation", "natural", "eligibility")
            ]
            allowed = [Path(n) for n in top] + [
                Path(m) / d / n
                for m in ("qwen", "hermes")
                for d in ("kk", "math")
                for n in family
            ]
            for rel in allowed:
                if (resume / rel).is_file():
                    bind(resume / rel, Path("runs") / rel)
        return sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())

    def deploy(self):
        self.connect()
        meta = load(self.folder / "pod.json")
        self.ssh(
            f"echo {int(meta['delete_by']) - 20} > /tmp/stage2-delete-by.new && mv /tmp/stage2-delete-by.new /tmp/stage2-delete-by"
        )
        self.ssh(
            f"mkdir -p {self.remote}/{{runs,inputs,remote-logs}} && (command -v rsync || (apt-get update -qq && apt-get install -y rsync))",
            timeout=180,
        )
        dest = self.host() + ":" + self.remote + "/"
        if self.stage == "a":
            with TemporaryDirectory(dir=self.folder) as tmp:
                paths = self.calibration_bundle(Path(tmp))
                dump(self.folder / "upload_manifest.json", paths)
                self.rsync(tmp + "/", dest, 1800)
        elif self.stage == "e":
            self.rsync(self.root / "scripts", dest, 180,
                       ("--exclude","__pycache__","--exclude","semantic_answer_forms.json"))
            self.ssh(f"cd {self.remote} && printf '{{}}\\n' > scripts/semantic_answer_forms.json")
            self.rsync(self.root / "inputs/stage_e", dest + "inputs/", 120)
            self.rsync(str(self.root / ".build/m6b-hermes") + "/", dest + "repair/", 180)
            if self.checkpoint_root.exists():
                self.rsync(str(self.checkpoint_root) + "/", dest + "runs/", 1800)
        else:
            self.rsync(self.root / "scripts", dest, 180, ("--exclude", "__pycache__"))
            self.rsync(self.root / "inputs", dest, 180, ("--exclude", "sources"))
            source = self.checkpoint_root
            if source.exists():
                self.rsync(source, dest, 1800)
            if self.stage == "regrade":
                self.rsync(source.parent / "regrade_reference.json", dest, 120)
        meta = load(self.folder / "pod.json")
        rate = meta["rate"]
        self.ssh(
            f"cd {self.remote} && (setsid bash scripts/remote.sh {self.stage} {rate} {int(meta['stop_at'])} </dev/null >remote-logs/boot.log 2>&1 & echo $! > remote-logs/pid)"
        )

    def remove(self):
        meta = load(self.folder / "pod.json")
        try:
            self.owned()
        except PodNotFound:
            pass
        else:
            try:
                self.command(["runpodctl", "pod", "delete", meta["id"]], capture=True)
            except PodNotFound:
                pass
        for _ in range(10):
            try:
                self.cli("pod", "get", meta["id"])
            except PodNotFound:
                if all(p["id"] != meta["id"] for p in self.inventory()):
                    return
            time.sleep(2)
        raise RuntimeError("provider did not confirm absence by ID")

    def checkpoint(self, deadline):
        """Online SQLite backups plus atomically published experiment artifacts."""
        with (self.folder / "transfer.lock").open("a+") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.time() >= deadline:
                        raise TimeoutError("snapshot deadline")
                    time.sleep(0.25)
            self._transfer_checkpoint(deadline)

    def _transfer_checkpoint(self, deadline):
        def left():
            remain = deadline - time.time()
            if remain <= 0:
                raise TimeoutError("artifact-transfer deadline")
            return min(240, remain)

        dest = self.checkpoint_root
        if self.stage == "a":
            self.record_calibration_checkpoint()
        dest.mkdir(exist_ok=True, parents=True)
        errors = []
        try:
            names = self.ssh(
                f"cd {self.remote} && python scripts/checkpoint.py runs checkpoint-db",
                capture=True,
                timeout=left(),
            ).splitlines()
            for name in names:
                if name not in ("qwen.sqlite", "hermes.sqlite"):
                    raise ValueError("unexpected snapshot filename")
                # Transfer changed pages from the online backup and publish atomically.
                self.rsync(
                    f"{self.host()}:{self.remote}/checkpoint-db/{name}",
                    dest / name,
                    left(),
                    ("--ignore-times",),
                )
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
        # Immutable records can still be recovered after a failed database copy.
        self.rsync(
            f"{self.host()}:{self.remote}/runs/",
            str(dest) + "/",
            left(),
            (
                "--include",
                "/vf_frozen_predictions.json"
                if self.stage == "c"
                else "/*_audit_inputs.json",
                "--include",
                f"/s2{self.stage}_summary.json",
                *(("--include", "/*_hf_audit.json") if self.stage == "d" else ()),
                "--include",
                f"stage_{self.stage}/***",
                "--include",
                "*/",
                "--exclude",
                "*",
            )
            if self.stage in ("c", "d")
            else (
                "--include",
                "*/",
                "--include",
                "*.json",
                "--include",
                "*.jsonl",
                "--exclude",
                "*",
            )
            if self.stage == "regrade"
            else (
                *(
                    (
                        "--exclude",
                        "/s2a_summary.json",
                        "--exclude",
                        "/frozen_predictions.json",
                        "--exclude",
                        "/cal1_spending_gate.json",
                        "--exclude",
                        "/heldout_manifest.json",
                    )
                    if self.stage != "a"
                    else ()
                ),
                "--include",
                "*/",
                "--include",
                "*.json",
                "--include",
                "*.jsonl",
                "--exclude",
                "*",
            ),
        )
        if errors:
            raise RuntimeError("; ".join(errors))

    def monitor(self, meta):
        next_sync = time.time() + 300
        backoff = 1
        while time.time() < meta["stop_at"]:
            try:
                rc = self.ssh(
                    f"cat {self.remote}/remote-logs/stage_{self.stage}.exit 2>/dev/null || true",
                    capture=True,
                    timeout=min(30, max(1, meta["stop_at"] - time.time())),
                ).strip()
                if rc:
                    return rc
                if time.time() >= next_sync:
                    next_sync = time.time() + 300
                    self.checkpoint(meta["stop_at"])
                backoff = 1
                delay = 12
            except (RuntimeError, subprocess.TimeoutExpired, OSError):
                delay = backoff
                backoff = min(30, backoff * 2)
            time.sleep(min(delay, max(0, meta["stop_at"] - time.time())))
        raise TimeoutError("stage cost deadline")

    def final_transfers(self, meta):
        end = min(meta["delete_by"] - 75, time.time() + RESERVE - 75)
        dest = self.folder / "remote"
        dest.mkdir(exist_ok=True)
        pending = {
            "logs": lambda until: self.rsync(
                f"{self.host()}:{self.remote}/remote-logs/",
                str(dest) + "/",
                max(1, min(60, until - time.time())),
            ),
            "artifacts": self.checkpoint,
        }
        failures = {}
        delay = 1
        while pending:
            for name, transfer in list(pending.items()):
                remaining = end - time.time()
                attempt_end = min(end, time.time() + max(1, remaining * 0.75))
                try:
                    transfer(attempt_end)
                except Exception as exc:
                    failures[name] = str(exc)
                    with (self.folder / "run.log").open("a") as log:
                        print(time.time(), "final transfer", name, repr(exc), file=log)
                else:
                    del pending[name]
                    failures.pop(name, None)
            if not pending or time.time() + delay >= end:
                break
            time.sleep(delay)
            delay = min(15, delay * 2)
        return [f"{k}: {v}" for k, v in failures.items()]

    def completed_sync(self, meta):
        if self.stage != "a":
            return False
        path = self.folder / "final_sync.json"
        summary = self.checkpoint_root / "s2a_summary.json"
        return (
            path.is_file()
            and summary.is_file()
            and load(path)
            == {"id": meta["id"], "summary": digest(summary.read_bytes())}
        )

    def finish(self, timed_out=False):
        with (self.folder / "cleanup.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = self.folder / "terminated.json"
            if receipt.exists():
                return load(receipt)
            meta = load(self.folder / "pod.json")
            synced = False
            errors = []
            try:
                if self.completed_sync(meta):
                    synced = True
                elif (self.folder / "ssh.json").exists():
                    if timed_out:
                        try:
                            self.ssh(
                                f"cd {self.remote} && if test -s remote-logs/pid; then p=$(cat remote-logs/pid); kill -TERM -- -$p 2>/dev/null || true; sleep 2; kill -KILL -- -$p 2>/dev/null || true; fi",
                                timeout=15,
                            )
                        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
                            errors.append("kill: " + str(e))
                    transfer_errors = self.final_transfers(meta)
                    errors.extend(transfer_errors)
                    synced = not transfer_errors
                    if synced and self.stage == "a":
                        rc = self.folder / "remote/stage_a.exit"
                        summary = self.checkpoint_root / "s2a_summary.json"
                        if (
                            rc.is_file()
                            and rc.read_text().strip() == "0"
                            and summary.is_file()
                        ):
                            dump(
                                self.folder / "final_sync.json",
                                {
                                    "id": meta["id"],
                                    "summary": digest(summary.read_bytes()),
                                },
                            )
            finally:
                self.remove()
                wall = time.time() - meta["start"]
                record = dict(
                    stage=self.stage,
                    name=self.name,
                    id=meta["id"],
                    absent=True,
                    synced=synced,
                    error="; ".join(errors) or None,
                    wall_seconds=wall,
                    estimated_usd=wall * meta["rate"] / 3600,
                    timed_out=timed_out,
                )
                dump(receipt, record)
                dump(self.folder.parent / "terminated.json", record)
                dump(self.root / "logs" / "terminated.json", record)
            return record


def recover_stage_a(root, folder):
    """Publish a verified, terminated A attempt; the summary is the final publication marker."""
    source = folder / "calibration-checkpoint"
    if not (source / "s2a_summary.json").is_file():
        return False
    origin = load(folder / "calibration-origin.json")
    if origin["stage"] != "a" or not re.fullmatch(r"attempt-\d+", origin["attempt"]):
        raise ValueError("unverified calibration checkpoint origin")
    attempt = folder / origin["attempt"]
    meta = load(attempt / "pod.json")
    receipt = load(attempt / "terminated.json")
    if not all(
        r["stage"] == "a" and (r["id"], r["name"]) == (origin["id"], origin["name"])
        for r in (meta, receipt)
    ):
        raise ValueError("calibration checkpoint ownership mismatch")
    if not receipt.get("absent"):
        raise ValueError("original allocation termination is unverified")
    exit_file = attempt / "remote/stage_a.exit"
    stamp = attempt / "final_sync.json"
    expected = {
        "id": meta["id"],
        "summary": digest((source / "s2a_summary.json").read_bytes()),
    }
    if stamp.exists() and load(stamp) != expected:
        raise ValueError("checkpoint differs from synced completion receipt")
    if (
        not (receipt.get("synced") or stamp.is_file())
        or not exit_file.is_file()
        or exit_file.read_text().strip() != "0"
    ):
        raise ValueError(
            "completed checkpoint has no verified successful sync/exit; refusing a duplicate allocation"
        )
    summary = load(source / "s2a_summary.json")
    frozen = load(source / "frozen_predictions.json")
    gate = load(source / "cal1_spending_gate.json")
    identity = load(source / "identity.json")
    if (
        summary.get("stage") != "a"
        or any(x.get("fixture") is not False for x in (summary, frozen, gate, identity))
        or summary["passed"] != frozen["passed"]
        or summary["cal1_passed"] != gate["passed"]
        or summary["cal2_opened"] != frozen["cal2_opened"]
        or identity["manifest"]
        != digest((root / "inputs/splits_manifest.json").read_bytes())
    ):
        raise ValueError("inconsistent completed Stage A checkpoint")
    if summary["passed"]:
        families = {
            model + "/" + domain for model in MODELS for domain in ("kk", "math")
        }
        admitted = {k for k, g in gate["families"].items() if g["passed"]}
        certified = {k for k, g in frozen["families"].items() if g["passed"]}
        if (
            set(summary["families"]) != families
            or set(gate["families"]) != families
            or set(frozen["families"]) != admitted
            or not certified
        ):
            raise ValueError("incomplete family certificates")
        required = [
            "cost_ledger.json",
            "bounded_preflight.json",
            *[m + ".sqlite" for m in MODELS],
        ]
        required += [
            f"{k}/{name}.json"
            for k in certified
            for name in ("weight_rule", "cal1_plan", "cal2_banks", "cal2_vectors")
        ]
        if any(
            not (source / f).is_file() or not (source / f).stat().st_size
            for f in required
        ):
            raise ValueError(
                "certified calibration artifacts missing; refusing a duplicate allocation"
            )
    work = root / "runs"
    if (work / "s2a_summary.json").is_file():
        if load(work / "s2a_summary.json") != summary:
            raise ValueError("published summary and checkpoint differ")
        if all(
            (work / name).is_file() and load(work / name) == value
            for name, value in (
                ("identity.json", identity),
                ("frozen_predictions.json", frozen),
                ("cal1_spending_gate.json", gate),
            )
        ):
            return True
    if any((work / f"s2{x}_summary.json").exists() for x in "bcd"):
        raise ValueError("cannot overwrite a later-stage workspace")
    if (work / "identity.json").exists() and load(work / "identity.json") != identity:
        raise ValueError("checkpoint and publication identities differ")
    shutil.copytree(
        source,
        work,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "s2a_summary.json", "*.incoming", ".rsync-partial"
        ),
    )
    dump(work / "s2a_summary.json", summary)
    return True


def reconcile_pending(stage, folder):
    attempts = sorted(folder.glob("attempt-*"))
    for d in attempts:
        if (d / "terminated.json").exists() or not (
            d / "create_requested.json"
        ).exists():
            continue
        prior = Pod(stage, d, ROOT)
        if not (d / "pod.json").exists() and not prior.reconcile():
            raise RuntimeError("original create unresolved; refusing retry")
        prior.finish(timed_out=True)
    return attempts


def execute(stage, retry=False):
    folder = ROOT / "logs" / stage_name(stage).removeprefix("jmlr4-")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder.parent / "controller.lock").open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ident = ROOT / "runs" / "identity.json"
        if ident.exists() and load(ident).get("fixture") is not False:
            raise ValueError("fixture workspace cannot launch a pod")
        a_folder = ROOT / "logs" / "s2a-v2"
        if (
            stage not in ("a", "regrade", "e")
            and not (ROOT / "runs/heldout_manifest.json").exists()
            and not all(
                (ROOT / "runs" / name).is_file()
                for name in (
                    "s2a_summary.json",
                    "frozen_predictions.json",
                    "cal1_spending_gate.json",
                    "identity.json",
                )
            )
            and (a_folder / "calibration-checkpoint/s2a_summary.json").is_file()
        ):
            reconcile_pending("a", a_folder)
            recover_stage_a(ROOT, a_folder)
        if stage not in ("a", "regrade", "e"):
            heldout_design(ROOT / "runs")
        require_predecessors(ROOT / "runs", stage)
        if stage == "e":
            from stage_e import STAGE_INPUT, BUDGET, ELIGIBILITY_STATES
            protocol = load(STAGE_INPUT / "protocol.json")
            test_log = "pytest-m6b-postfix.txt" if retry else "pytest-m6b.txt"
            tests=(ROOT/"logs"/test_log).read_text().splitlines()
            bundle=load(ROOT/".build/m6b-hermes/bundle.json")
            if (
                protocol["budget_usd"] != BUDGET
                or any(protocol["overlap"].values())
                or protocol.get("eligibility_states") != [s.name for s in ELIGIBILITY_STATES]
                or bundle["distinct_problem_ids"] != 37
                or bundle["new_score_keys"] != 1320
                or not tests
                or not re.fullmatch(r"\d+ passed in .+", tests[-1])
            ):
                raise ValueError("incomplete offline M6-B qualification")
        if stage=="regrade":
            audit=load(ROOT/"logs/regrade_audit.json")
            tests=(ROOT/"logs/pytest-regrade.txt").read_text().splitlines()
            if (audit["official_math"]["correct"]!=3060 or audit["official_math"]["parsed"]!=3060
                or any(audit["residual"].values()) or not tests or not re.fullmatch(r"\d+ passed in .+",tests[-1])
                or not (folder/"preflight-keys.json").is_file()):
                raise ValueError("incomplete M5 offline qualification")
        if stage == "e":
            attempts = sorted(p.parent for p in folder.glob("attempt-*/create_requested.json"))
            if retry:
                first = folder / "attempt-001"
                if attempts != [first] or not (first / "terminated.json").is_file():
                    raise RuntimeError("Stage 2E retry requires exactly one terminated attempt")
                receipt = load(first / "terminated.json")
                prior = load(first / "pod.json")
                if not receipt["absent"] or receipt["id"] != prior["id"]:
                    raise RuntimeError("Stage 2E retry requires exact absence for attempt-001")
            elif attempts:
                raise RuntimeError("Stage 2E requires explicit retry authorization")
        else:
            attempts = reconcile_pending(stage, folder)
        if stage == "a" and recover_stage_a(ROOT, folder):
            return
        workspace = (
            ROOT / ".build/regrade-worker/runs" if stage == "regrade" else ROOT / "runs"
        )
        summary_name = f"s2{stage}_summary.json"
        if stage == "e":
            workspace = ROOT / "runs/stage_e"
            summary_name = "stage_e_summary.json"
        if (workspace / summary_name).exists():
            if stage != "e" or load(workspace / summary_name)["stop_reason"] != "deadline":
                return
        if stage in ("c", "d"):
            from costing import known_test_price

            pricing = known_test_price(ROOT / "runs")
            dump(folder / "reuse_pricing.json", pricing)
            if pricing["projected_usd"][stage] > CAPS[stage]:
                raise ValueError("observed Test union exceeds stage cost cap")
        if attempts and not retry:
            raise RuntimeError("existing run; explicit retry required")
        remaining = CAPS[stage] - sum(
            load(d / "terminated.json")["estimated_usd"]
            for d in attempts
            if (d / "terminated.json").exists()
        )
        if stage == "e" and retry:
            remaining = min(remaining, 59.87)
        pod = Pod(stage, folder / f"attempt-{len(attempts) + 1:03d}")
        meta = pod.create(remaining)
        try:
            if stage == "e":
                allocation = pod.owned()
                dump(pod.folder / "allocation.json", {
                    key: allocation[key]
                    for key in ("id", "name", "gpuId", "gpuCount", "costPerHr")
                })
            pod.deploy()
            rc = pod.monitor(meta)
            record = pod.finish()
            if stage == "a" and rc == "0" and record["synced"]:
                if not recover_stage_a(ROOT, folder):
                    raise RuntimeError(
                        "completed Stage A summary missing from checkpoint"
                    )
            if (
                rc != "0"
                or not record["synced"]
                or not (workspace / summary_name).is_file()
                or (stage == "e" and not (workspace / "hermes_repair_summary.json").is_file())
            ):
                raise RuntimeError(f"stage failed or sync incomplete: {record}")
        finally:
            if not (pod.folder / "terminated.json").exists():
                pod.finish(timed_out=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=CAPS)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--watch", type=Path)
    a = p.parse_args()
    if a.watch:
        pod = Pod(a.stage, a.watch)
        intent = load(a.watch / "create_requested.json")
        while not (a.watch / "pod.json").exists():
            if time.time() > intent["delete_by"] + 60:
                raise RuntimeError(
                    "unresolved create; original request retained for reconciliation"
                )
            try:
                pod.reconcile()
            except (RuntimeError, subprocess.TimeoutExpired, OSError):
                pass
            time.sleep(5)
        meta = load(a.watch / "pod.json")
        while (
            time.time() < meta["stop_at"] and not (a.watch / "terminated.json").exists()
        ):
            time.sleep(5)
        if not (a.watch / "terminated.json").exists():
            pod.finish(timed_out=True)
    elif a.execute:
        execute(a.stage, a.retry)
    else:
        print(
            json.dumps(
                dict(
                    stage=a.stage,
                    name=stage_name(a.stage),
                    cap_usd=CAPS[a.stage],
                    action="plan only",
                )
            )
        )


if __name__ == "__main__":
    main()
