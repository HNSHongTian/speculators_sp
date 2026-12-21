"""Coordinate torchrun retries for train_dspark_285b_4nodes.sh over shared HPFS."""

import argparse
import json
import signal
import subprocess
import time
from pathlib import Path

NODES = 4
DP_SIZE = 32
SYNC_TIMEOUT = 600


def check_checkpoint(root: Path, required: bool) -> None:
    """Mirror the trainer's latest numeric directory selection without modifying it."""
    epochs = [
        int(p.name)
        for p in root.iterdir()
        if p.name.isdecimal() and not p.is_symlink() and p.is_dir()
    ]
    if not epochs:
        if required:
            raise RuntimeError(f"No numeric checkpoint to resume in {root}")
        print("No saved epoch yet. Starting from the initial draft weights.")
        return

    epoch = max(epochs)
    path = root / str(epoch)
    for name in (
        "model.safetensors",
        "optimizer_state_dict.pt",
        "scheduler_state_dict.pt",
        "training_state.json",
    ):
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise RuntimeError(f"Incomplete checkpoint: missing or empty {file}")
    state = json.loads((path / "training_state.json").read_text())
    if state["epoch"] != epoch or state.get("gradient_accumulation_steps", 1) != 1:
        raise RuntimeError(f"Incompatible training state in {path}")
    if state["local_step"] and state.get("dp_size") != DP_SIZE:
        raise RuntimeError(f"Mid-epoch resume requires DP={DP_SIZE}: {path}")
    print(f"Resume from {path}: {state}")


def wait_for_nodes(directory: Path, stop: Path) -> bool:
    deadline = time.monotonic() + SYNC_TIMEOUT
    while not stop.exists():
        if all((directory / f"ready-{rank}").exists() for rank in range(NODES)):
            return True
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing supervisors in {directory}")
        time.sleep(1)
    return False


def run_attempt(command: list[str], directory: Path, stop: Path, rank: int) -> bool:
    """A failed worker group forces all peers to leave the same rendezvous."""
    failed = directory / "failed"
    # The launcher supplies torchrun and its arguments directly, without a shell.
    with subprocess.Popen(command) as child:  # noqa: S603
        try:
            while child.poll() is None:
                if stop.exists() or failed.exists():
                    return False
                time.sleep(1)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise RuntimeError("torchrun did not shut down cleanly") from None
        print(f"Node {rank}: torchrun exited with code {child.returncode}")
        if child.returncode:
            failed.touch()
            return False

    (directory / f"done-{rank}").touch()
    deadline = time.monotonic() + SYNC_TIMEOUT
    while not failed.exists() and not stop.exists():
        if all((directory / f"done-{i}").exists() for i in range(NODES)):
            return True
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for peers to finish")
        time.sleep(1)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--node-rank", type=int, choices=range(NODES), required=True)
    parser.add_argument("--max-restarts", type=int, required=True)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:]  # Strip the launcher's "--" separator.
    stop = args.log_dir / "STOP_TRAINING"
    signal.signal(signal.SIGTERM, lambda *_: stop.touch())
    signal.signal(signal.SIGINT, lambda *_: stop.touch())
    try:
        root = Path(command[command.index("--save-path") + 1])
        root.mkdir(parents=True, exist_ok=True)
        for attempt in range(args.max_restarts + 1):
            directory = args.log_dir / f"attempt-{attempt}"
            directory.mkdir(exist_ok=True)
            (directory / f"ready-{args.node_rank}").touch()
            if not wait_for_nodes(directory, stop):
                return
            if attempt:
                print(f"All nodes stopped. Retrying in {args.delay} seconds.")
                for _ in range(args.delay):
                    if stop.exists():
                        return
                    time.sleep(1)
            if stop.exists():
                return
            check_checkpoint(root, args.resume)
            print(f"Starting attempt {attempt + 1} at {time.ctime()}")
            if run_attempt(command, directory, stop, args.node_rank):
                print("Training finished successfully on all nodes.")
                return
            if stop.exists():
                return
        raise RuntimeError("Restart limit reached")
    except Exception:
        stop.touch()
        raise


if __name__ == "__main__":
    main()
