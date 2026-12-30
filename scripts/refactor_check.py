#!/usr/bin/env python3
"""Prove that a refactor changed where code lives, not what the duck does.

    uv run scripts/refactor_check.py save     # take the "before" photos
    uv run scripts/refactor_check.py check    # compare the current code to them
    uv run scripts/refactor_check.py check --only BallKick   # simulate only these tasks

Two photos of every MicroDuck task, written to .refactor_baseline/:

* config: every term, weight, parameter and PPO setting (plus the mjlab patches).
  Functions are recorded by name, not module, so moving them is not a change.
* behaviour: hashes of observations and rewards over a few seeded CPU steps.
  Only comparable on the same machine.

See docs/plans/plan_a_architecture.md.
"""

import argparse
import dataclasses
import difflib
import enum
import functools
import hashlib
import inspect
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / ".refactor_baseline"
NUM_ENVS = 4
NUM_STEPS = 10


def describe(obj, path: str, out: list[str], seen: tuple = ()) -> None:
    """Append one `path = value` line per leaf of `obj`, preserving dict order."""
    if isinstance(obj, enum.Enum):
        out.append(f"{path} = {type(obj).__name__}.{obj.name}")
    elif obj is None or isinstance(obj, (bool, int, float, str, bytes, Path, slice)):
        out.append(f"{path} = {obj!r}")
    elif isinstance(obj, (np.ndarray, np.generic, torch.Tensor)):
        out.append(f"{path} = {type(obj).__name__}({obj.dtype}) {obj.tolist()}")
    elif id(obj) in seen:
        out.append(f"{path} = <cycle>")
    else:
        _describe_container(obj, path, out, (*seen, id(obj)))


def _describe_container(obj, path: str, out: list[str], seen: tuple) -> None:
    if isinstance(obj, dict):
        if not obj:
            out.append(f"{path} = {{}}")
        for key, value in obj.items():
            describe(value, f"{path}[{key!r}]", out, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        out.append(f"{path} = {type(obj).__name__}[{len(items)}]")
        for i, value in enumerate(items):
            describe(value, f"{path}[{i}]", out, seen)
    elif isinstance(obj, functools.partial):
        out.append(f"{path} = partial")
        describe((obj.func, obj.args, obj.keywords), path, out, seen)
    elif inspect.ismethod(obj):
        out.append(f"{path} = method {obj.__name__}")
        describe(obj.__self__, f"{path}.__self__", out, seen)
    elif inspect.isclass(obj):
        out.append(f"{path} = class {obj.__name__}")
    elif inspect.isroutine(obj):
        out.append(f"{path} = fn {obj.__name__}")
        # Lambdas and closures carry settings in their captured values.
        if "<" in getattr(obj, "__qualname__", ""):
            for i, cell in enumerate(obj.__closure__ or ()):
                describe(cell.cell_contents, f"{path}.closure[{i}]", out, seen)
            for i, default in enumerate(obj.__defaults__ or ()):
                describe(default, f"{path}.default[{i}]", out, seen)
    else:
        out.append(f"{path} = <{type(obj).__name__}>")
        if dataclasses.is_dataclass(obj):
            names = [f.name for f in dataclasses.fields(obj)]
            names += [n for n in getattr(obj, "__dict__", {}) if n not in names]
        else:
            names = list(getattr(obj, "__dict__", {}))
        for name in names:
            if hasattr(obj, name):
                describe(getattr(obj, name), f"{path}.{name}", out, seen)


def task_ids() -> list[str]:
    from mjlab.tasks.registry import list_tasks

    import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)

    return sorted(t for t in list_tasks() if "MicroDuck" in t)


def config_photo(task_id: str) -> str:
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    out: list[str] = []
    describe(load_env_cfg(task_id), "env", out)
    describe(load_env_cfg(task_id, play=True), "play_env", out)
    describe(load_rl_cfg(task_id), "rl", out)
    describe(load_runner_cls(task_id), "runner", out)
    return "\n".join(out) + "\n"


def _patch_chain(fn) -> list[str]:
    """Names of a patched function and of the originals it wraps."""
    names = [fn.__name__]
    for name in fn.__code__.co_names:
        if name.startswith(("_orig", "_prev")) and name in fn.__globals__:
            names += _patch_chain(fn.__globals__[name])
    return names


def patches_photo() -> str:
    from mjlab.managers.reward_manager import RewardManager
    from mjlab.rl import exporter_utils
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from rsl_rl.algorithms.ppo import PPO

    targets = {
        "RewardManager.compute": RewardManager.compute,
        "PPO.compute_returns": PPO.compute_returns,
        "exporter_utils.get_base_metadata": exporter_utils.get_base_metadata,
        "MjlabOnPolicyRunner.load": MjlabOnPolicyRunner.load,
        "MjlabOnPolicyRunner.learn": MjlabOnPolicyRunner.learn,
    }
    return "".join(f"{name} = {' -> '.join(_patch_chain(fn))}\n" for name, fn in targets.items())


def _hash(chunks: list[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def behaviour_photo(task_id: str) -> str:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    cfg = load_env_cfg(task_id)
    cfg.seed = 0
    cfg.scene.num_envs = NUM_ENVS
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        records: dict[str, list[torch.Tensor]] = {f"obs.{group}": [value.clone()] for group, value in obs.items()}
        action_rng = torch.Generator().manual_seed(1)
        for _ in range(NUM_STEPS):
            shape = (NUM_ENVS, env.action_manager.total_action_dim)
            obs, reward, terminated, truncated, _ = env.step(0.5 * torch.randn(shape, generator=action_rng))
            for group, value in obs.items():
                records[f"obs.{group}"].append(value.clone())
            for name, value in (("reward", reward), ("terminated", terminated), ("truncated", truncated)):
                records.setdefault(name, []).append(value.clone())
            for i, term in enumerate(env.reward_manager.active_terms):
                records.setdefault(f"reward.{term}", []).append(env.reward_manager._step_reward[:, i].clone())
    finally:
        env.close()
    return "".join(f"{name} = {_hash(chunks)}\n" for name, chunks in records.items())


def take_photos(only: str = "") -> dict[str, str]:
    """All config photos; behaviour photos only for task ids containing `only`."""
    ids = task_ids()
    photos = {"tasks.txt": "\n".join(ids) + "\n", "patches.txt": patches_photo()}
    for task_id in ids:
        photos[f"config/{task_id}.txt"] = config_photo(task_id)
    for task_id in [t for t in ids if only in t]:
        try:
            photos[f"behaviour/{task_id}.txt"] = behaviour_photo(task_id)
        except Exception as exc:
            photos[f"behaviour/{task_id}.txt"] = f"ERROR {type(exc).__name__}: {exc}\n"
    return photos


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("save", "check"))
    parser.add_argument("--only", default="", help="check: simulate only task ids containing this text")
    args = parser.parse_args()
    command = args.command
    if args.only and command == "save":
        parser.error("--only is for check; a baseline needs every task")

    photos = take_photos(args.only)
    if command == "save":
        for name, text in photos.items():
            (BASELINE / name).parent.mkdir(parents=True, exist_ok=True)
            (BASELINE / name).write_text(text)
        errors = [name for name, text in photos.items() if text.startswith("ERROR")]
        print(f"Saved {len(photos)} photos to {BASELINE} ({len(errors)} tasks failed to step: {errors})")
        return 1 if errors else 0

    saved = {str(p.relative_to(BASELINE)): p for p in BASELINE.rglob("*.txt")}
    if not saved:
        print("No baseline. Run `save` on the pre-change code first.")
        return 2
    if args.only:
        saved = {n: p for n, p in saved.items() if not n.startswith("behaviour/") or args.only in n}
        if not any(n.startswith("behaviour/") for n in photos):
            print(f"No task id contains {args.only!r}.")
            return 2
    changed = sorted(
        name
        for name in saved.keys() | photos.keys()
        if name not in saved or name not in photos or saved[name].read_text() != photos[name]
    )
    for name in changed[:10]:
        before = saved[name].read_text().splitlines() if name in saved else []
        after = photos.get(name, "").splitlines()
        diff = list(difflib.unified_diff(before, after, f"before/{name}", f"after/{name}", lineterm="", n=0))
        print("\n".join(diff[:30]))
    if changed:
        print(f"\nCHANGED: {len(changed)} of {len(photos)} photos differ: {changed[:10]}")
        return 1
    print(f"IDENTICAL: all {len(photos)} photos match the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
