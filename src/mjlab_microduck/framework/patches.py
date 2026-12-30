"""Every patch applied to mjlab and rsl_rl. Importing this module applies them."""

import os

import torch
from mjlab.envs.mdp.actions import JointPositionAction as _JointAction
from mjlab.managers.reward_manager import RewardManager as _RewardManager
from mjlab.rl import exporter_utils as _exporter_utils
from rsl_rl.algorithms.ppo import PPO as _PPO

from mjlab_microduck.core import layout as _layout

# ---------------------------------------------------------------------------
# Patch 1: RewardManager.compute — sanitize NaN rewards before they enter the
# PPO buffer.  mjlab computes rewards BEFORE resetting environments, so any
# reward term operating on a NaN physics state returns NaN.  That NaN
# propagates: NaN reward → NaN advantage → NaN loss → NaN gradient →
# NaN/negative std → crash in torch.normal on the next mini-batch.
# ---------------------------------------------------------------------------
_orig_reward_compute = _RewardManager.compute


def _nan_safe_reward_compute(self, dt: float) -> torch.Tensor:
    result = _orig_reward_compute(self, dt)
    # _episode_sums is updated inside compute() before nan_to_num can act.
    # Sanitize in-place so per-term metrics don't show NaN.
    for key in self._episode_sums:
        torch.nan_to_num_(self._episode_sums[key], nan=0.0)
    return torch.nan_to_num(result, nan=0.0)


_RewardManager.compute = _nan_safe_reward_compute


# ---------------------------------------------------------------------------
# Patch 2: PPO.compute_returns — sanitize advantages before normalization.
# At a sudden curriculum step (e.g. reward weight ×2.5) the value function is
# badly wrong: all TD errors shift by the same amount, std(advantages) → tiny,
# and (A − mean) / (std + 1e-8) → huge.  That blows up the gradient for std,
# which the optimizer then pushes below zero.  Zeroing NaN/Inf advantages
# before normalization keeps them in a safe range.
# ---------------------------------------------------------------------------
_orig_compute_returns = _PPO.compute_returns


def _safe_compute_returns(self, obs) -> None:
    _orig_compute_returns(self, obs)
    st = self.storage
    torch.nan_to_num_(st.advantages, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nan_to_num_(st.returns, nan=0.0, posinf=0.0, neginf=0.0)


_PPO.compute_returns = _safe_compute_returns


# Patch 3 (ActorCritic._update_distribution std-clamp) was REMOVED in the mjlab
# 1.3.0 migration: rsl_rl 5.0.1 refactored the policy (no ActorCritic class; the
# distribution now lives in rsl_rl.modules.distribution). It was a defensive
# band-aid against std going negative/NaN (microban runs fine without it). If
# std-blowup recurs under 1.3.0, reinstate it against the new GaussianDistribution.

print("[mdp] Patches 1-2 active: NaN-safe reward/advantage")


# ---------------------------------------------------------------------------
# Patch 4: exporter_utils.get_base_metadata — the new microduck model has
# passive joints (jaw linkage closed via equality constraints) that are part
# of the articulation but have no XML actuator.  The upstream exporter
# iterates robot.joint_names (16) and indexes joint_name_to_ctrl_id (14),
# crashing with KeyError on passive_*.  Filter passive joints out of the
# exported metadata so policies stay consistent with the 14-dim action space.
# ---------------------------------------------------------------------------


def _get_base_metadata_no_passive(env, run_path):
    robot = env.scene["robot"]
    joint_action = env.action_manager.get_term("joint_pos")
    assert isinstance(joint_action, _JointAction)
    full_names = list(robot.joint_names)
    keep_idx = [i for i, n in enumerate(full_names) if not n.startswith("passive_")]
    joint_names = [full_names[i] for i in keep_idx]
    joint_name_to_ctrl_id = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
    ctrl_ids = [joint_name_to_ctrl_id[n] for n in joint_names]
    stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids, 0]
    damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids, 2]
    default_jp = robot.data.default_joint_pos[0].cpu().tolist()
    return {
        "run_path": run_path,
        "joint_names": joint_names,
        "joint_stiffness": stiffness.tolist(),
        "joint_damping": damping.tolist(),
        "default_joint_pos": [default_jp[i] for i in keep_idx],
        "command_names": list(env.command_manager.active_terms),
        "observation_names": env.observation_manager.active_terms["actor"],
        "action_scale": joint_action._scale[0].cpu().tolist()
        if isinstance(joint_action._scale, torch.Tensor)
        else joint_action._scale,
    }


_exporter_utils.get_base_metadata = _get_base_metadata_no_passive


# Also patch the already-imported reference in the velocity task exporter.
try:
    from mjlab.tasks.velocity.rl import exporter as _vel_exporter  # noqa: E402

    if hasattr(_vel_exporter, "get_base_metadata"):
        _vel_exporter.get_base_metadata = _get_base_metadata_no_passive
except Exception:
    pass


print("[mdp] Patch 4 active: ONNX export filters passive_* joints")


# Patch 5: warm start. MjlabOnPolicyRunner.load restores env.common_step_counter
# (and rsl_rl restores the iteration) from the checkpoint so a RESUMED run keeps
# its curricula. A WARM START loads another task's weights into a new task —
# there the restored counter (e.g. 90 000 from a 3750-iter walk) would jump
# every step-based curriculum straight to its final stage (seen 2026-09-09:
# fell_over disabled and all protection costs at full weight in iteration 1).
# With MICRODUCK_WARM_START=1 the counters restart at 0 after loading (weights,
# normalizers and optimizer are kept). Forwarded into HF Jobs by tools/hf_jobs.py.
WARM_START_ENV = "MICRODUCK_WARM_START"


try:
    from mjlab.rl.runner import MjlabOnPolicyRunner as _MjlabRunner  # noqa: E402

    _orig_runner_load = _MjlabRunner.load

    def _load_with_warm_start(self, path, *args, **kwargs):
        infos = _orig_runner_load(self, path, *args, **kwargs)
        if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
            restored = self.env.unwrapped.common_step_counter
            self.env.unwrapped.common_step_counter = 0
            self.current_learning_iteration = 0
            print(
                f"[mdp] Patch 5: WARM START from {path} — common_step_counter "
                f"{restored} → 0, iteration → 0 (curricula restart; weights/normalizer/optimizer kept)"
            )
        return infos

    _MjlabRunner.load = _load_with_warm_start
    print("[mdp] Patch 5 active: MICRODUCK_WARM_START=1 restarts curricula after checkpoint load")
except Exception as _e:  # pragma: no cover
    print(f"[mdp] Patch 5 NOT applied ({_e!r})")


# Patch 6: legacy checkpoints (61-D obs -> 14 actions, before the 2026-12 mouth)
# into a 65 -> 15 env. Extended on load, function-preserving (legacy_ckpt.py):
# actor/critic inputs mapped per obs term (mouth columns get zero weights and a
# neutral normalizer), a zero mouth output row, Adam moments extended alike. The
# loaded policy therefore behaves exactly like the legacy one with the mouth
# held at HOME; checked numerically before loading. Resumes and warm starts
# (--agent.resume, --init-checkpoint, MICRODUCK_WARM_START=1) all go through here.
try:
    import tempfile as _tempfile

    _prev_runner_load = _MjlabRunner.load

    def _load_with_legacy_extension(self, path, *args, **kwargs):
        from mjlab_microduck.framework import legacy_ckpt as _lc

        if not os.path.isfile(str(path)):
            return _prev_runner_load(self, path, *args, **kwargs)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "actor_state_dict" not in ck:
            return _prev_runner_load(self, path, *args, **kwargs)
        om = self.env.unwrapped.observation_manager

        def _groups_map(groups):
            dim, index = 0, []
            for g in groups:
                names = list(om.active_terms[g])
                dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim[g]]
                gdim, gidx = _lc.group_legacy_index(names, dims)
                index += [dim + i for i in gidx]
                dim += gdim
            return dim, index

        a_groups = list(self.alg.actor.obs_groups)
        a_dim, _ = _groups_map(a_groups)
        if not (_lc.is_legacy_actor(ck["actor_state_dict"]) and a_dim == _layout.OBS_LEN):
            return _prev_runner_load(self, path, *args, **kwargs)
        a_dim, a_idx = _groups_map(a_groups)
        assert a_idx == _layout.legacy_obs_index(), "actor obs terms do not follow layout.py"
        c_dim, c_idx = _groups_map(list(self.alg.critic.obs_groups))
        c_old = ck["critic_state_dict"]["mlp.0.weight"].shape[1]
        if len(c_idx) != c_old:
            raise ValueError(
                f"legacy critic has {c_old} inputs, the mouth-less mapping of this env's critic gives "
                f"{len(c_idx)}: the critic obs terms changed beyond the mouth"
            )
        out_idx = _layout.legacy_action_index()
        new = dict(ck)
        new["actor_state_dict"] = _lc.extend_state_dict(
            ck["actor_state_dict"], a_dim, a_idx, _layout.ACTION_LEN, out_idx
        )
        new["critic_state_dict"] = _lc.extend_state_dict(ck["critic_state_dict"], c_dim, c_idx)
        ea = _lc.verify_extension(ck["actor_state_dict"], new["actor_state_dict"], a_idx, out_idx)
        ec = _lc.verify_extension(ck["critic_state_dict"], new["critic_state_dict"], c_idx, None)
        assert ea < 1e-4 and ec < 1e-4, (ea, ec)
        if "optimizer_state_dict" in ck:
            maps = {
                tuple(ck["actor_state_dict"]["mlp.0.weight"].shape): lambda t: _lc._scatter_cols(t, a_dim, a_idx, 0.0),
                (_layout.LEGACY_ACTION_LEN, ck["actor_state_dict"]["mlp.6.weight"].shape[1]): lambda t: (
                    _lc._scatter_rows(t, _layout.ACTION_LEN, out_idx, 0.0)
                ),
                (_layout.LEGACY_ACTION_LEN,): lambda t: _lc._scatter_rows(t, _layout.ACTION_LEN, out_idx, 0.0),
                tuple(ck["critic_state_dict"]["mlp.0.weight"].shape): lambda t: _lc._scatter_cols(t, c_dim, c_idx, 0.0),
            }
            assert len(maps) == 4, "actor/critic parameter shapes collide: cannot map the Adam moments by shape"
            new["optimizer_state_dict"] = _lc.extend_optimizer_state(ck["optimizer_state_dict"], maps)
        tmp = _tempfile.NamedTemporaryFile(suffix="_mouth_extended.pt", delete=False)
        torch.save(new, tmp.name)
        print(
            f"[mdp] Patch 6: LEGACY checkpoint {path} (61->14) extended to {a_dim}->{_layout.ACTION_LEN} "
            f"(critic {c_old}->{c_dim}); function-preserving (max diff actor {ea:.1e}, critic {ec:.1e}); "
            "mouth inputs ignored, mouth action 0 at start"
        )
        return _prev_runner_load(self, tmp.name, *args, **kwargs)

    _MjlabRunner.load = _load_with_legacy_extension
    print("[mdp] Patch 6 active: legacy 61->14 checkpoints are extended to the mouth layout on load")
except Exception as _e:  # pragma: no cover
    print(f"[mdp] Patch 6 NOT applied ({_e!r})")
