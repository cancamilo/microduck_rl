"""The PPO runner and its config, shared by every task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_microduck.framework.symmetry import PpoWithSymmetryCfg

NUM_STEPS_PER_ENV = 24


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


def ppo_runner_cfg(
    experiment_name: str,
    *,
    max_iterations: int,
    symmetry_cfg: dict | None = None,
    entropy_coef: float = 0.01,
    algorithm_cls: type[PpoWithSymmetryCfg] = PpoWithSymmetryCfg,
    **algorithm_kwargs,
) -> RslRlOnPolicyRunnerCfg:
    """The family's PPO setup; tasks differ only in the arguments.

    experiment_name is the logs/ directory and the wandb run suffix. Observation
    normalization is ON, so the normalizer must be baked into the ONNX (tools/export.py).
    """
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=algorithm_cls(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=entropy_coef,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            symmetry_cfg=symmetry_cfg,
            **algorithm_kwargs,
        ),
        wandb_project="mjlab_microduck",
        experiment_name=experiment_name,
        run_name=experiment_name,
        save_interval=250,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        max_iterations=max_iterations,
    )
