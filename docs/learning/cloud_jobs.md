# Running training jobs on Hugging Face

Short checklist for not spending the budget blindly. The examples train the
[dancing duck](dance.md). Run everything from the repo root.

## Once

1. Add credits at <https://huggingface.co/settings/billing> (done in the browser).
2. Create a **Write** token at <https://huggingface.co/settings/tokens>. If a job is refused for
   permissions, make a fine-grained token with **Jobs** enabled.
3. Log in from the terminal (the browser login doesn't count) and check:
   ```bash
   uv run hf auth login
   uv run hf auth whoami
   ```
4. Check which W&B account this Mac uses, since the job gets its key. On 2026-12-27 it was
   `camilo-ramirez-olx-`, which looks like a work space. To use another account in the current
   terminal only, paste its key at this silent prompt:
   ```bash
   read -rs WANDB_API_KEY && export WANDB_API_KEY
   ```

Never paste tokens into a chat or a file here. The job uploads every file git doesn't ignore,
including `.env`.

## 1. Short test run (at most about $0.40)

```bash
uv run train Mjlab-Dance-Flat-MicroDuck \
  --env.scene.num-envs 4096 --agent.max_iterations 50 \
  --hf-jobs --timeout 30m --run-name duck-dance-smoke
```

Check that it starts, shows up in W&B and reports `Steps per second`.

## 2. Price the long run

For 4096 robots, 3000 iterations on the default GPU ($0.80/h):

**cost in dollars ≈ 65,500 ÷ steps per second**, plus a little for startup.

## 3. Long run

```bash
uv run train Mjlab-Dance-Flat-MicroDuck \
  --env.scene.num-envs 4096 --agent.max_iterations 3000 \
  --hf-jobs --timeout <estimate-plus-margin> --run-name duck-dance
```

Always set `--timeout`: the default is 12 hours, up to $9.60.

## 4. Watch it

- Graphs: open the W&B link printed in the job logs.
- Terminal: `uv run hf jobs logs -f <job-id>`

Don't judge by the loss. In PPO the data changes as the policy changes, so it needn't go down.

| Metric | Good sign | Perfect |
|---|---|---|
| `mean_episode_length` | rising (falls less) | 1000 |
| `dance_legs` | rising | 4 |
| `dance_head` | rising | 3 |

## 5. When to stop

- **Not learning:** episode length stays flat for a few hundred iterations.
- **Just standing:** episode length is near 1000, but `dance_legs` stays around 1.6 and
  `dance_head` around 1.25.
- **Not a reason:** small dips at iterations 500, 750, 1000, 1250 and 1500, where the penalty for
  jerky movement gets stricter.

There is no earlier successful run to compare with, so judge the first one by its trend.

```bash
uv run hf jobs ps                 # running jobs and their ids
uv run hf jobs cancel <job-id>    # stop the job and the billing
```

**Ctrl+C only stops the log display.** The job keeps running and billing.

## 6. Get the results

Checkpoints are saved every 250 iterations to your private repo `<you>/<run-name>`, so stopping
keeps them.

```bash
uv run hf download <you>/duck-dance --local-dir logs/cloud/duck-dance
```

A job that finished also has `exported/policy.onnx`
([play it](dance.md#step-2-train)). For a stopped job, export the checkpoint with the highest
number yourself:

```bash
uv run scripts/export.py Mjlab-Dance-Flat-MicroDuck \
  --checkpoint-file logs/cloud/duck-dance/dance/<run>/model_<N>.pt \
  --num-envs 1 --device cpu --onnx-file policies/dance.onnx
```

To continue a stopped run, add these to the long-run command. `max_iterations` then counts the
**additional** iterations.

```bash
--agent.resume True --wandb-run-path <entity>/mjlab_microduck/<run-id> \
--wandb-checkpoint-name model_<N>.pt
```
