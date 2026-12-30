"""CPU MuJoCo rehearsal of the deployment, run by ``scripts/infer_policy.py``.

Keep this package free of torch and mjlab: it must start on machines and paths
where loading them is unwanted.
"""
