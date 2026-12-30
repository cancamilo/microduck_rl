#!/usr/bin/env python3
"""Simple script to run ONNX policy inference in MuJoCo with rendering.

The code lives in ``mjlab_microduck.deploy``; this is its entry point.
"""

from mjlab_microduck.deploy.app import main

# docs/learning/dance_explorer.ipynb still uses these through `import infer_policy`.
from mjlab_microduck.deploy.bam_sim import (
    BAM_DELAY_MAX_LAG,
    BAM_DELAY_MIN_LAG,
    BAM_KP_FW,
    BAM_VIN_MIN,
    BamCommandDelay,
    load_bam_model,
    load_mujoco_with_bam,
)
from mjlab_microduck.deploy.constants import DEFAULT_POSE_BY_NAME
from mjlab_microduck.deploy.inference import PolicyInference

if __name__ == "__main__":
    main()
