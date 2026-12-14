
"""Development environments for revised PPO experiments."""

import numpy as np

from multiclimate_optimization_core import (
    MultiClimateSharedWaterEnv,
    MAX_FIELD_IRRIGATION,
)


MODES = (
    "D40",
    "D60",
    "Adapted",
    "Flexible",
)

CLIMATE_PROFILES = {
    "Cotonou": (0.50, 0.50, 0.50, 0.50),
    "Niamey": (0.40, 0.35, 0.25, 0.55),
    "Tunis": (0.60, 0.60, 0.60, 0.60),
}


class RevisedPPOEnv(MultiClimateSharedWaterEnv):

    def __init__(
        self,
        *args,
        mode="D40",
        **kwargs,
    ):

        if mode not in MODES:
            raise ValueError(
                f"Unknown environment mode: {mode}"
            )

        self.mode = mode

        super().__init__(*args, **kwargs)

    def get_threshold(self, model):

        if self.mode == "D40":
            return 0.40

        if self.mode == "D60":
            return 0.60

        if self.mode == "Flexible":
            return 0.0

        stage = float(
            model._init_cond.growth_stage
        )

        if stage not in (1, 2, 3, 4):
            raise RuntimeError(
                f"Invalid active growth stage: {stage}"
            )

        profile = CLIMATE_PROFILES[
            self.current_climate
        ]

        return profile[int(stage) - 1]

    def _get_field_request(self, model):

        if not self._is_crop_active(model):
            return 0.0

        state = model._init_cond

        depletion = float(state.depletion)
        taw = float(state.taw)

        if not np.isfinite(depletion):
            raise RuntimeError(
                "Non-finite soil depletion."
            )

        if not np.isfinite(taw):
            raise RuntimeError(
                "Non-finite total available water."
            )

        if taw <= 1e-9 or depletion <= 0.0:
            return 0.0

        admissible = min(
            depletion,
            MAX_FIELD_IRRIGATION,
        )

        if self.mode == "Flexible":
            return float(admissible)

        threshold = self.get_threshold(model)

        depletion_ratio = depletion / taw

        if depletion_ratio >= threshold:
            return float(admissible)

        return 0.0
