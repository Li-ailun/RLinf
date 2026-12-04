# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""OpenPI data configuration for the real 20D Galaxea R1 Pro."""

import dataclasses
import pathlib

from typing_extensions import override

import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory
from rlinf.models.embodiment.openpi.policies import r1pro_policy


@dataclasses.dataclass(frozen=True)
class LeRobotR1ProDataConfig(DataConfigFactory):
    """Configure absolute 20D R1 Pro data and its mixed delta-action mask."""

    use_delta_joint_actions: bool = True
    default_prompt: str | None = None

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "cam_high": "observation.images.cam_high",
                            "cam_left_wrist": "observation.images.cam_left_wrist",
                            "cam_right_wrist": "observation.images.cam_right_wrist",
                        },
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[r1pro_policy.R1ProInputs()],
            outputs=[r1pro_policy.R1ProOutputs()],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(7, -1, 7, -1, 4)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory(default_prompt=self.default_prompt)(
                model_config
            ),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotR1Pro16DDataConfig(LeRobotR1ProDataConfig):
    """Configure the original 16D R1 Pro left-arm-first data contract.

    Physical order is ``left_arm7, left_gripper, right_arm7, right_gripper``.
    Arm joints are represented as deltas during model training/inference, while
    both grippers stay absolute. The inverse transform restores absolute robot
    targets after sampling.
    """

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        base_config = self.create_base_config(assets_dirs, model_config)
        r1pro_policy.validate_native_16d_norm_stats(
            base_config.norm_stats,
            use_quantiles=base_config.use_quantile_norm,
            required_keys=("state", "actions"),
        )
        data_transforms = _transforms.Group(
            inputs=[r1pro_policy.R1ProInputs(state_dim=16, action_dim=16)],
            outputs=[r1pro_policy.R1ProOutputs(action_dim=16)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(7, -1, 7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        return dataclasses.replace(
            base_config,
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": ("observation.images.cam_left_wrist"),
                                "cam_right_wrist": (
                                    "observation.images.cam_right_wrist"
                                ),
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory(default_prompt=self.default_prompt)(
                model_config
            ),
            action_sequence_keys=("action",),
        )
