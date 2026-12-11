# Third-Party Notices

`assets/robot/` redistributes the pinned robot URDF and the meshes it references
under the upstream licenses listed below. `scripts/fetch_assets.sh` and
`scripts/prepare_assets.py` re-fetch and verify the same files against
`assets.lock.json`. The generated USD files under `generated/` are not
redistributed. The following notices apply to the redistributed content.

## UMI-on-Legs

- Project: UMI on Legs — Making Manipulation Policies Mobile with
  Manipulation-Centric Whole-body Controllers (CoRL 2024)
- Repository: https://github.com/real-stanford/umi-on-legs
- Pinned commit: `d75c9c182d8044dadf53043612da2ffbf1936a97`
- Asset used: `mani-centric-wbc/resources/robots/go2_arx5/go2_arx5_finray_x85_z94.urdf`
  and its referenced meshes
- License: MIT
- Copyright: Copyright (c) 2024 Huy Ha, Yihuai Gao

## Unitree Go2 description

- Repository: https://github.com/unitreerobotics/unitree_ros
- Content: Go2 URDF and DAE meshes under `robots/go2_description/`
- License: BSD 3-Clause
- Copyright: Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD.
  ("Unitree Robotics")

## ARX5 meshes

- Repository: https://github.com/real-stanford/arx5-sdk
- Content: ARX5/X5 STL and OBJ meshes used by the combined UMI-on-Legs URDF
- License: MIT
- Copyright: Copyright (c) 2024 Yihuai Gao

## NVIDIA Isaac Sim

- Isaac Sim 5.1 is installed locally and is **not** redistributed by this
  sandbox. Use is governed by the NVIDIA Isaac Sim license agreement.
- Running headless requires `OMNI_KIT_ACCEPT_EULA=YES`.
