#!/usr/bin/env python3
"""GPU end-to-end smoke test: convert if needed, render two poses, assert outputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "assets.lock.json").read_text(encoding="utf-8"))
EXPECTED_JOINTS = set(LOCK["verified_structure"]["actuated_joints"])


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="physical nvidia-smi GPU index")
    parser.add_argument("--force-convert", action="store_true")
    args = parser.parse_args()

    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        print("ERROR: export OMNI_KIT_ACCEPT_EULA=YES before running Isaac Sim.", file=sys.stderr)
        return 2

    usd = ROOT / "generated/go2_arx5_robot.usd"
    if args.force_convert or not usd.is_file():
        run([sys.executable, "scripts/convert_urdf.py", "--gpu", str(args.gpu)])

    outputs = []
    for pose, camera, stem in (
        ("neutral_stand", "iso", "smoke_neutral"),
        ("arm_raised", "iso_tall", "smoke_arm"),
    ):
        png = ROOT / f"output/{stem}.png"
        report = ROOT / f"output/{stem}.json"
        run(
            [
                sys.executable,
                "app.py",
                "--gpu",
                str(args.gpu),
                "--pose",
                pose,
                "--camera",
                camera,
                "--screenshot",
                str(png),
                "--report",
                str(report),
            ]
        )
        outputs.append((pose, png, report))

    images = []
    for pose, png, report in outputs:
        if not png.is_file():
            raise AssertionError(f"missing screenshot: {png}")
        image = np.asarray(Image.open(png).convert("RGB"))
        if image.shape != (720, 1280, 3):
            raise AssertionError(f"{pose}: unexpected image shape {image.shape}")
        if image.std() <= 5.0:
            raise AssertionError(f"{pose}: image looks flat (std={image.std():.2f})")
        if int(image.max()) - int(image.min()) <= 30:
            raise AssertionError(f"{pose}: image has low contrast")

        data = json.loads(report.read_text(encoding="utf-8"))
        if data["num_dof"] != 18:
            raise AssertionError(f"{pose}: expected 18 DOF, got {data['num_dof']}")
        if set(data["dof_names"]) != EXPECTED_JOINTS:
            delta = sorted(set(data["dof_names"]) ^ EXPECTED_JOINTS)
            raise AssertionError(f"{pose}: joint set mismatch: {delta}")
        if data["image"] is None:
            raise AssertionError(f"{pose}: report has no image stats")
        for name, target in data["target_positions"].items():
            actual = data["actual_positions"][name]
            if abs(actual - target) >= 0.2:
                raise AssertionError(f"{pose}: {name} target={target:.3f} actual={actual:.3f}")
        images.append(image.astype(np.float32))

    diff = float(np.abs(images[0] - images[1]).mean())
    if diff <= 1.0:
        raise AssertionError(f"poses rendered identically (mean abs diff={diff:.2f})")
    print(f"PASS: 18 DOF, two distinct renders, mean abs diff={diff:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
