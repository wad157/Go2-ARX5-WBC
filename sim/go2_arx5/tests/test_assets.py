"""CPU-only checks for the staged Go2+ARX5 visualization assets."""

from __future__ import annotations

import hashlib
import json
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "assets.lock.json").read_text(encoding="utf-8"))
URDF_PATH = ROOT / "assets/robot/go2_arx5.urdf"
POSES = json.loads((ROOT / "configs/poses.json").read_text(encoding="utf-8"))
IMPORT_CONFIG = json.loads((ROOT / "configs/import.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Go2Arx5AssetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = ET.parse(URDF_PATH).getroot()
        cls.links = cls.root.findall("link")
        cls.joints = cls.root.findall("joint")

    def test_urdf_hash_and_size(self) -> None:
        self.assertTrue(URDF_PATH.is_file(), f"missing staged URDF: {URDF_PATH}")
        self.assertEqual(sha256(URDF_PATH), LOCK["urdf"]["sha256"])
        self.assertEqual(URDF_PATH.stat().st_size, LOCK["urdf"]["bytes"])

    def test_structure(self) -> None:
        expected = LOCK["verified_structure"]
        joint_types = {}
        for joint in self.joints:
            joint_type = joint.get("type")
            joint_types[joint_type] = joint_types.get(joint_type, 0) + 1

        self.assertEqual(self.root.get("name"), expected["robot"])
        self.assertEqual(len(self.links), expected["links"])
        self.assertEqual(len(self.joints), expected["joints"])
        self.assertEqual(joint_types.get("revolute", 0), expected["revolute"])
        self.assertEqual(joint_types.get("fixed", 0), expected["fixed"])

        actuated = {joint.get("name") for joint in self.joints if joint.get("type") != "fixed"}
        self.assertEqual(actuated, set(expected["actuated_joints"]))

        child_links = {joint.find("child").get("link") for joint in self.joints}
        parentless = [link.get("name") for link in self.links if link.get("name") not in child_links]
        self.assertEqual(parentless, ["base"])

    def test_arm_mount_transform(self) -> None:
        expected = LOCK["verified_structure"]["mount"]
        joint = next(joint for joint in self.joints if joint.get("name") == expected["joint"])
        origin = joint.find("origin")

        self.assertEqual(joint.get("type"), "fixed")
        self.assertEqual(joint.find("parent").get("link"), expected["parent"])
        self.assertEqual(joint.find("child").get("link"), expected["child"])
        xyz = [float(value) for value in origin.get("xyz").split()]
        rpy = [float(value) for value in origin.get("rpy").split()]
        for actual, wanted in zip(xyz + rpy, expected["xyz"] + expected["rpy"]):
            self.assertTrue(math.isclose(actual, wanted, abs_tol=1e-9), (actual, wanted))

    def test_meshes_exist_and_match_lock(self) -> None:
        refs = [mesh.get("filename") for mesh in self.root.iter("mesh") if mesh.get("filename")]
        unique = sorted(set(refs))
        self.assertEqual(len(refs), 29)
        self.assertEqual(len(unique), 16)
        self.assertEqual(len(LOCK["meshes"]), 16)

        locked = {entry["path"]: entry for entry in LOCK["meshes"]}
        for ref in unique:
            pure = PurePosixPath(ref)
            self.assertFalse(ref.startswith("package://"), ref)
            self.assertFalse(pure.is_absolute(), ref)
            self.assertNotIn("..", pure.parts, ref)
            self.assertTrue(ref.startswith("resources/robots/"), ref)

            staged = ROOT / "assets/robot" / ref
            self.assertTrue(staged.is_file(), f"missing staged mesh: {staged}")
            entry = locked[str(staged.relative_to(ROOT))]
            self.assertEqual(sha256(staged), entry["sha256"], ref)
            self.assertEqual(staged.stat().st_size, entry["bytes"], ref)

    def test_poses_are_valid(self) -> None:
        actuated = set(LOCK["verified_structure"]["actuated_joints"])
        limits = {}
        for joint in self.joints:
            if joint.get("type") != "revolute":
                continue
            limit = joint.find("limit")
            if limit is not None:
                limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))

        for pose_name, pose in POSES.items():
            self.assertEqual(set(pose), actuated, pose_name)
            for joint_name, value in pose.items():
                self.assertIn(joint_name, limits, f"{pose_name}: {joint_name} has no URDF limit")
                lower, upper = limits[joint_name]
                self.assertGreaterEqual(value, lower, f"{pose_name}: {joint_name}={value} below {lower}")
                self.assertLessEqual(value, upper, f"{pose_name}: {joint_name}={value} above {upper}")

    def test_import_config(self) -> None:
        for key in ("merge_fixed_joints", "fix_base", "self_collision", "create_physics_scene"):
            self.assertIn(key, IMPORT_CONFIG)
        self.assertTrue(IMPORT_CONFIG["merge_fixed_joints"])
        self.assertTrue(IMPORT_CONFIG["fix_base"])


if __name__ == "__main__":
    unittest.main()
