#!/usr/bin/env python3
"""Stage the pinned Go2+ARX5 URDF and only the meshes it references.

The upstream URDF references meshes relative to the `mani-centric-wbc/` root,
e.g. `resources/robots/go2_description/dae/base.dae`. We reproduce the layout
the URDF importer checks first:

    assets/robot/go2_arx5.urdf
    assets/robot/resources/robots/...

so conversion does not depend on the current working directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "assets.lock.json"
SRC_REPO = ROOT / "assets/source/umi-on-legs"
SRC_MANI = SRC_REPO / "mani-centric-wbc"
STAGE = ROOT / "assets/robot"
STAGED_URDF = STAGE / "go2_arx5.urdf"

MESH_PREFIX = "resources/robots/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_triplet(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    if text is None:
        return default
    values = tuple(float(part) for part in text.split())
    if len(values) != 3:
        raise ValueError(f"expected 3 values, got {text!r}")
    return values


def float_lists_close(left, right, tol: float = 1e-9) -> bool:
    return len(left) == len(right) and all(math.isclose(a, b, abs_tol=tol) for a, b in zip(left, right))


def parse_urdf(urdf_path: Path) -> tuple[ET.Element, list[str], list[str]]:
    root = ET.parse(urdf_path).getroot()
    mesh_refs = [mesh.get("filename") for mesh in root.iter("mesh") if mesh.get("filename")]
    return root, mesh_refs, sorted(set(mesh_refs))


def verify_structure(root: ET.Element, expected: dict) -> dict:
    links = root.findall("link")
    joints = root.findall("joint")
    joint_types = {}
    for joint in joints:
        joint_type = joint.get("type")
        joint_types[joint_type] = joint_types.get(joint_type, 0) + 1

    actuated = [joint.get("name") for joint in joints if joint.get("type") != "fixed"]
    mount_joint = next((joint for joint in joints if joint.get("name") == expected["mount"]["joint"]), None)
    if mount_joint is None:
        raise ValueError(f"missing mount joint {expected['mount']['joint']!r}")
    origin = mount_joint.find("origin")
    mount_xyz = parse_triplet(origin.get("xyz") if origin is not None else None)
    mount_rpy = parse_triplet(origin.get("rpy") if origin is not None else None)

    structure = {
        "robot": root.get("name"),
        "links": len(links),
        "joints": len(joints),
        "revolute": joint_types.get("revolute", 0),
        "fixed": joint_types.get("fixed", 0),
        "actuated_joints": actuated,
        "mount": {
            "joint": mount_joint.get("name"),
            "type": mount_joint.get("type"),
            "parent": mount_joint.find("parent").get("link"),
            "child": mount_joint.find("child").get("link"),
            "xyz": list(mount_xyz),
            "rpy": list(mount_rpy),
        },
    }

    for key in ("robot", "links", "joints", "revolute", "fixed"):
        if structure[key] != expected[key]:
            raise ValueError(f"{key}: expected {expected[key]!r}, got {structure[key]!r}")
    if set(actuated) != set(expected["actuated_joints"]):
        raise ValueError("actuated joint set does not match assets.lock.json")
    if mount_joint.get("type") != expected["mount"]["type"]:
        raise ValueError("mount joint type does not match assets.lock.json")
    if mount_joint.find("parent").get("link") != expected["mount"]["parent"]:
        raise ValueError("mount parent does not match assets.lock.json")
    if mount_joint.find("child").get("link") != expected["mount"]["child"]:
        raise ValueError("mount child does not match assets.lock.json")
    if not float_lists_close(structure["mount"]["xyz"], expected["mount"]["xyz"]):
        raise ValueError("mount xyz does not match assets.lock.json")
    if not float_lists_close(structure["mount"]["rpy"], expected["mount"]["rpy"]):
        raise ValueError("mount rpy does not match assets.lock.json")

    return structure


def validate_mesh_refs(mesh_refs: list[str]) -> None:
    for ref in mesh_refs:
        if ref.startswith("package://"):
            raise ValueError(f"package:// mesh path is not supported here: {ref}")
        pure = PurePosixPath(ref)
        if pure.is_absolute():
            raise ValueError(f"absolute mesh path is not allowed: {ref}")
        if ".." in pure.parts:
            raise ValueError(f"mesh path escapes the asset root: {ref}")
        if not ref.startswith(MESH_PREFIX):
            raise ValueError(f"unexpected mesh path prefix: {ref}")
        source = SRC_MANI / ref
        if not source.is_file():
            raise FileNotFoundError(f"referenced mesh is missing upstream: {source}")


def stage_assets(urdf_source: Path, unique_meshes: list[str]) -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    shutil.copy2(urdf_source, STAGED_URDF)
    for ref in unique_meshes:
        destination = STAGE / ref
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC_MANI / ref, destination)
    license_source = SRC_REPO / "LICENSE"
    if license_source.is_file():
        shutil.copy2(license_source, STAGE / "UPSTREAM_LICENSE")


def update_lock(lock: dict, structure: dict, unique_meshes: list[str]) -> None:
    lock["urdf"]["sha256"] = sha256(STAGED_URDF)
    lock["urdf"]["bytes"] = STAGED_URDF.stat().st_size
    lock["meshes"] = [
        {
            "path": str((STAGE / ref).relative_to(ROOT)),
            "sha256": sha256(STAGE / ref),
            "bytes": (STAGE / ref).stat().st_size,
        }
        for ref in unique_meshes
    ]
    lock["verified_structure"] = structure
    LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


def verify_staged(lock: dict) -> None:
    if not STAGED_URDF.is_file():
        raise FileNotFoundError(f"staged URDF missing: {STAGED_URDF}")
    actual = sha256(STAGED_URDF)
    if actual != lock["urdf"]["sha256"]:
        raise ValueError(f"staged URDF hash mismatch: {actual}")
    for entry in lock["meshes"]:
        path = ROOT / entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"staged mesh missing: {path}")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"staged mesh hash mismatch: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify the staged assets against assets.lock.json without copying",
    )
    args = parser.parse_args()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    expected = lock["verified_structure"]
    urdf_source = SRC_REPO / lock["urdf"]["upstream_path"]

    if args.check_only:
        verify_staged(lock)
        print(f"OK: staged assets match {LOCK_PATH.relative_to(ROOT)}")
        return 0

    if not urdf_source.is_file():
        print(f"ERROR: upstream URDF missing: {urdf_source}", file=sys.stderr)
        print("Run scripts/fetch_assets.sh first.", file=sys.stderr)
        return 1

    actual_sha = sha256(urdf_source)
    if actual_sha != lock["urdf"]["sha256"]:
        print("ERROR: upstream URDF SHA-256 mismatch", file=sys.stderr)
        print(f"  expected: {lock['urdf']['sha256']}", file=sys.stderr)
        print(f"  actual:   {actual_sha}", file=sys.stderr)
        return 1

    urdf_root, mesh_refs, unique_meshes = parse_urdf(urdf_source)
    validate_mesh_refs(mesh_refs)
    structure = verify_structure(urdf_root, expected)
    stage_assets(urdf_source, unique_meshes)
    update_lock(lock, structure, unique_meshes)
    verify_staged(lock)

    print(f"Staged URDF: {STAGED_URDF.relative_to(ROOT)} ({lock['urdf']['bytes']} bytes)")
    print(f"Meshes: {len(unique_meshes)} unique files from {len(mesh_refs)} references")
    print(
        "Structure: "
        f"{structure['links']} links, {structure['joints']} joints "
        f"({structure['revolute']} revolute, {structure['fixed']} fixed)"
    )
    print(
        "Mount: "
        f"{structure['mount']['parent']} -> {structure['mount']['child']} "
        f"xyz={structure['mount']['xyz']}"
    )
    print(f"Updated {LOCK_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
