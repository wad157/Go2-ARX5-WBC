#!/usr/bin/env python3
"""Convert the staged Go2+ARX5 URDF to a self-contained USD with Isaac Sim 5.1."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpu_guard import GpuError, activate, select_gpu  # noqa: E402

URDF_PATH = ROOT / "assets/robot/go2_arx5.urdf"
LOCK_PATH = ROOT / "assets.lock.json"
IMPORT_CONFIG_PATH = ROOT / "configs/import.json"
OUT_USD = ROOT / "generated/go2_arx5_robot.usd"
REPORT_PATH = ROOT / "generated/convert_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="physical nvidia-smi GPU index")
    parser.add_argument("--force", action="store_true", help="reconvert even if the USD exists")
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--min-free-mib", type=int, default=10_240)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        print("ERROR: set OMNI_KIT_ACCEPT_EULA=YES before running Isaac Sim.", file=sys.stderr)
        return 2
    if not URDF_PATH.is_file():
        print(f"ERROR: staged URDF missing: {URDF_PATH}", file=sys.stderr)
        print("Run scripts/fetch_assets.sh and scripts/prepare_assets.py first.", file=sys.stderr)
        return 2

    try:
        gpu = select_gpu(args.gpu, args.min_free_mib, args.allow_busy_gpu)
        activate(args.gpu)
    except GpuError as exc:
        print(f"ERROR: GPU preflight failed: {exc}", file=sys.stderr)
        return 2

    OUT_USD.parent.mkdir(parents=True, exist_ok=True)
    if OUT_USD.exists() and not args.force:
        print(f"{OUT_USD.relative_to(ROOT)} already exists; pass --force to reconvert")
        return 0
    if OUT_USD.exists():
        OUT_USD.unlink()
    for stale in OUT_USD.parent.glob("*.tmp.usd"):
        stale.unlink()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    expected_joints = set(lock["verified_structure"]["actuated_joints"])
    import_settings = json.loads(IMPORT_CONFIG_PATH.read_text(encoding="utf-8"))

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "active_gpu": 0,
            "physics_gpu": 0,
            "max_gpu_count": 1,
            "create_new_stage": True,
        }
    )

    try:
        import omni.kit.commands
        from pxr import Usd, UsdGeom, UsdPhysics

        status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        if not status:
            print("ERROR: URDFCreateImportConfig failed", file=sys.stderr)
            return 1

        applied = {}
        for key, value in import_settings.items():
            if hasattr(import_config, key):
                setattr(import_config, key, value)
                applied[key] = value
            else:
                print(f"warning: ImportConfig has no attribute {key!r}; skipped")

        result = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(URDF_PATH),
            import_config=import_config,
            dest_path=str(OUT_USD),
            get_articulation_root=False,
        )
        print(f"URDF import result: {result}")
        app.update()

        if not OUT_USD.is_file():
            print(f"ERROR: importer did not create {OUT_USD}", file=sys.stderr)
            return 1

        stage = Usd.Stage.Open(str(OUT_USD))
        if stage is None:
            print(f"ERROR: could not open {OUT_USD}", file=sys.stderr)
            return 1
        default_prim = stage.GetDefaultPrim()
        root = default_prim if default_prim and default_prim.IsValid() else stage.GetPseudoRoot()

        revolute = []
        meshes = []
        unresolved = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdPhysics.RevoluteJoint):
                revolute.append(prim.GetName())
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                if not points or not counts:
                    unresolved.append(str(prim.GetPath()))
                meshes.append(
                    {
                        "path": str(prim.GetPath()),
                        "points": len(points or []),
                        "faces": len(counts or []),
                    }
                )

        missing = sorted(expected_joints - set(revolute))
        extra = sorted(set(revolute) - expected_joints)
        report = {
            "gpu": gpu,
            "urdf": str(URDF_PATH.relative_to(ROOT)),
            "usd": str(OUT_USD.relative_to(ROOT)),
            "default_prim": str(root.GetPath()),
            "import_config": applied,
            "revolute_joints": sorted(revolute),
            "revolute_count": len(revolute),
            "missing_actuated_joints": missing,
            "extra_revolute_joints": extra,
            "mesh_count": len(meshes),
            "total_faces": sum(mesh["faces"] for mesh in meshes),
            "unresolved_meshes": unresolved,
            "meshes": meshes,
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"USD: {OUT_USD.relative_to(ROOT)} | "
            f"revolute={len(revolute)} | meshes={len(meshes)} | "
            f"faces={report['total_faces']} | unresolved={len(unresolved)}"
        )
        print(f"Report: {REPORT_PATH.relative_to(ROOT)}")

        ok = len(revolute) == len(expected_joints) and not missing and not extra and not unresolved
        if not ok:
            print("ERROR: conversion validation failed; see the report.", file=sys.stderr)
            return 1
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
