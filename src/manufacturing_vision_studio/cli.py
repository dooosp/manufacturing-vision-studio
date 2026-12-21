"""Small standard-library CLI for the local demo and evidence workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NoReturn

import uvicorn

from manufacturing_vision_studio.adapters import FreeCADExportAdapter, MVTecADAdapter
from manufacturing_vision_studio.config import Settings
from manufacturing_vision_studio.demo import seed_demo
from manufacturing_vision_studio.evidence import EvidenceService
from manufacturing_vision_studio.registry import CaseRegistry


def serve() -> NoReturn:
    parser = argparse.ArgumentParser(description="Run the loopback Manufacturing Vision Studio API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Remote binding is outside the supported local demo boundary")
    import os

    os.environ["MVS_DATA_DIR"] = str(args.data_dir)
    uvicorn.run(
        "manufacturing_vision_studio.api:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
    raise SystemExit(0)


def demo() -> None:
    parser = argparse.ArgumentParser(description="Seed deterministic synthetic inspection evidence")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    registry = CaseRegistry(Settings(data_dir=args.data_dir))
    detail = seed_demo(registry, reset=args.reset, seed=args.seed)
    print(json.dumps(detail, ensure_ascii=False, indent=2))


def evidence() -> None:
    parser = argparse.ArgumentParser(description="Export, verify, or import local evidence bundles")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("case_id")
    export_parser.add_argument("--expected-revision", type=int, required=True)
    export_parser.add_argument("--output", type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("bundle", type=Path)
    verify_parser.add_argument("--part-id")
    verify_parser.add_argument("--cad-revision")
    import_parser = subparsers.add_parser("import")
    import_parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    registry = CaseRegistry(Settings(data_dir=args.data_dir))
    service = EvidenceService(registry)
    if args.command == "export":
        result = service.export_case(
            args.case_id,
            expected_case_revision=args.expected_revision,
            destination=args.output,
        )
        output = result.as_dict()
    elif args.command == "verify":
        output = service.verify_bundle(
            args.bundle,
            expected_part_id=args.part_id,
            expected_cad_revision=args.cad_revision,
        ).as_dict()
    else:
        output = service.import_bundle(args.bundle).as_dict()
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


def _evaluate_mvtec() -> None:
    from .errors import MVSError
    from .mvtec_eval import evaluate

    experimental = sys.argv[1] == "experiment"
    parser = argparse.ArgumentParser(
        prog="mvs-mvtec experiment" if experimental else "mvs-mvtec eval",
        description="Compare the frozen v2 baseline with the experimental pose and patch model."
        if experimental
        else "Compare v1 and v2 on caller-supplied MVTec AD. No downloads.",
    )
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--categories", nargs="+", required=True)
    if experimental:
        parser.add_argument(
            "--candidate",
            choices=["v2.1", "v2.2", "v2.3", "v2.4", "v2.5", "v2.6"],
            default="v2.1",
            help="Compare each version to its predecessor, including v2.6 relief checks",
        )
        parser.add_argument("--phase", choices=["development", "regression"], required=True)
    else:
        parser.add_argument(
            "--check-only", action="store_true", help="Verify inputs and masks without inference"
        )
    parser.add_argument(
        "--output", type=Path, help="New JSON file outside the dataset and source tree"
    )
    parser.add_argument("--acknowledge-noncommercial-license", action="store_true", required=True)
    args = parser.parse_args(sys.argv[2:])
    try:
        adapter = MVTecADAdapter(
            args.dataset_root,
            noncommercial_license_acknowledged=args.acknowledge_noncommercial_license,
        )
        source_tree = Path(__file__).resolve().parents[2]
        if adapter.root.is_relative_to(source_tree):
            parser.error("Evaluation requires an external dataset directory")
        path = args.output
        if path is not None:
            resolved = path.resolve()
            if (
                resolved.is_relative_to(adapter.root)
                or resolved.is_relative_to(source_tree)
                or path.exists()
                or path.is_symlink()
                or not path.parent.is_dir()
            ):
                parser.error("Output must be a new external file in an existing directory")
        if experimental:
            from .experimental.benchmark import experiment

            if args.candidate == "v2.6":
                from .experimental.relief_study import study as relief_study

                report = relief_study(adapter, args.categories, args.phase)
            elif args.candidate == "v2.5":
                from .experimental.thread_study import study as thread_study

                report = thread_study(adapter, args.categories, args.phase)
            elif args.candidate == "v2.4":
                from .experimental.context_study import study as context_study

                report = context_study(adapter, args.categories, args.phase)
            elif args.candidate == "v2.3":
                from .experimental.scratch_study import study as scratch_study

                report = scratch_study(adapter, args.categories, args.phase)
            elif args.candidate == "v2.2":
                from .experimental.screw_study import study

                report = study(adapter, args.categories, args.phase)
            else:
                report = experiment(adapter, args.categories, args.phase)
        else:
            report = evaluate(adapter, args.categories, check_only=args.check_only)
        data = json.dumps(report, allow_nan=False, indent=2)
        if path is None:
            print(data)
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data + "\n")
            print(
                json.dumps(
                    {
                        "mode": report["mode"],
                        "categories": len(report["categories"]),
                        "output": str(path),
                    }
                )
            )
    except (MVSError, OSError) as exc:
        parser.error(str(exc))


def mvtec() -> None:
    if sys.argv[1:2] in (["eval"], ["experiment"]):
        _evaluate_mvtec()
        return
    parser = argparse.ArgumentParser(
        description="Validate a caller-provided non-commercial MVTec AD dataset"
    )
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("category")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--acknowledge-noncommercial-license", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_noncommercial_license:
        parser.error("--acknowledge-noncommercial-license is required")
    summary = MVTecADAdapter(
        args.dataset_root,
        noncommercial_license_acknowledged=True,
    ).scan(args.category, split=args.split, max_samples=args.max_samples)
    print(json.dumps(summary.as_dict(), ensure_ascii=False, indent=2))


def freecad() -> None:
    parser = argparse.ArgumentParser(description="Validate or import an inert FreeCAD export")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("source_root", type=Path)
    validate_parser.add_argument("--manifest", default="freecad-export-adapter-manifest.json")
    import_parser = subparsers.add_parser("import-reference")
    import_parser.add_argument("case_id")
    import_parser.add_argument("source_root", type=Path)
    import_parser.add_argument("--manifest", default="freecad-export-adapter-manifest.json")
    import_parser.add_argument("--expected-revision", type=int, required=True)
    args = parser.parse_args()
    settings = Settings(data_dir=args.data_dir)
    adapter = FreeCADExportAdapter(settings)
    if args.command == "validate":
        output = adapter.validate(
            args.source_root,
            manifest_relative_path=args.manifest,
        ).as_dict()
    else:
        output = adapter.import_reference(
            CaseRegistry(settings),
            args.case_id,
            args.source_root,
            expected_case_revision=args.expected_revision,
            manifest_relative_path=args.manifest,
        )
    print(json.dumps(output, ensure_ascii=False, indent=2))
