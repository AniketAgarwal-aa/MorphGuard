#!/usr/bin/env python3
"""
Private Local User Acceptance Runner for MorphGuard V3.2.

Evaluates user-supplied genuine and manipulated images locally without storing
copies or exposing private facial images in public logs or Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morphguard.inference.hosted_models import get_model_metadata, resolve_model_artifact
from morphguard.inference.service import InferenceService, load_joblib_model, load_pytorch_model


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_acceptance(
    genuine_paths: list[Path],
    faceswap_paths: list[Path],
    model_name: str = "combined_svm",
    all_models: bool = False,
    output_path: Path | None = None,
) -> int:
    meta = get_model_metadata(model_name) or {}
    thresh = float(meta.get("calibrated_threshold", 0.0051))
    fk = "combined" if meta.get("feature_key", "X") == "X" else meta.get("feature_key", "combined")
    adapter = load_joblib_model(resolve_model_artifact(model_name), feature_key=fk, threshold=thresh)
    svc = InferenceService(model=adapter, threshold=thresh)

    records = []
    genuine_passed = True

    cases = [("GENUINE", p) for p in genuine_paths] + [("AI_FACE_SWAPPED", p) for p in faceswap_paths]
    for expected, path in cases:
        if not path.exists():
            print(f"[MISSING] {expected}: {path}")
            records.append({"label": expected, "filename": path.name, "status": "MISSING"})
            if expected == "GENUINE":
                genuine_passed = False
            continue

        file_hash = sha256_file(path)
        res = svc.analyse(path)
        pred = res.get("state")
        prob = res.get("morph_probability")
        q = res.get("quality", {})
        match = (pred == "GENUINE") if expected == "GENUINE" else None
        if expected == "GENUINE" and pred != "GENUINE":
            genuine_passed = False

        rec = {
            "expected_provenance": expected,
            "filename": path.name,
            "sha256_prefix": file_hash[:16],
            "model": model_name,
            "predicted_state": pred,
            "morph_probability": prob,
            "decision_threshold": thresh,
            "quality_suitable": q.get("suitable"),
            "quality_warnings": q.get("warnings", []),
            "face_count": res.get("face_count", 0),
            "genuine_gate_pass": match,
        }
        records.append(rec)
        print(
            f"[{expected:<15}] {path.name} -> state={pred} | P(morph)={prob:.4f} | "
            f"tau*={thresh:.4f} | quality_ok={q.get('suitable')} | sha256={file_hash[:12]}"
        )

    if all_models:
        reg = json.loads((ROOT / "models/metadata/model_registry.json").read_text(encoding="utf-8"))
        for m in reg["models"]:
            m_name = m["model_name"]
            m_thresh = float(m["calibrated_threshold"])
            m_fk = "combined" if m.get("feature_key") == "X" else m.get("feature_key", "combined")
            art = resolve_model_artifact(m_name)
            m_adapter = (
                load_joblib_model(art, feature_key=m_fk, threshold=m_thresh)
                if m["framework"] == "scikit-learn"
                else load_pytorch_model(art, architecture=m_name, threshold=m_thresh)
            )
            m_svc = InferenceService(model=m_adapter, threshold=m_thresh)
            outs = [m_svc.analyse(p).get("state") if p.exists() else "MISSING" for _, p in cases]
            print(f"  Model {m_name:<23} (tau*={m_thresh:.4f}): {outs}")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "primary_model": model_name,
            "genuine_acceptance_passed": genuine_passed,
            "face_swap_scope_note": (
                "AI face-swapping is outside the validated training scope of MONOT/ONOT "
                "morph-attack detection models."
            ),
            "results": records,
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved private acceptance report to: {output_path}")

    return 0 if genuine_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run private local user acceptance checks.")
    parser.add_argument("--genuine", nargs="+", required=True, help="Paths to genuine portrait images")
    parser.add_argument("--faceswap", nargs="*", default=[], help="Paths to AI face-swapped images")
    parser.add_argument("--model", default="combined_svm", help="Primary model identifier")
    parser.add_argument("--all-models", action="store_true", help="Evaluate all 21 models")
    parser.add_argument(
        "--output",
        default=str(ROOT / "reports/private/user_acceptance_report.json"),
        help="Private output JSON path (ignored by Git)",
    )
    args = parser.parse_args()
    return run_acceptance(
        [Path(p) for p in args.genuine],
        [Path(p) for p in args.faceswap],
        model_name=args.model,
        all_models=args.all_models,
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    raise SystemExit(main())
