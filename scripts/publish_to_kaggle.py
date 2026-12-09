#!/usr/bin/env python3
"""
MorphGuard V3.2 — Kaggle Models Publisher
Publishes the verified 21-model package to Kaggle Models using official Kaggle APIs.

Safeguards:
- Strict authentication detection (KAGGLE_API_TOKEN, ~/.kaggle/kaggle.json, KAGGLE_USERNAME/KEY)
- Zero hardcoded username fallbacks (resolves actual authenticated Kaggle identity)
- Full local inventory & SHA-256 integrity verification before upload
- Dry-run mode (--dry-run) for pre-flight testing
- Zero secret leakage
"""

import os
import sys
import json
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).parents[1]

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def resolve_kaggle_identity():
    """
    Resolve authenticated Kaggle username from verified credentials.
    Returns (username, auth_source) or (None, None).
    Never infers username from GitHub or Hugging Face.
    """
    # 1. Check ~/.kaggle/kaggle.json
    k_json = Path.home() / ".kaggle/kaggle.json"
    if k_json.exists():
        try:
            data = json.loads(k_json.read_text(encoding="utf-8"))
            user = data.get("username")
            if user:
                return user, f"credentials file ({k_json})"
        except Exception:
            pass

    # 2. Check environment variables
    env_user = os.getenv("KAGGLE_USERNAME")
    env_key = os.getenv("KAGGLE_KEY")
    if env_user and env_key:
        return env_user, "environment variables (KAGGLE_USERNAME, KAGGLE_KEY)"

    # 3. Check kagglehub modern authentication (KAGGLE_API_TOKEN / kaggle auth login)
    try:
        import kagglehub
        if hasattr(kagglehub, "whoami"):
            info = kagglehub.whoami()
            if isinstance(info, dict) and info.get("username"):
                return info["username"], "kagglehub.whoami() (KAGGLE_API_TOKEN / stored auth)"
        from kagglehub.auth import get_kaggle_credentials
        creds = get_kaggle_credentials()
        if creds and getattr(creds, "username", None):
            return creds.username, "kagglehub.auth.get_kaggle_credentials()"
    except Exception:
        pass

    # 4. Check KaggleApi client authentication
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        user = api.config_values.get("username")
        if user:
            return user, "KaggleApi client session"
    except Exception:
        pass

    return None, None

def verify_package_integrity(export_dir: Path):
    """Verify all 21 models exist in the export directory with matching SHA-256 hashes."""
    manifest_path = export_dir / "kaggle_package_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}. Run scripts/prepare_kaggle_package.py first.")
    
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest.get("models", [])
    if len(models) != 21:
        raise ValueError(f"Expected 21 models in package manifest, found {len(models)}")

    print(f"Verifying {len(models)} model artifacts in {export_dir}...")
    for idx, m in enumerate(models, 1):
        rel_path = m["path"]
        target_file = export_dir / rel_path
        if not target_file.exists():
            raise FileNotFoundError(f"Missing artifact file: {target_file}")
        
        actual_hash = sha256_file(target_file)
        expected_hash = m["sha256"]
        if actual_hash != expected_hash:
            raise ValueError(f"Checksum mismatch for {m['model_name']}: {actual_hash} != {expected_hash}")
        
        print(f"  + [{idx:2d}/21] OK: {m['model_name']:<24} ({m['framework']})")
    
    print("--> All 21 model checkpoints cryptographically verified.\n")
    return models

def main():
    parser = argparse.ArgumentParser(description="Publish MorphGuard V3.2 models to Kaggle Models.")
    parser.add_argument("--dry-run", action="store_true", help="Perform pre-flight checks and packaging validation without uploading.")
    parser.add_argument("--model-slug", default="morphguard-mad", help="Target model slug on Kaggle (default: morphguard-mad)")
    parser.add_argument("--variation-slug", default="all-models", help="Target variation slug (default: all-models)")
    args = parser.parse_args()

    print("=== MORPHGUARD V3.2 — KAGGLE MODELS PUBLISHER ===")
    
    export_dir = ROOT / "models/kaggle_export"
    if not export_dir.exists():
        print(f"Error: Staging directory not found: {export_dir}")
        print("Run 'python scripts/prepare_kaggle_package.py' first.")
        sys.exit(1)

    # 1. Package verification
    try:
        models = verify_package_integrity(export_dir)
    except Exception as exc:
        print(f"Package validation FAILED: {exc}")
        sys.exit(2)

    # 2. Authentication and Identity Resolution
    username, auth_source = resolve_kaggle_identity()

    if not username:
        if args.dry_run:
            print("\n[DRY RUN MODE] Pre-flight package integrity checks PASSED successfully.")
            print(f"  - Verified checkpoints: 21 models (~280 MB)")
            print(f"  - Target resource: <authenticated_user>/{args.model_slug}/other/{args.variation_slug}")
            print(f"  - Status: Staged & verified. Ready for upload once Kaggle credentials are configured.")
            print("\nTo authenticate before live run:")
            print("  Save token to: " + str(Path.home() / ".kaggle/kaggle.json") + " OR set KAGGLE_USERNAME / KAGGLE_KEY.")
            sys.exit(0)
        else:
            print("=== KAGGLE AUTHENTICATION REQUIRED ===")
            print("No verified Kaggle credentials found. Publication cannot proceed.")
            print("\nTo authenticate and publish:")
            print("  1. Download your kaggle.json from: https://www.kaggle.com/settings -> 'Create New Token'")
            print("  2. Save it to: " + str(Path.home() / ".kaggle/kaggle.json"))
            print("     OR set environment variables:")
            print("       $env:KAGGLE_USERNAME = \"your-kaggle-username\"")
            print("       $env:KAGGLE_KEY      = \"your-kaggle-api-key\"")
            print("  3. Run this script again: python scripts/publish_to_kaggle.py\n")
            print("Note: The 21-model package remains fully staged and verified in models/kaggle_export/.")
            sys.exit(3)

    print(f"Resolved authenticated Kaggle account: '{username}' via {auth_source}")
    handle = f"{username}/{args.model_slug}/other/{args.variation_slug}"
    print(f"Target Kaggle Model Handle: {handle}")

    if args.dry_run:
        print("\n[DRY RUN MODE] Pre-flight checks PASSED successfully.")
        print(f"  - Model handle to create: {handle}")
        print(f"  - Package payload: 21 models (~280 MB)")
        print(f"  - Ready for upload upon omitting --dry-run.")
        sys.exit(0)

    # 3. Remote Upload via kagglehub
    import kagglehub
    print(f"\nInitiating model upload to Kaggle Models ({handle})...")
    try:
        kagglehub.model_upload(
            handle=handle,
            local_model_dir=str(export_dir),
            license_name="other",
            version_notes="MorphGuard V3.2: 21 trained classical and deep models for facial morph attack detection (ISO/IEC 30107-3)."
        )
        print("\n[SUCCESS] Model successfully published to Kaggle Models!")
        print(f"Access URL: https://www.kaggle.com/models/{username}/{args.model_slug}")
    except Exception as exc:
        print(f"\n[UPLOAD ERROR] Kaggle model upload failed: {exc}")
        sys.exit(4)

if __name__ == "__main__":
    main()
