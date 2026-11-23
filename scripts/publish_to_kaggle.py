import os
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]

def publish():
    export_dir = ROOT / "models/kaggle_export"
    if not export_dir.exists():
        print("Error: models/kaggle_export does not exist. Run scripts/prepare_kaggle_package.py first.")
        sys.exit(1)
        
    k_user = os.getenv("KAGGLE_USERNAME")
    k_key = os.getenv("KAGGLE_KEY")
    k_json = Path.home() / ".kaggle/kaggle.json"
    
    if not (k_user and k_key) and not k_json.exists():
        print("=== KAGGLE AUTHENTICATION REQUIRED ===")
        print("To publish MorphGuard models to Kaggle Models:")
        print("1. Obtain your kaggle.json from https://www.kaggle.com/settings -> 'Create New Token'")
        print("2. Save it to:", k_json)
        print("   OR set environment variables: KAGGLE_USERNAME and KAGGLE_KEY")
        print("3. Re-run: python scripts/publish_to_kaggle.py")
        sys.exit(2)
        
    import kagglehub
    
    owner = k_user or "aniketagarwal"
    model_slug = "morphguard-mad"
    framework = "other"
    variation_slug = "all-models"
    handle = f"{owner}/{model_slug}/{framework}/{variation_slug}"
    
    print(f"Uploading models to Kaggle handle: {handle}")
    try:
        kagglehub.model_upload(
            handle=handle,
            local_model_dir=str(export_dir),
            license_name="other",
            version_notes="MorphGuard V3.2: 21 trained classical and deep models for facial morph attack detection."
        )
        print("Successfully uploaded model to Kaggle Models!")
        print(f"Access URL: https://www.kaggle.com/models/{owner}/{model_slug}")
    except Exception as e:
        print("Kaggle upload failed with error:", e)
        sys.exit(3)

if __name__ == "__main__":
    publish()
