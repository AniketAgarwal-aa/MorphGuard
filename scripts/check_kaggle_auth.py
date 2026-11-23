import os
import sys
from pathlib import Path

print("=== CHECKING KAGGLE TOOLING & AUTH ===")

# Check environment variables
k_user = os.getenv("KAGGLE_USERNAME")
k_key = os.getenv("KAGGLE_KEY")
print(f"Env KAGGLE_USERNAME set: {bool(k_user)}")
print(f"Env KAGGLE_KEY set: {bool(k_key)}")

# Check ~/.kaggle/kaggle.json
home = Path.home()
kaggle_dir = home / ".kaggle"
kaggle_json = kaggle_dir / "kaggle.json"
print(f"Directory {kaggle_dir} exists: {kaggle_dir.exists()}")
print(f"File {kaggle_json} exists: {kaggle_json.exists()}")

if kaggle_json.exists():
    try:
        import json
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        print(f"kaggle.json parsed successfully. Username: {data.get('username')}")
    except Exception as e:
        print(f"Error reading kaggle.json: {e}")

# Check packages
try:
    import kagglehub
    print(f"kagglehub version: {getattr(kagglehub, '__version__', 'available')}")
except ImportError:
    print("kagglehub is NOT installed.")

try:
    import kaggle
    print(f"kaggle CLI/package version: {getattr(kaggle, '__version__', 'available')}")
except ImportError:
    print("kaggle package is NOT installed.")
