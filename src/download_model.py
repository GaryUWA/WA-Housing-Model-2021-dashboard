from pathlib import Path
from urllib.request import urlretrieve

# Release in the analysis repo that holds the trained model
RELEASE_URL = "https://github.com/GaryUWA/WA-Housing-Model-2021-analysis/releases/download/model-v2"
FILES = ["rent_model.joblib", "model_info.json"]
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def download_model():
    """Download any model files that aren't already in models/."""
    MODELS_DIR.mkdir(exist_ok=True)
    for name in FILES:
        path = MODELS_DIR / name
        if path.exists():
            print(f"{name} already downloaded")
            continue

        # Download to a temporary file so a failed download isn't skipped next time
        print(f"Downloading {name}")
        temp_path = path.with_name(name + ".part")
        urlretrieve(f"{RELEASE_URL}/{name}", temp_path)
        temp_path.rename(path)


if __name__ == "__main__":
    download_model()
