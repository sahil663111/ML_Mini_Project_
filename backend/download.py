"""Download the exact public CSV revision used by the project."""

from pathlib import Path
from urllib.request import urlretrieve

destination = Path(__file__).resolve().parents[1] / "data/qm9.csv"
url = "https://huggingface.co/datasets/n0w0f/qm9-csv/resolve/7864259/qm9_dataset.csv"

if __name__ == "__main__":
    if destination.exists():
        print(f"Using {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial")
        try:
            urlretrieve(url, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Downloaded {destination}")
