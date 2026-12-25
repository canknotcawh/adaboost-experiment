"""Download the UCI data files into this folder."""
import io
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).parent
FILES = {
    "spambase.data": "https://archive.ics.uci.edu/static/public/94/spambase.zip",
    "ionosphere.data": "https://archive.ics.uci.edu/static/public/52/ionosphere.zip",
}


def main():
    for name, url in FILES.items():
        with urllib.request.urlopen(url, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        (DATA_DIR / name).write_bytes(archive.read(name))
        print(f"saved data/{name}")


if __name__ == "__main__":
    main()
