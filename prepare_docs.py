from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).parent
BASE_URL = "https://raw.githubusercontent.com/7ossam-amir/csai302-course/main/labs"


def main():
    for number in range(2, 9):
        folder = ROOT / "docs" / f"lab{number:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/lab{number:02d}/README.md"

        with urlopen(url, timeout=30) as response:
            content = response.read().decode("utf-8")

        (folder / "README.md").write_text(content, encoding="utf-8")
        print(f"Downloaded lab{number:02d}/README.md")


if __name__ == "__main__":
    main()
