"""Download the public Flipkart mobile listing CSV used for Section 2."""
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://raw.githubusercontent.com/kaushalgarsaniya/Flipkart-Mobile-Sales-EDA/main/Flipkart_mobile_brands_data.csv"
DEST = Path(__file__).resolve().parent / "data" / "raw" / "mobile_sales_dataset.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0 (DataScienceLabProject)"})
    try:
        with urlopen(request, timeout=30) as response:
            content = response.read()
    except Exception as exc:
        raise SystemExit(f"Could not download the mobile dataset. Check internet access and retry. Details: {exc}")
    header = content.splitlines()[0].decode("utf-8-sig", errors="replace").lower()
    required = ["brand", "model", "memory", "storage", "rating", "selling price", "original price"]
    missing = [name for name in required if name not in header]
    if missing:
        raise SystemExit(f"Downloaded file did not match the expected mobile dataset columns. Missing: {missing}")
    DEST.write_bytes(content)
    print(f"Saved {len(content):,} bytes to {DEST}")


if __name__ == "__main__":
    main()
