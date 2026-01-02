from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = PROJECT_ROOT / "texts"
BOOK_ID_LIST = [64317, 84]


def download_gutenberg_book(book_id, output_dir):
    url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Failed to download book {book_id}: {exc}")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    title = f"book_{book_id}"
    filepath = output_dir / f"{title}.txt"
    with filepath.open("wb") as file_handle:
        file_handle.write(response.content)

    print(f"Downloaded {title} ({book_id}) to {filepath}.")
    return filepath


def download_books(book_ids, output_dir=TEXT_DIR):
    downloaded = []
    for book_id in book_ids:
        filepath = download_gutenberg_book(book_id, output_dir)
        if filepath is not None:
            downloaded.append(filepath)
    return downloaded


def main():
    download_books(BOOK_ID_LIST, TEXT_DIR)


if __name__ == "__main__":
    main()