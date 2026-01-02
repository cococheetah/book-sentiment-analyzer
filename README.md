# Book Analysis App

Simple Tkinter desktop app for downloading Project Gutenberg books, analyzing sentiment, and viewing plots.

## Requirements

- Python 3.10+
- Python packages: `spacy`, `textblob`, `pandas`, `numpy`, `matplotlib`, `requests`
- spaCy model: `en_core_web_md`

Example install (if needed):

```bash
python -m pip install spacy textblob pandas numpy matplotlib requests
python -m spacy download en_core_web_md
```

## Run the GUI

From the project root:

```bash
python src/gui_app.py
```

## Command-line usage (optional)

Download books:

```bash
python src/download_novels.py
```

Analyze and show plots:

```bash
python src/analyze_books.py
```

## Notes

- Downloaded texts are stored in `texts/`.
- The GUI lets you set test mode, test size, bin count, and number of subjects.
