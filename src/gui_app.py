from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from analyze_books import (
    TEXT_DIR,
    analyze_books,
    plot_mean_polarity,
    plot_subject_polarity,
)
from download_novels import download_books
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class BookAnalysisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Book Analysis")
        self.geometry("720x520")

        self.text_dir = tk.StringVar(value=str(TEXT_DIR))
        self.book_ids = tk.StringVar(value="64317, 84")
        self.test_mode = tk.BooleanVar(value=True)
        self.test_size = tk.IntVar(value=50000)
        self.num_bins = tk.IntVar(value=10)
        self.num_subjects = tk.IntVar(value=5)

        self._build_ui()

    def _build_ui(self):
        form = tk.Frame(self, padx=12, pady=12)
        form.pack(fill=tk.X)

        row = 0
        tk.Label(form, text="Text directory").grid(row=row, column=0, sticky="w")
        tk.Entry(form, textvariable=self.text_dir, width=50).grid(
            row=row, column=1, sticky="we", padx=6
        )
        tk.Button(form, text="Browse", command=self._browse_dir).grid(
            row=row, column=2, sticky="e"
        )

        row += 1
        tk.Label(form, text="Book IDs (comma-separated)").grid(row=row, column=0, sticky="w")
        tk.Entry(form, textvariable=self.book_ids, width=50).grid(
            row=row, column=1, sticky="we", padx=6
        )
        tk.Button(form, text="Download", command=self._download_books).grid(
            row=row, column=2, sticky="e"
        )

        row += 1
        tk.Label(form, text="Test mode").grid(row=row, column=0, sticky="w")
        tk.Checkbutton(form, variable=self.test_mode).grid(row=row, column=1, sticky="w")

        row += 1
        tk.Label(form, text="Test size (chars)").grid(row=row, column=0, sticky="w")
        tk.Entry(form, textvariable=self.test_size, width=12).grid(
            row=row, column=1, sticky="w", padx=6
        )

        row += 1
        tk.Label(form, text="Bins").grid(row=row, column=0, sticky="w")
        tk.Entry(form, textvariable=self.num_bins, width=12).grid(
            row=row, column=1, sticky="w", padx=6
        )

        row += 1
        tk.Label(form, text="Subjects").grid(row=row, column=0, sticky="w")
        tk.Entry(form, textvariable=self.num_subjects, width=12).grid(
            row=row, column=1, sticky="w", padx=6
        )

        row += 1
        tk.Button(form, text="Run Analysis", command=self._run_analysis).grid(
            row=row, column=1, sticky="w", pady=(8, 0)
        )

        form.columnconfigure(1, weight=1)

        self.plot_frame = tk.Frame(self, padx=12, pady=12)
        self.plot_frame.pack(fill=tk.BOTH, expand=True)

        self.log = tk.Text(self, height=8, wrap="word", state="disabled")
        self.log.pack(fill=tk.X, padx=12, pady=(0, 12))

    def _browse_dir(self):
        selected = filedialog.askdirectory(initialdir=self.text_dir.get())
        if selected:
            self.text_dir.set(selected)

    def _log(self, message):
        self.log.configure(state="normal")
        self.log.insert(tk.END, message + "\n")
        self.log.see(tk.END)
        self.log.configure(state="disabled")

    def _parse_book_ids(self):
        raw = self.book_ids.get()
        ids = []
        for chunk in raw.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if not chunk.isdigit():
                raise ValueError(f"Invalid book id: {chunk}")
            ids.append(int(chunk))
        if not ids:
            raise ValueError("Please provide at least one book id.")
        return ids

    def _download_books(self):
        try:
            ids = self._parse_book_ids()
            output_dir = Path(self.text_dir.get())
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return

        self._log(f"Starting download to {output_dir}...")
        thread = threading.Thread(
            target=self._download_worker, args=(ids, output_dir), daemon=True
        )
        thread.start()

    def _download_worker(self, ids, output_dir):
        try:
            downloaded = download_books(ids, output_dir)
        except Exception as exc:
            self.after(0, lambda: self._log(f"Download failed: {exc}"))
            return
        if downloaded:
            self.after(
                0,
                lambda: self._log(f"Downloaded {len(downloaded)} book(s)."),
            )
        else:
            self.after(0, lambda: self._log("No books downloaded."))

    def _run_analysis(self):
        try:
            text_dir = Path(self.text_dir.get())
            num_bins = int(self.num_bins.get())
            num_subjects = int(self.num_subjects.get())
            test_size = int(self.test_size.get())
            test_mode = bool(self.test_mode.get())
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return

        self._log("Running analysis...")
        thread = threading.Thread(
            target=self._analysis_worker,
            args=(text_dir, test_mode, test_size, num_bins, num_subjects),
            daemon=True,
        )
        thread.start()

    def _analysis_worker(self, text_dir, test_mode, test_size, num_bins, num_subjects):
        try:
            results = analyze_books(
                path=text_dir,
                test=test_mode,
                test_size=test_size,
                num_bins=num_bins,
                num_subjects=num_subjects,
                show_plots=False,
                create_plots=False,
            )
        except Exception as exc:
            self.after(0, lambda: self._log(f"Analysis failed: {exc}"))
            return
        self.after(0, lambda: self._display_plots(results))

    def _display_plots(self, results):
        for child in self.plot_frame.winfo_children():
            child.destroy()

        mean_fig = plot_mean_polarity(results["mean_polarity_by_bin_df"], show=False)
        subject_fig = plot_subject_polarity(results["mean_subject_polarity_df"], show=False)

        for fig in (mean_fig, subject_fig):
            canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._log("Analysis complete.")


def main():
    app = BookAnalysisApp()
    app.mainloop()


if __name__ == "__main__":
    main()