import re
from pathlib import Path

import spacy
from textblob import TextBlob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = PROJECT_ROOT / "texts"


def load_text_strings(path):
    """
    Create a list of strings for each text stored in the path variable and a list
    of the names of each text using the filename.
    """
    path = Path(path)
    text_string_list = []
    text_name_list = []
    for filepath in sorted(path.iterdir()):
        if filepath.name.startswith(".") or not filepath.is_file():
            continue
        with filepath.open(encoding="utf-8", errors="ignore") as file_handle:
            text_string_list.append(file_handle.read())
        text_name_list.append(filepath.stem)
    return text_string_list, text_name_list


def clean_text_string(text_string):
    """
    Clean a single text string.
    """
    text = text_string.strip()
    text = text.lower()
    text = text.replace("\ufeff", "")
    text = text.replace("\n", " ")
    text = re.sub(r" {2,}", " ", text)
    return text


def get_spacy_doc(text_string, nlp):
    """
    Take a text string as input and return a spacy document.
    """
    print("### Tokenizing ###")
    return nlp(text_string)


def get_sentence_string_list(doc):
    """
    Take a spacy doc as input and return a list of sentences from the doc, as strings.
    """
    return [sentence.text for sentence in doc.sents]


def get_sentence_subject_list(doc):
    """
    Take a spacy doc as input and return a list of subjects of each sentence in the doc.
    """
    print("### Getting Subjects ###")
    sentence_subject_list = []
    for sentence in doc.sents:
        subject = ""
        for token in sentence:
            if token.dep_ == "nsubj":
                subject = token.text
                break
        sentence_subject_list.append(subject)
    return sentence_subject_list

def get_sentence_index_list(sentence_string_list, num_bins):
    """
    Take a list of sentence strings and an int `num_bins` as input, and return two lists:
    - `sentence_index_list`: a unique number for each sentence in the list
    - `sentence_bin_list`: which bin each sentence is in.
    """
    total = len(sentence_string_list)
    sentence_index_list = list(range(total))
    if total == 0:
        return sentence_index_list, []

    num_bins = max(1, num_bins)
    bin_size = max(1, total // num_bins)
    sentence_bin_list = [min(i // bin_size, num_bins - 1) for i in range(total)]
    return sentence_index_list, sentence_bin_list

def get_polarity_score_list(sentence_list):
    """
    Take a list of sentence strings as inputs and use textblob to return a list of
    polarity scores for each sentence.
    """
    print("### Getting Polarity Scores ###")
    return [TextBlob(sentence).sentiment.polarity for sentence in sentence_list]

def get_text_title_list(text_title, n):
    """
    Take the text title and an integer n, and return a list of the text title repeated n times.
    """
    return [text_title] * n

def mean_polarity_by_bin(df):
    """
    Take the main df as input, and return a dataframe giving summary statistics of polarity
    for each bin of each text.
    """
    grouped = (
        df.groupby(["text_title", "sentence_bin"])["polarity"]
        .agg(["mean", "std", "count"])
        .rename(
            columns={
                "mean": "polarity_mean",
                "std": "polarity_std",
                "count": "polarity_count",
            }
        )
        .reset_index()
    )
    grouped["polarity_stderr"] = grouped["polarity_std"] / np.sqrt(grouped["polarity_count"])
    mean_polarity_by_bin_df = grouped[
        ["text_title", "sentence_bin", "polarity_mean", "polarity_stderr", "polarity_count"]
    ]
    mean_polarity_by_bin_df = mean_polarity_by_bin_df.reset_index()
    return mean_polarity_by_bin_df

def plot_mean_polarity(mean_polarity_by_bin_df, show=True):
    """
    Create a line plot with one line for each novel, with mean polarity and stderr error bars.
    """
    titles = mean_polarity_by_bin_df["text_title"].unique()
    fig, ax = plt.subplots(figsize=(8, 6))
    for title in titles:
        sub = mean_polarity_by_bin_df[mean_polarity_by_bin_df["text_title"] == title]
        ax.errorbar(
            sub["sentence_bin"],
            sub["polarity_mean"],
            yerr=sub["polarity_stderr"],
            label=title,
            marker="o",
        )
    ax.set_xlabel("Bin")
    ax.set_ylabel("Mean Polarity")
    ax.set_title("Mean Polarity by Bin")
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()
    return fig

def get_subject_polarity_df(df, n):
    """
    Return summary statistics of the polarity for each sentence subject in each novel,
    after removing pronouns, keeping the n most frequent subjects.
    """
    pronoun_list = {"he", "she", "it", "you", "i", "we", "they", "one", "these", "this", "that"}
    subdf = df[~df["sentence_subject"].isin(pronoun_list) & (df["sentence_subject"] != "")]
    grouped = (
        subdf.groupby(["text_title", "sentence_subject"])["polarity"]
        .agg(["mean", "std", "count"])
        .rename(
            columns={
                "mean": "polarity_mean",
                "std": "polarity_std",
                "count": "polarity_count",
            }
        )
        .reset_index()
    )
    grouped["polarity_stderr"] = grouped["polarity_std"] / np.sqrt(grouped["polarity_count"])
    result = (
        grouped.sort_values(["text_title", "polarity_count"], ascending=[True, False])
        .groupby("text_title")
        .head(n)
        .reset_index()
    )
    return result[
        ["text_title", "sentence_subject", "polarity_mean", "polarity_stderr", "polarity_count"]
    ]

def plot_subject_polarity(mean_subject_polarity_df, show=True):
    """
    Create a figure with k subplots, where k represents the number of novels.
    """
    titles = mean_subject_polarity_df["text_title"].unique()
    k = len(titles)
    fig, axes = plt.subplots(k, 1, figsize=(8, 4 * k))
    if k == 1:
        axes = [axes]
    for ax, title in zip(axes, titles):
        sub = mean_subject_polarity_df[mean_subject_polarity_df["text_title"] == title]
        ax.bar(sub["sentence_subject"], sub["polarity_mean"], yerr=sub["polarity_stderr"])
        ax.set_title(title)
        ax.set_xlabel("Subject")
        ax.set_ylabel("Mean Polarity")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def analyze_books(
    path=TEXT_DIR,
    test=True,
    test_size=50000,
    num_bins=10,
    num_subjects=5,
    show_plots=True,
    create_plots=True,
    nlp_model="en_core_web_md",
):
    text_string_list, text_title_list = load_text_strings(path)
    if not text_string_list:
        raise ValueError(f"No text files found in {path}")

    nlp = spacy.load(nlp_model)
    df_list = []

    for text_string, text_title in zip(text_string_list, text_title_list):
        print(f"\nProcessing {text_title}\n" + 40 * "*")
        if test:
            text_string = text_string[:test_size]

        cleaned_text_string = clean_text_string(text_string)
        doc = get_spacy_doc(cleaned_text_string, nlp)
        sentence_string_list = get_sentence_string_list(doc)
        sentence_subject_list = get_sentence_subject_list(doc)
        polarity_list = get_polarity_score_list(sentence_string_list)
        text_titles = get_text_title_list(text_title, len(sentence_string_list))
        sentence_index_list, sentence_bin_list = get_sentence_index_list(
            sentence_string_list, num_bins
        )

        new_df = pd.DataFrame(
            {
                "text_title": text_titles,
                "sentence_index": sentence_index_list,
                "sentence_bin": sentence_bin_list,
                "sentence_subject": sentence_subject_list,
                "polarity": polarity_list,
            }
        )
        df_list.append(new_df)
        print()

    df = pd.concat(df_list, ignore_index=True).reset_index()
    mean_polarity_by_bin_df = mean_polarity_by_bin(df)
    mean_subject_polarity_df = get_subject_polarity_df(df, num_subjects)

    mean_polarity_fig = None
    subject_polarity_fig = None
    if create_plots:
        mean_polarity_fig = plot_mean_polarity(mean_polarity_by_bin_df, show=show_plots)
        subject_polarity_fig = plot_subject_polarity(mean_subject_polarity_df, show=show_plots)

    return {
        "df": df,
        "mean_polarity_by_bin_df": mean_polarity_by_bin_df,
        "mean_subject_polarity_df": mean_subject_polarity_df,
        "mean_polarity_fig": mean_polarity_fig,
        "subject_polarity_fig": subject_polarity_fig,
    }

def main():
    analyze_books()

if __name__ == "__main__":
    main()