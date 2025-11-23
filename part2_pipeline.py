"""
Automates Part 2 of the text identification assignment by downloading
Project Gutenberg books for six authors, producing visualizations, and
running a small suite of classifiers on "similar" and "different" subsets
of authors.

The script intentionally keeps defaults simple so it can be run in a
single command:

    python part2_pipeline.py

Outputs include WebP visualizations and a JSON summary of the experiment
settings and accuracies.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, pairwise_distances
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

DATA_ROOT = Path("part2_data")
REPORT_ROOT = Path("reports")
TRAINING_BOOKS = 4

# Chosen authors (must each have >= 5 books). Each list stores tuples of
# (Project Gutenberg book id, short title).
AUTHORS: Dict[str, List[Tuple[int, str]]] = {
    "charles_dickens": [
        (98, "Great Expectations"),
        (580, "David Copperfield"),
        (1392, "A Tale of Two Cities"),
        (1400, "Bleak House"),
        (786, "A Christmas Carol"),
    ],
    "mark_twain": [
        (76, "Tom Sawyer"),
        (74, "Huckleberry Finn"),
        (3176, "Innocents Abroad"),
        (245, "A Connecticut Yankee"),
        (1837, "The Prince and the Pauper"),
    ],
    "oscar_wilde": [
        (174, "The Picture of Dorian Gray"),
        (1023, "The Happy Prince"),
        (20840, "De Profundis"),
        (14522, "An Ideal Husband"),
        (778, "The Importance of Being Earnest"),
    ],
    "arthur_conan_doyle": [
        (1661, "Sherlock Holmes: Adventures"),
        (2097, "The Hound of the Baskervilles"),
        (244, "A Study in Scarlet"),
        (834, "The Sign of the Four"),
        (108, "The Lost World"),
    ],
    "h_g_wells": [
        (36, "The Time Machine"),
        (159, "Island of Doctor Moreau"),
        (5230, "The Invisible Man"),
        (105, "The War of the Worlds"),
        (1599, "The First Men in the Moon"),
    ],
    "louisa_may_alcott": [
        (514, "Little Women"),
        (34993, "Little Men"),
        (37106, "Jo's Boys"),
        (34994, "Eight Cousins"),
        (3795, "Flower Fables"),
    ],
}


@dataclass
class Dataset:
    train_texts: List[str]
    train_labels: List[str]
    test_texts: List[str]
    test_labels: List[str]


@dataclass
class ExperimentResult:
    authors: List[str]
    accuracies: Dict[str, float]


URL_PATTERNS = (
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
    "https://www.gutenberg.org/files/{id}/{id}-8.txt",
    "https://www.gutenberg.org/files/{id}/{id}.txt",
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
)


def gutenberg_urls(book_id: int) -> Iterable[str]:
    for pattern in URL_PATTERNS:
        yield pattern.format(id=book_id)


def download_book(book_id: int, destination: Path) -> None:
    if destination.exists():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for url in gutenberg_urls(book_id):
        try:
            request = Request(url, headers={"User-Agent": "cs5580-text-id-bot"})
            with urlopen(request) as response, destination.open("wb") as handle:
                handle.write(response.read())
            return
        except (HTTPError, URLError) as error:  # pragma: no cover - network variability
            last_error = error
            continue

    error_message = f"Unable to download book {book_id}; last error: {last_error}"
    raise RuntimeError(error_message)


def ensure_corpus(data_root: Path) -> None:
    for author, books in AUTHORS.items():
        for book_id, _ in books:
            target = data_root / author / f"{book_id}.txt"
            download_book(book_id, target)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def strip_gutenberg_boilerplate(text: str) -> str:
    start_pattern = re.compile(
        r"\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG EBOOK", re.IGNORECASE
    )
    end_pattern = re.compile(
        r"\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG EBOOK", re.IGNORECASE
    )

    start_match = start_pattern.search(text)
    end_match = end_pattern.search(text)

    start_index = None
    end_index = None

    if start_match:
        start_index = text.find("\n", start_match.end())
        start_index = start_index + 1 if start_index != -1 else start_match.end()

    if end_match:
        end_index = end_match.start()

    if start_index is not None and end_index is not None:
        return text[start_index:end_index]
    if start_index is not None:
        return text[start_index:]
    if end_index is not None:
        return text[:end_index]

    return text


def load_dataset(data_root: Path) -> Dataset:
    train_texts: List[str] = []
    train_labels: List[str] = []
    test_texts: List[str] = []
    test_labels: List[str] = []

    for author, books in AUTHORS.items():
        training_slice = books[:TRAINING_BOOKS]
        test_slice = books[TRAINING_BOOKS:TRAINING_BOOKS + 1]

        for book_id, _ in training_slice:
            path = data_root / author / f"{book_id}.txt"
            train_texts.append(read_text(path))
            train_labels.append(author)

        test_id, _ = test_slice[0]
        test_path = data_root / author / f"{test_id}.txt"
        test_texts.append(read_text(test_path))
        test_labels.append(author)

    return Dataset(train_texts, train_labels, test_texts, test_labels)


def build_vectorizer(max_features: int = 8000) -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=max_features,
    )


def plot_embeddings(matrix, labels: Sequence[str], output: Path, title: str) -> None:
    reducer = TruncatedSVD(n_components=2, random_state=42)
    reduced = reducer.fit_transform(matrix)

    plt.figure(figsize=(9, 6))
    unique_labels = sorted(set(labels))
    colors = plt.cm.get_cmap("tab10", len(unique_labels))

    for index, label in enumerate(unique_labels):
        mask = [idx for idx, value in enumerate(labels) if value == label]
        plt.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            c=[colors(index)],
            label=label.replace("_", " "),
            alpha=0.7,
        )

    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def tokenize_sentence(text: str, max_words: int = 11) -> List[str]:
    cleaned = strip_gutenberg_boilerplate(text)
    sentence_iter = re.finditer(r"[^.!?]+[.!?]", cleaned, re.DOTALL)

    for match in sentence_iter:
        sentence = match.group()
        if not re.search(r"[a-z]", sentence):
            continue

        words = re.findall(r"[A-Za-z']+", sentence)
        uppercase_words = sum(1 for word in words if word.isupper())
        if uppercase_words >= len(words) * 0.3:
            continue

        if len(words) >= 6:
            return words[:max_words]

    fallback_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    for sentence in fallback_sentences:
        if not re.search(r"[a-z]", sentence):
            continue

        words = re.findall(r"[A-Za-z']+", sentence)
        uppercase_words = sum(1 for word in words if word.isupper())
        if uppercase_words >= len(words) * 0.3:
            continue

        if len(words) >= 6:
            return words[:max_words]

    return re.findall(r"[A-Za-z']+", cleaned)[:max_words]


def draw_brace(ax, start: float, end: float, y: float, height: float, upward: bool) -> None:
    if not upward:
        height = -height

    mid = (start + end) / 2
    width = end - start

    curl = width * 0.18
    inner = width * 0.08

    verts = [
        (start, y),  # starting point
        (start, y + height * 0.55),  # control for first curve
        (start + curl, y + height),  # end of first curve
        (mid - inner, y + height),  # control for second curve
        (mid, y + height * 0.65),  # end of second curve (center pinch)
        (mid + inner, y + height),  # control for third curve
        (end - curl, y + height),  # end of third curve
        (end, y + height * 0.55),  # control for final curl
        (end, y),  # end point
    ]

    codes = [
        MplPath.MOVETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
    ]

    brace = PathPatch(
        MplPath(verts, codes),
        fill=False,
        linewidth=1.4,
        color="#2f2f2f",
        capstyle="round",
        joinstyle="round",
        clip_on=True,
    )
    ax.add_patch(brace)


def measure_word_spans(
    words: Sequence[str],
    font: FontProperties,
    space_scale: float = 1.2,
    padding_ratio: float = 0.6,
) -> Tuple[List[Tuple[float, float]], float, float]:
    """Compute horizontal spans for words with generous spacing.

    TextPath ignores literal spaces, so the width of "m m" minus "mm" is used
    to estimate the natural space width. A slight scale-up and symmetric
    padding give the words extra breathing room and keep the braces aligned to
    the boundaries of each bigram.
    """

    paired_width = TextPath((0, 0), "m m", prop=font).get_extents().width
    space = (paired_width - TextPath((0, 0), "mm", prop=font).get_extents().width) * space_scale

    word_widths = [TextPath((0, 0), word, prop=font).get_extents().width for word in words]

    spans: List[Tuple[float, float]] = []
    cursor = 0.0
    for width in word_widths:
        spans.append((cursor, cursor + width))
        cursor += width + space

    total_width = cursor - space if spans else 0.0
    padding = space * padding_ratio
    padded_spans = [(start + padding, end + padding) for start, end in spans]

    return padded_spans, total_width + padding * 2, space


def plot_bigram_sentence(words: Sequence[str], title: str, ax) -> None:
    ax.set_title(title, fontsize=12, pad=16)
    font = FontProperties(family="serif", size=13)
    spans, total_width, space = measure_word_spans(words, font)
    total_width = max(total_width, 1e-6)

    # Use TextPath to draw the words in the same coordinate system as the
    # braces so their boundaries align cleanly.
    sample_path = TextPath((0, 0), "Ag", prop=font)
    line_height = sample_path.get_extents().height

    for word, (start, _) in zip(words, spans):
        text_path = TextPath((0, 0), word, prop=font)
        bbox = text_path.get_extents()
        transform = Affine2D().translate(start, -bbox.y0) + ax.transData
        ax.add_patch(
            PathPatch(
                text_path,
                transform=transform,
                facecolor="#1c1c1c",
                edgecolor="none",
                clip_on=True,
            )
        )

    top_y = line_height * 1.1
    bottom_y = -line_height * 0.9
    brace_height = line_height * 0.75

    for idx, (start, _) in enumerate(spans[:-1]):
        _, end = spans[idx + 1]
        upward = idx % 2 == 0
        y = top_y if upward else bottom_y
        draw_brace(ax, start, end, y, brace_height, upward)

    x_margin = space * 0.8
    y_margin = line_height * 0.6
    ax.set_xlim(-x_margin, total_width + x_margin)
    ax.set_ylim(bottom_y - brace_height - y_margin, top_y + brace_height + y_margin)
    ax.axis("off")


def render_bigram_grid(selected_books: List[Tuple[str, Tuple[int, str]]], data_root: Path, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for (author, (book_id, title)), ax in zip(selected_books, axes.flatten()):
        text = read_text(data_root / author / f"{book_id}.txt")
        words = tokenize_sentence(text)
        pretty_author = author.replace("_", " ")
        plot_bigram_sentence(words, f"{title}\n{pretty_author}", ax)

    fig.suptitle("Bigram visualization for four training books (Figure 9.2 style)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def compute_author_order(matrix, labels: Sequence[str]) -> List[str]:
    authors = sorted(set(labels))
    centroids = []
    for author in authors:
        mask = [idx for idx, label in enumerate(labels) if label == author]
        centroid = np.asarray(matrix[mask].mean(axis=0)).ravel()
        centroids.append(centroid)

    centroid_matrix = normalize(np.vstack(centroids))
    distances = pairwise_distances(centroid_matrix, metric="cosine")
    mean_distances = distances.mean(axis=1)

    paired = sorted(zip(authors, mean_distances), key=lambda pair: pair[1])
    return [author for author, _ in paired]


def subset_dataset(dataset: Dataset, target_authors: Iterable[str]) -> Dataset:
    target = set(target_authors)
    train_texts = [text for text, label in zip(dataset.train_texts, dataset.train_labels) if label in target]
    train_labels = [label for label in dataset.train_labels if label in target]
    test_texts = [text for text, label in zip(dataset.test_texts, dataset.test_labels) if label in target]
    test_labels = [label for label in dataset.test_labels if label in target]
    return Dataset(train_texts, train_labels, test_texts, test_labels)


def evaluate_models(dataset: Dataset, vectorizer: TfidfVectorizer) -> Dict[str, float]:
    train_vectors = vectorizer.fit_transform(dataset.train_texts)
    test_vectors = vectorizer.transform(dataset.test_texts)

    models = {
        "Linear SVM": LinearSVC(random_state=42),
        "Multinomial NB": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=4),
        "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
    }

    scores: Dict[str, float] = {}
    for name, model in models.items():
        model.fit(train_vectors, dataset.train_labels)
        predictions = model.predict(test_vectors)
        scores[name] = float(accuracy_score(dataset.test_labels, predictions))
    return scores


def summarize_results(similar: ExperimentResult, different: ExperimentResult, output: Path) -> None:
    test_books = {
        author: {"id": books[TRAINING_BOOKS][0], "title": books[TRAINING_BOOKS][1]}
        for author, books in AUTHORS.items()
    }

    summary = {
        "similar_authors": similar.authors,
        "similar_accuracies": similar.accuracies,
        "different_authors": different.authors,
        "different_accuracies": different.accuracies,
        "training_books_per_author": TRAINING_BOOKS,
        "book_ids": {author: [book_id for book_id, _ in books] for author, books in AUTHORS.items()},
        "test_books": test_books,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))


def run_pipeline(data_dir: Path, report_dir: Path, force_download: bool) -> None:
    if force_download and data_dir.exists():
        for path in data_dir.glob("**/*.txt"):
            path.unlink()

    ensure_corpus(data_dir)
    dataset = load_dataset(data_dir)

    bigram_books = [
        ("charles_dickens", AUTHORS["charles_dickens"][0]),
        ("mark_twain", AUTHORS["mark_twain"][0]),
        ("oscar_wilde", AUTHORS["oscar_wilde"][0]),
        ("h_g_wells", AUTHORS["h_g_wells"][0]),
    ]
    bigram_plot = report_dir / "part2_bigrams.svg"
    render_bigram_grid(bigram_books, data_dir, bigram_plot)

    vectorizer = build_vectorizer()
    train_vectors = vectorizer.fit_transform(dataset.train_texts)

    overall_plot = report_dir / "part2_overview.svg"
    plot_embeddings(train_vectors, dataset.train_labels, overall_plot, "Part 2 Overview (6 authors)")

    ordered_authors = compute_author_order(train_vectors, dataset.train_labels)
    similar_authors = ordered_authors[:3]
    different_authors = ordered_authors[-3:]

    similar_dataset = subset_dataset(dataset, similar_authors)
    different_dataset = subset_dataset(dataset, different_authors)

    similar_scores = evaluate_models(similar_dataset, build_vectorizer())
    different_scores = evaluate_models(different_dataset, build_vectorizer())

    similar_plot = report_dir / "part2_similar.svg"
    plot_embeddings(
        build_vectorizer().fit_transform(similar_dataset.train_texts),
        similar_dataset.train_labels,
        similar_plot,
        "Similar Authors (training set)",
    )

    different_plot = report_dir / "part2_different.svg"
    plot_embeddings(
        build_vectorizer().fit_transform(different_dataset.train_texts),
        different_dataset.train_labels,
        different_plot,
        "Different Authors (training set)",
    )

    similar_result = ExperimentResult(similar_authors, similar_scores)
    different_result = ExperimentResult(different_authors, different_scores)
    summary_path = report_dir / "part2_results.json"
    summarize_results(similar_result, different_result, summary_path)

    print("Similar authors:", ", ".join(similar_authors))
    print("Similar accuracies:")
    for name, score in similar_scores.items():
        print(f"  {name}: {score:.3f}")

    print("\nDifferent authors:", ", ".join(different_authors))
    print("Different accuracies:")
    for name, score in different_scores.items():
        print(f"  {name}: {score:.3f}")

    print(f"\nVisualizations saved to {report_dir}")
    print(f"Summary saved to {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Part 2 text identification workflow")
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT, help="Where to store downloaded books")
    parser.add_argument("--report-dir", type=Path, default=REPORT_ROOT, help="Where to write plots and summary")
    parser.add_argument("--force-download", action="store_true", help="Redownload all books even if cached")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.data_dir, args.report_dir, args.force_download)
