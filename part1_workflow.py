"""End-to-end workflow for Part 1 of the text identification assignment."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

TRAINING_ROOT = Path("Training/Training")
TEST_ROOT = Path("part1_data")
REPORT_ROOT = Path("reports")

TRAINING_AUTHORS = {
    "Austen": [
        "Mansfield_Park.txt",
        "Northanger_Abbey.txt",
        "Persuasion.txt",
        "Pride_and_Prejudice.txt",
    ],
    "Baum": [
        "Dorothy_and_the_Wizard_in_Oz.txt",
        "Ozma_of_Oz.txt",
        "The_Emerald_City_of_Oz.txt",
        "The_Wonderful_Wizard_of_Oz.txt",
    ],
    "Verne": [
        "All_Around_the_Moon.txt",
        "Around_the_World.txt",
        "From_the_Earth_to_the_Moon.txt",
        "Journey_to_the_Centre_of_the_Earth.txt",
    ],
}

# Gutenberg IDs and descriptive titles for held-out evaluation books.
TEST_BOOKS: Dict[str, Tuple[int, str]] = {
    "Austen": (158, "Emma"),
    "Baum": (54, "The Marvelous Land of Oz"),
    "Verne": (103, "Twenty Thousand Leagues Under the Seas"),
}

URL_PATTERNS = (
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
    "https://www.gutenberg.org/files/{id}/{id}-8.txt",
    "https://www.gutenberg.org/files/{id}/{id}.txt",
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
)


@dataclass
class Dataset:
    texts: List[str]
    labels: List[str]
    titles: List[str] | None = None


@dataclass
class EvaluationResult:
    predictions: Dict[str, str]
    accuracies: Dict[str, float]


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
        except (HTTPError, URLError) as error:
            last_error = error
            continue

    raise RuntimeError(f"Unable to download book {book_id}; last error: {last_error}")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_training_corpus(root: Path) -> Dataset:
    texts: List[str] = []
    labels: List[str] = []
    titles: List[str] = []

    for author, files in TRAINING_AUTHORS.items():
        for name in files:
            path = root / author / name
            texts.append(read_text(path))
            labels.append(author)
            titles.append(path.stem.replace("_", " "))

    return Dataset(texts, labels, titles)


def load_test_corpus(root: Path) -> Dataset:
    texts: List[str] = []
    labels: List[str] = []

    for author, (book_id, _title) in TEST_BOOKS.items():
        target = root / f"{author.lower()}_{book_id}.txt"
        download_book(book_id, target)
        texts.append(read_text(target))
        labels.append(author)

    return Dataset(texts, labels)


def build_vectorizer(max_features: int = 3000) -> TfidfVectorizer:
    return TfidfVectorizer(stop_words="english", ngram_range=(1, 1), max_features=max_features)


def plot_training_projection(
    vectors,
    labels: List[str],
    output: Path,
    titles: List[str] | None = None,
    annotate: bool = False,
) -> None:
    author_styles = {
        "Austen": {"color": "#2ca25f", "marker": "+", "size": 110, "linewidth": 2.4},
        "Baum": {"color": "#d32f2f", "marker": "o"},
        "Verne": {"color": "#1f78b4", "marker": "<"},
    }
    display_names = {
        "Austen": "Jane Austen",
        "Baum": "L. Frank Baum",
        "Verne": "Jules Verne",
    }

    reducer = PCA(n_components=2, random_state=42)
    reduced = reducer.fit_transform(vectors.toarray())

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
    fig.patch.set_facecolor("#f0f0f0")
    ax.set_facecolor("#f8f8f8")

    unique_authors = [author for author in TRAINING_AUTHORS.keys() if author in set(labels)]
    for author in unique_authors:
        mask = [i for i, label in enumerate(labels) if label == author]
        style = author_styles.get(author, {"color": "#444", "marker": "o"})
        marker = style["marker"]
        scatter_kwargs = {
            "c": style["color"],
            "marker": marker,
            "s": style.get("size", 80),
            "linewidths": style.get("linewidth", 0.6),
            "alpha": 0.9,
            "label": display_names.get(author, author),
        }
        if marker not in {"+", "x", "1", "2", "3", "4"}:
            scatter_kwargs["edgecolor"] = "#2b2b2b"

        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            **scatter_kwargs,
        )

    if annotate and titles:
        for idx, title in enumerate(titles):
            ax.text(
                reduced[idx, 0] + 0.015,
                reduced[idx, 1] + 0.015,
                title,
                fontsize=9,
                color="#333333",
            )

    ax.set_title("Training Set Projection (PCA)", fontsize=16, pad=14)
    ax.set_xlabel("Component 1", fontsize=12)
    ax.set_ylabel("Component 2", fontsize=12)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#d0d0d0",
        title="Author",
        loc="upper right",
    )
    ax.axhline(0, color="#bbbbbb", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="#bbbbbb", linewidth=0.8, linestyle="--")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_models(train: Dataset, test: Dataset) -> EvaluationResult:
    vectorizer = build_vectorizer()
    train_vectors = vectorizer.fit_transform(train.texts)
    test_vectors = vectorizer.transform(test.texts)

    models = {
        "Linear SVM": LinearSVC(random_state=42),
        "Multinomial NB": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=4),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=4),
    }

    predictions: Dict[str, str] = {}
    accuracies: Dict[str, float] = {}

    for name, model in models.items():
        model.fit(train_vectors, train.labels)
        preds = model.predict(test_vectors)
        accuracies[name] = float(accuracy_score(test.labels, preds))
        predictions[name] = ", ".join(f"{pred}:{label}" for pred, label in zip(preds, test.labels))

    return EvaluationResult(predictions, accuracies)


def save_results(train_plot: Path, result: EvaluationResult, output_json: Path) -> None:
    summary = {
        "train_plot": str(train_plot),
        "predictions": result.predictions,
        "accuracies": result.accuracies,
        "test_books": {
            author: {"id": book_id, "title": title} for author, (book_id, title) in TEST_BOOKS.items()
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2))


def build_text_report(train_plot: Path, result: EvaluationResult, output_tex: Path) -> None:
    output_tex.parent.mkdir(parents=True, exist_ok=True)

    training_items = "\n".join(
        [
            "\\item Austen: Mansfield Park, Northanger Abbey, Persuasion, Pride and Prejudice",
            "\\item Baum: Dorothy and the Wizard in Oz, Ozma of Oz, The Emerald City of Oz, The Wonderful Wizard of Oz",
            "\\item Verne: All Around the Moon, Around the World in 80 Days, From the Earth to the Moon, Journey to the Centre of the Earth",
        ]
    )

    held_out_items = "\n".join(
        [f"\\item {author}: {title} (id={book_id})" for author, (book_id, title) in TEST_BOOKS.items()]
    )

    accuracy_rows = "\n".join(
        [f"{name} & {score:.3f} \\\\" for name, score in result.accuracies.items()]
    )

    prediction_lines = "\n".join(
        [f"\\item {name}: {preds}" for name, preds in result.predictions.items()]
    )

    latex = f"""\\documentclass{{article}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\begin{{document}}
\\section*{{Text Identification: Part 1}}
\\subsection*{{Training Corpus}}
\\begin{{itemize}}
{training_items}
\\end{{itemize}}

\\subsection*{{Held-out Evaluation Books}}
\\begin{{itemize}}
{held_out_items}
\\end{{itemize}}

\\subsection*{{Training Projection}}
\\begin{{figure}}[h]
  \\centering
  \\includegraphics[width=0.9\\linewidth]{{{train_plot.as_posix()}}}
  \\caption{{Two-dimensional projection of the unigram TF-IDF vectors using PCA.}}
\\end{{figure}}

\\subsection*{{Model Accuracies}}
\\begin{{tabular}}{{ll}}
\\toprule
Model & Accuracy \\\\ 
\\midrule
{accuracy_rows}
\\bottomrule
\\end{{tabular}}

\\subsection*{{Predicted vs. True Labels (Austen, Baum, Verne order)}}
\\begin{{itemize}}
{prediction_lines}
\\end{{itemize}}
\\end{{document}}
"""

    output_tex.write_text(latex)


def run_workflow(
    training_root: Path = TRAINING_ROOT,
    test_root: Path = TEST_ROOT,
    report_root: Path = REPORT_ROOT,
) -> None:
    train_dataset = load_training_corpus(training_root)
    test_dataset = load_test_corpus(test_root)

    vectorizer = build_vectorizer()
    train_vectors = vectorizer.fit_transform(train_dataset.texts)

    plot_path = report_root / "part1_training.svg"
    plot_training_projection(train_vectors, train_dataset.labels, plot_path, train_dataset.titles)

    evaluation = evaluate_models(train_dataset, test_dataset)

    save_results(plot_path, evaluation, report_root / "part1_results.json")
    build_text_report(plot_path, evaluation, report_root / "part1_report.tex")

    print("Part 1 training projection saved to", plot_path)
    print("Part 1 metrics saved to", report_root / "part1_results.json")
    print("Part 1 LaTeX report saved to", report_root / "part1_report.tex")


def main() -> None:
    run_workflow()


if __name__ == "__main__":
    main()
