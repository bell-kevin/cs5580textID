"""Build a consolidated LaTeX report covering Parts 1 and 2 results."""
from __future__ import annotations

import json
from pathlib import Path

REPORT_ROOT = Path("reports")

PART1_JSON = REPORT_ROOT / "part1_results.json"
PART1_FIG = REPORT_ROOT / "part1_training.svg"
PART2_JSON = REPORT_ROOT / "part2_results.json"
PART2_OVERVIEW = REPORT_ROOT / "part2_overview.svg"
PART2_SIMILAR = REPORT_ROOT / "part2_similar.svg"
PART2_DIFFERENT = REPORT_ROOT / "part2_different.svg"


def load_json(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    required_files = [PART1_JSON, PART1_FIG, PART2_JSON, PART2_OVERVIEW, PART2_SIMILAR, PART2_DIFFERENT]
    missing = [path for path in required_files if not path.exists()]
    if missing:
        details = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(
            "Missing generated assets. Run the workflows first: \n"
            "  python part1_workflow.py\n"
            "  python part2_pipeline.py\n"
            "Then rerun generate_assignment_report.py. Missing files:\n"
            f"{details}"
        )

    part1 = load_json(PART1_JSON)
    part2 = load_json(PART2_JSON)

    part1_tests = ", ".join(
        f"{author} ({data['title']}, id={data['id']})" for author, data in part1["test_books"].items()
    )
    part1_accuracies = "\n".join(
        f"{name} & {score:.3f} \\\\" for name, score in part1["accuracies"].items()
    )

    similar_authors = ", ".join(part2["similar_authors"])
    similar_accuracies = "\n".join(
        f"{name} & {score:.3f} \\\\" for name, score in part2["similar_accuracies"].items()
    )
    test_books = part2.get("test_books", {})

    def format_tests(authors):
        entries = []
        for author in authors:
            test = test_books.get(author)
            if not test:
                continue
            display = author.replace("_", " ")
            entries.append(f"{display} ({test['title']}, id={test['id']})")
        return ", ".join(entries)

    similar_tests = format_tests(part2["similar_authors"])

    different_authors = ", ".join(part2["different_authors"])
    different_accuracies = "\n".join(
        f"{name} & {score:.3f} \\\\" for name, score in part2["different_accuracies"].items()
    )
    different_tests = format_tests(part2["different_authors"])

    latex = rf"""\\documentclass{{article}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{hyperref}}
\\begin{{document}}
\\title{{Text Identification Assignment}}
\\author{{Automated Workflow}}
\\date{{}}
\\maketitle

\\section*{{Part 1: Verne, Austen, Baum}}
\\textbf{{Held-out test books}}: {part1_tests}\\\\

\\textbf{{Training projection}} is shown in Figure~\\ref{{fig:part1}}.
\\begin{{figure}}[h]
  \\centering
  \\includegraphics[width=0.9\\linewidth]{{{Path(part1['train_plot']).as_posix()}}}
  \\caption{{TF-IDF projection for the provided corpus.}}
  \\label{{fig:part1}}
\\end{{figure}}

\\textbf{{Model accuracies}}\\\\
\\begin{{tabular}}{{ll}}
\\toprule
Model & Accuracy \\\\ 
\\midrule
{part1_accuracies}
\\bottomrule
\\end{{tabular}}

\\section*{{Part 2: Six-author exploration}}
\\subsection*{{Overview}}
\\begin{{figure}}[h]
  \\centering
  \\includegraphics[width=0.9\\linewidth]{{{PART2_OVERVIEW.as_posix()}}}
  \\caption{{Projection of all six authors.}}
\\end{{figure}}

\\subsection*{{Similar authors}}
Selected authors: {similar_authors}.\\\\
\\textbf{{Held-out test books}}: {similar_tests}.\\\\
\\begin{{figure}}[h]
  \\centering
  \\includegraphics[width=0.9\\linewidth]{{{PART2_SIMILAR.as_posix()}}}
  \\caption{{Visualization of similar authors.}}
\\end{{figure}}
\\begin{{tabular}}{{ll}}
\\toprule
Model & Accuracy \\\\ 
\\midrule
{similar_accuracies}
\\bottomrule
\\end{{tabular}}
\\\textit{{Accuracies are modest because the authors in this group overlap stylistically and the training set only uses four books per author.}}

\\subsection*{{Different authors}}
Selected authors: {different_authors}.\\\\
\\textbf{{Held-out test books}}: {different_tests}.\\\\
\\begin{{figure}}[h]
  \\centering
  \\includegraphics[width=0.9\\linewidth]{{{PART2_DIFFERENT.as_posix()}}}
  \\caption{{Visualization of different authors.}}
\\end{{figure}}
\\begin{{tabular}}{{ll}}
\\toprule
Model & Accuracy \\\\ 
\\midrule
{different_accuracies}
\\bottomrule
\\end{{tabular}}
\\\textit{{Performance remains low even among separated authors, reflecting the small training sample per author.}}

\\end{{document}}
"""

    output_path = REPORT_ROOT / "text_identification_full.tex"
    output_path.write_text(latex)
    print("Consolidated LaTeX report written to", output_path)


if __name__ == "__main__":
    main()
