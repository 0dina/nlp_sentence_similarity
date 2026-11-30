"""Evaluate sentence-pair CSVs without overwriting the recorded analysis."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data" / "sts_analysis_result.csv",
        help="CSV with sentence1, sentence2 and score columns",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "sts_result.csv",
        help="destination for the newly evaluated table",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input CSV does not exist: {args.input}")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")

    import pandas as pd
    from scipy.stats import spearmanr
    from embedder import SentenceEmbedder

    df = pd.read_csv(args.input)
    missing = {"sentence1", "sentence2", "score"} - set(df.columns)
    if missing:
        parser.error("Missing CSV columns: " + ", ".join(sorted(missing)))

    embedder = SentenceEmbedder()
    emb1 = embedder.encode(df["sentence1"].tolist())
    emb2 = embedder.encode(df["sentence2"].tolist())
    df["pred_similarity"] = embedder.cosine_similarity(emb1, emb2).cpu().numpy()

    correlation, _ = spearmanr(df["score"], df["pred_similarity"])
    print(f"Spearman correlation: {correlation:.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
