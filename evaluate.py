import pandas as pd
from embedder import SentenceEmbedder
from scipy.stats import spearmanr

def main():
    df = pd.read_csv("data/sts_sample.csv")

    embedder = SentenceEmbedder()

    emb1 = embedder.encode(df["sentence1"].tolist())
    emb2 = embedder.encode(df["sentence2"].tolist())

    sims = embedder.cosine_similarity(emb1, emb2).cpu().numpy()
    df["pred_similarity"] = sims

    corr, _ = spearmanr(df["score"], df["pred_similarity"])
    print(f"Spearman correlation: {corr:.4f}")

    df.to_csv("data/result.csv", index=False)

if __name__ == "__main__":
    main()
