# Sentence Similarity based NLP Mini Project

This project implements a lightweight NLP pipeline to measure semantic similarity between sentence pairs
using Transformer-based sentence embeddings.
The focus is not only on achieving high quantitative performance,
but also on analyzing reasoning limitations through failure case analysis.

---

## Quick start | 실행 안내

| File | Purpose |
| --- | --- |
| [embedder.py](embedder.py) | Sentence embedding and cosine similarity |
| [evaluate.py](evaluate.py) | CSV evaluation command |
| [analysis.ipynb](analysis.ipynb) | Dataset sampling, visualization and failure analysis |
| [data/sts_analysis_result.csv](data/sts_analysis_result.csv) | Saved 200-pair analysis table |
| [output.png](output.png) | Saved figure |

```sh
python -m pip install -r requirements.txt
python evaluate.py
```

The command re-evaluates the sentence pairs in the saved analysis table and writes new results to `outputs/sts_result.csv`. The first run may download the embedding model. Original results stay in `data/`.

다른 CSV를 평가하려면 `sentence1`, `sentence2`, `score` 열을 준비하고 경로를 지정합니다.

```sh
python evaluate.py --input path/to/pairs.csv --output outputs/custom_result.csv
```

To reproduce the sampling and plots, open `analysis.ipynb` in Jupyter with the repository root as the working directory. The notebook uses the `datasets`, `matplotlib` and `scipy` dependencies included in `requirements.txt`.

## Motivation

In previous Computer Vision projects, I observed that high numerical metrics do not always align
with actual human perception.
To examine whether a similar gap exists in Natural Language Processing,
this project explores sentence-level semantic similarity and investigates cases
where model predictions diverge from human judgments.

---

## Dataset

- **GLUE STS Benchmark (Semantic Textual Similarity)**
- Each sample consists of:
  - sentence1
  - sentence2
  - human-annotated similarity score (0–5)

For efficient experimentation and analysis, a subset of 200 sentence pairs
was randomly sampled from the training and validation splits.

---

## Methodology

1. Encode sentences using a pretrained Transformer-based sentence embedding model  
   (`all-MiniLM-L6-v2`)
2. Compute cosine similarity between sentence embeddings
3. Compare predicted similarity scores with ground truth annotations
4. Evaluate correlations and analyze failure cases

---

## Evaluation Metrics

- **Spearman Correlation** (ranking consistency)
- **Pearson Correlation** (linear correlation)

---

## Results

- **Spearman correlation:** 0.805  
- **Pearson correlation:** 0.845  

The results indicate that sentence embeddings capture overall semantic similarity effectively,
even without task-specific fine-tuning.

---

## Failure Case Analysis

Despite strong overall performance, several failure cases were observed:

- Sentences with strong lexical and structural overlap but different temporal or contextual meanings
  were assigned overly high similarity scores.
- News headlines sharing identical templates but referring to different dates or events
  were frequently misclassified as highly similar.
- Fine-grained semantic differences were often overlooked when surface-level wording was similar.

These observations highlight the limitation of embedding-based cosine similarity
in capturing temporal and contextual reasoning.

---

## Conclusion

This project demonstrates that embedding-based semantic similarity provides a strong baseline,
while also revealing its limitations in fine-grained reasoning.
The analysis suggests that reasoning-aware representations or objectives
are necessary to better capture contextual and temporal distinctions in language.

---

## Tech Stack

- Python
- PyTorch
- HuggingFace Transformers
- Sentence-Transformers
- pandas, numpy, matplotlib

---

## Future Work

- Explore cross-encoder models for improved reasoning
- Investigate reasoning-focused training objectives
- Extend experiments to larger or domain-specific datasets

# 문장 유사도 기반 NLP 미니 프로젝트

본 프로젝트는 Transformer 기반 문장 임베딩을 활용하여
문장 쌍 간 의미적 유사도를 계산하는 간단한 NLP 파이프라인을 구현합니다.
단순한 성능 수치 달성을 넘어,
실패 사례 분석을 통해 모델의 추론 한계를 이해하는 것을 목표로 합니다.

---

## 프로젝트 배경

기존 Computer Vision 프로젝트를 수행하며,
정량적 성능 지표가 항상 실제 사용자 인식과 일치하지 않는다는 문제를 경험했습니다.
이와 유사한 현상이 자연어 처리 영역에서도 나타나는지를 확인하기 위해,
본 프로젝트에서는 문장 수준 의미 유사도 문제를 다루고
모델 예측과 사람 판단 간의 차이를 분석합니다.

---

## 데이터셋

- **GLUE STS Benchmark (Semantic Textual Similarity)**
- 각 샘플은 다음으로 구성됩니다:
  - sentence1
  - sentence2
  - 사람 주석 기반 유사도 점수 (0–5)

분석 중심의 실험을 위해,
학습 및 검증 데이터 중 200개 문장 쌍을 무작위로 추출하여 사용했습니다.

---

## 방법론

1. 사전 학습된 Transformer 기반 문장 임베딩 모델  
   (`all-MiniLM-L6-v2`)을 사용하여 문장 임베딩 생성
2. 문장 임베딩 간 cosine similarity 계산
3. 예측 유사도와 실제 유사도 점수 비교
4. 상관계수 기반 정량 평가 및 실패 사례 분석

---

## 평가 지표

- **Spearman 상관계수** (유사도 순위 일관성)
- **Pearson 상관계수** (선형 상관관계)

---

## 실험 결과

- **Spearman correlation:** 0.805  
- **Pearson correlation:** 0.845  

Fine-tuning 없이도,
문장 임베딩이 전반적인 의미 유사도를 효과적으로 포착함을 확인할 수 있습니다.

---

## 실패 사례 분석

전체적인 성능은 우수했지만, 다음과 같은 실패 사례가 관찰되었습니다:

- 어휘 및 문장 구조가 매우 유사하지만,
  날짜나 사건 맥락이 다른 문장들이 과도하게 높은 유사도로 평가됨
- 동일한 뉴스 템플릿을 사용하지만 서로 다른 사건을 다루는 문장들이
  의미적으로 동일하다고 판단되는 문제
- 표면적 표현이 유사한 경우,
  미세한 의미 차이를 충분히 반영하지 못함

이는 cosine similarity 기반 문장 임베딩이
시간적·맥락적 추론을 명시적으로 수행하지 못하는 한계를 보여줍니다.

---

## 결론

본 프로젝트는 문장 임베딩 기반 의미 유사도가 강력한 기준선임을 확인함과 동시에,
정교한 추론이 필요한 상황에서는 한계를 가진다는 점을 보여줍니다.
향후에는 추론을 고려한 표현 학습이나 학습 목표가 필요함을 시사합니다.

---

## 사용 기술

- Python
- PyTorch
- HuggingFace Transformers
- Sentence-Transformers
- pandas, numpy, matplotlib

---

## 향후 과제

- Cross-encoder 기반 모델 적용
- 추론 중심 학습 목표 탐색
- 대규모 또는 도메인 특화 데이터셋으로 확장
