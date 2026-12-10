# Toxic Comment Classification

Multi-label classification of Wikipedia comments (Jigsaw Toxic Comment dataset) using classic NLP techniques: text preprocessing, an N-gram language model, three feature extraction methods, and Naive Bayes classifiers.

> Course project, CS411P – Natural Language Processing.

## Overview

The project has two parts:

1. **Text preprocessing and N-gram language model**
   - Sentence segmentation, cleaning (lowercasing, punctuation/digit and stop-word removal)
   - POS-aware lemmatization (compared against Porter stemming)
   - Bigram and trigram language models with `<s>` / `</s>` padding and sentence probabilities
2. **Feature extraction and classification**
   - Features: **Binary**, **Counting**, **TF-IDF**
   - One **Multinomial Naive Bayes** classifier per label (6 labels × 3 methods = 18 models)
   - Evaluation: accuracy, confusion matrix, precision, recall, F1

## Dataset

[Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data) (Kaggle): 159,571 comments, 6 labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`). Only ~10% of comments have at least one label.

The data is not included in this repository. See [`data/README.md`](data/README.md).

## Results

Average over the 6 labels (80/20 split, `random_state=42`):

| Method   | Accuracy | Precision | Recall | F1     |
|----------|----------|-----------|--------|--------|
| Binary   | 0.9760   | 0.5680    | 0.2821 | 0.3614 |
| Counting | 0.9760   | 0.5426    | 0.3687 | 0.4317 |
| TF-IDF   | 0.9670   | 0.6585    | 0.0545 | 0.0967 |

Key findings:
- Accuracy is misleading because the data is imbalanced: always predicting "not toxic" already gives ~90% on `toxic`.
- **Counting** gives the best balance between precision and recall (highest F1).
- **TF-IDF** with Naive Bayes is very precise but detects few toxic comments (recall 0.17 on `toxic`).
- Rare labels (`threat`, `identity_hate`) remain hard for all methods.

## Getting started

```bash
git clone https://github.com/basmadeniour/toxic-comment-classification.git
cd toxic-comment-classification

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# put train.csv inside data/ (see data/README.md), then:
jupyter notebook notebooks/Toxic_Comment_Classification.ipynb
```

NLTK resources (`punkt`, `stopwords`, `wordnet`, POS tagger) are downloaded automatically by the first cell.

## Tech stack

Python, pandas, NLTK, scikit-learn, Jupyter.

## Author

**Basma Deniour** – Computer Science student, Faculty of Computers and Information
[GitHub](https://github.com/basmadeniour) · [LinkedIn](https://www.linkedin.com/in/basmadeniour)

## License

MIT, see [LICENSE](LICENSE).