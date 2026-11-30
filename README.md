# Sentiment Analysis of Tweets (Sentiment140)

Final project for **Topics in CS 1** (instructor: Dr. Bouziane Brik), by Ayah Daoud Aldhaher and Maryam Muhammad Yusuf.

This project benchmarks eight sentiment classifiers on [Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140), 1.6 million tweets labelled positive or negative by the emoticons they contained. It focuses on careful evaluation. No user appears in more than one of the training, validation and test sets. The gaps between models are tested for statistical significance, and the models are checked against tweets labelled by people.

## Results

Test set: 154,259 tweets from users never seen in training. Rows are sorted by validation accuracy.

| Model | Test accuracy | F1 | ROC-AUC | Training time (s) |
|---|---|---|---|---|
| **Twitter-RoBERTa (fine-tuned)** | **86.86%** (95% CI 86.68–87.02%) | 0.868 | 0.943 | 481 (GPU) |
| Stacked ensemble (all 5) | 83.26% | 0.833 | 0.911 | 182 |
| Averaging ensemble (NB + LR + NB-LR) | 83.15% | 0.832 | 0.909 | 119 |
| Linear SVM | 83.10% | 0.832 | 0.909 | 53 |
| NB-LR | 82.97% | 0.831 | 0.907 | 60 |
| Logistic regression | 83.07% | 0.831 | 0.908 | 58 |
| SGD (modified Huber) | 82.31% | 0.825 | 0.903 | 10 |
| Multinomial Naive Bayes | 81.28% | 0.810 | 0.892 | 1 |

- **Twitter-RoBERTa is significantly better than every other model** (McNemar's test, Holm-adjusted p < 0.05), even though it was fine-tuned on only 200,000 tweets for one epoch.
- **The top five classical models are within 0.3 points of each other**, so the choice between them can be made on speed.
- **The models agree with people.** On 359 hand-labelled tweets, Twitter-RoBERTa scores 84.7% (±3.7%) and the classical models 81.1–82.7%. That is in line with the 83.0% reported by Go et al. (2009) on the same tweets.
- **User overlap barely matters.** A random split instead of a user-disjoint one changes accuracy by only 0.12 points.
- **Low-confidence filter.** Flagging predictions with P(positive) between 0.25 and 0.75 raises Twitter-RoBERTa's accuracy to 91.7% on the 84% of tweets it still answers. It does **not** detect neutral tweets, because the models were trained on positive and negative tweets only.

![Test accuracy and training time](figures/test_accuracy_and_training_time.png)
![ROC and calibration curves](figures/roc_and_calibration.png)

## What's in this repository

| File | What it is |
|---|---|
| `Sentiment140_Sentiment_Analysis.ipynb` | The full pipeline with the outputs of the final run: data loading, cleaning, user-disjoint split, TF-IDF features, tuning, training, significance tests, error analysis, human-label check and a "try it yourself" demo |
| `sentiment140.py` | Text cleaning, the custom models (NB-LR, ensembles, Platt scaling) and a command-line predictor. The notebook writes this file itself |
| `requirements.txt` | Python packages |
| `figures/` | Figures from the final run |

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/) and choose **Runtime → Change runtime type → T4 GPU**. The GPU is only needed for the transformer (section 11); set `RUN_TRANSFORMER = False` to run on a CPU.
2. Run all cells. The dataset downloads automatically from Kaggle through `kagglehub`, and the hand-labelled test set from the original Stanford release.
3. Section 18 saves the trained models to `sentiment140_models.joblib`. With that file and `sentiment140.py` in the same folder, you can classify text from the command line:

```bash
pip install -r requirements.txt
python sentiment140.py "what a great day!" "this is so annoying"
```

The full run takes roughly 20–30 minutes on a Colab T4 runtime. Tuning (section 9) and the user-split check (section 17) can each be switched off with their `RUN_…` flags.

## Limitations

- The labels come from emoticons rather than people, so some are wrong.
- The models only know positive and negative; there is no neutral class.
- The data is English Twitter from 2009.
- TF-IDF features miss sarcasm and longer-range negation.

## References

- A. Go, R. Bhayani, and L. Huang, "Twitter sentiment classification using distant supervision," CS224N Project Report, Stanford Univ., 2009.
- S. Wang and C. D. Manning, "Baselines and bigrams: Simple, good sentiment and topic classification," in *Proc. ACL*, 2012, pp. 90–94.
- F. Barbieri, J. Camacho-Collados, L. Espinosa Anke, and L. Neves, "TweetEval: Unified benchmark and comparative evaluation for tweet classification," in *Findings of EMNLP 2020*, pp. 1644–1650. Model: [cardiffnlp/twitter-roberta-base](https://huggingface.co/cardiffnlp/twitter-roberta-base).
- F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
