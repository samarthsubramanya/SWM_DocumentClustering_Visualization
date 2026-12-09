# scikit-learn baselines on 20 Newsgroups

17,090 cleaned posts (same filter as the pipeline), TF-IDF with 22,925 terms, k = 20, seeds [42, 43, 44].

## Unsupervised clustering (labels used only to score)

| Run | NMI | ARI | Homogeneity | Completeness | Purity | Silhouette |
|---|---|---|---|---|---|---|
| tfidf__kmeans | 0.360 ± 0.002 | 0.097 ± 0.003 | 0.329 ± 0.002 | 0.396 ± 0.002 | 0.362 ± 0.018 | 0.010 ± 0.000 |
| tfidf_lsa100__kmeans | 0.421 ± 0.009 | 0.221 ± 0.011 | 0.410 ± 0.008 | 0.431 ± 0.011 | 0.437 ± 0.013 | 0.106 ± 0.003 |

## Supervised classification (trained on labels; an upper bound, not clustering)

Train 10,305 posts, test 6,785 posts (by-date split).

| Model | Accuracy | Macro F1 | NMI | ARI |
|---|---|---|---|---|
| ridge | 0.728 | 0.714 | 0.618 | 0.543 |
| linear_svc | 0.733 | 0.714 | 0.628 | 0.551 |
| logistic_regression | 0.724 | 0.713 | 0.615 | 0.536 |
| complement_nb | 0.739 | 0.714 | 0.639 | 0.564 |

Weakest classes (F1): talk.religion.misc 0.20, talk.politics.misc 0.51, alt.atheism 0.52, sci.electronics 0.60, comp.os.ms-windows.misc 0.65
