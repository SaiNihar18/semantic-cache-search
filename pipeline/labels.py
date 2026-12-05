"""Readable names for clusters: the words that set each one apart (class-based TF-IDF)."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

# Common in newsgroup chatter but say nothing about a topic
EXTRA_STOP_WORDS = {
    "article", "writes", "wrote", "just", "don", "like", "know", "think", "people", "does", "doesn",
    "didn", "isn", "good", "time", "make", "way", "really", "say", "said", "thanks", "use", "used",
    "want", "need", "new", "right", "thing", "things", "going", "got", "lot", "email", "post",
}


def describe(posts, dominant, n_clusters, n_words=5):
    """[(words, categories, size)] for every cluster; posts and dominant are aligned."""
    vectorizer = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS),
                                 token_pattern=r"(?u)\b[a-z][a-z]{2,}\b", min_df=2, max_df=0.5)
    counts = vectorizer.fit_transform(f"{p['subject']} {p['body']}" for p in posts)
    words = vectorizer.get_feature_names_out()
    dominant = np.asarray(dominant)
    per_cluster = np.vstack([np.asarray(counts[dominant == c].sum(axis=0)).ravel()
                             for c in range(n_clusters)]).astype(float)

    frequency = per_cluster / np.maximum(per_cluster.sum(axis=1, keepdims=True), 1)
    rarity = np.log(1 + per_cluster.sum() / n_clusters / np.maximum(per_cluster.sum(axis=0), 1))
    score = frequency * rarity

    result = []
    for c in range(n_clusters):
        members = [p for p, d in zip(posts, dominant) if d == c]
        folders = Counter(p["category"] for p in members).most_common(3)
        result.append(([str(words[i]) for i in score[c].argsort()[::-1][:n_words]],
                       [[name, round(n / len(members), 2)] for name, n in folders],
                       len(members)))
    return result
