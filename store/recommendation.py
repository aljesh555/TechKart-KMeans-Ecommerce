"""
TechKart Recommendation Engine — K-Means Clustering
=====================================================
Groups products into clusters based on feature vectors built from
price, category, and tags. Products in the same cluster as the
viewed product are recommended, ranked by Euclidean distance
to the viewed product within the cluster.

Features used:
    - Price (min-max normalized)
    - Category (one-hot encoded)
    - Tags (TF-IDF vectorized)
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack
from .models import Product


def get_recommendations(product: Product, count: int = 4) -> list:
    """
    Return the top `count` recommended products using K-Means clustering.

    Steps:
        1. Build feature vectors for all products (price + category + tags)
        2. Run K-Means to group products into clusters
        3. Find the cluster of the current product
        4. Rank same-cluster products by Euclidean distance
        5. Return the closest `count` products
    """

    all_products = list(Product.objects.select_related('category').all())

    if len(all_products) < 2:
        return []

    product_ids = [p.id for p in all_products]

    try:
        source_index = product_ids.index(product.id)
    except ValueError:
        return []

    # ── 1. Price Feature (Min-Max Normalized) ─────────────────────────────
    prices = np.array([[float(p.price)] for p in all_products])
    scaler = MinMaxScaler()
    price_features = scaler.fit_transform(prices)

    # ── 2. Category Feature (One-Hot Encoded) ─────────────────────────────
    category_ids = list({p.category_id for p in all_products})
    category_ids.sort()
    cat_index_map = {cid: i for i, cid in enumerate(category_ids)}
    num_categories = len(category_ids)

    category_features = np.zeros((len(all_products), num_categories))
    for i, p in enumerate(all_products):
        category_features[i][cat_index_map[p.category_id]] = 1.0

    # ── 3. Tags Feature (TF-IDF Vectorized) ───────────────────────────────
    tag_texts = [p.tags if p.tags else "" for p in all_products]
    tfidf = TfidfVectorizer()
    tag_features = tfidf.fit_transform(tag_texts)

    # ── 4. Combine All Features ───────────────────────────────────────────
    combined_features = hstack([
        price_features,
        category_features,
        tag_features,
    ]).toarray()

    # ── 5. K-Means Clustering ─────────────────────────────────────────────
    n_products = len(all_products)
    k = max(2, min(n_products // 3, 8))

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(combined_features)

    # ── 6. Find Same-Cluster Products ─────────────────────────────────────
    source_cluster = labels[source_index]
    source_vector = combined_features[source_index]

    candidates = []
    for i, p in enumerate(all_products):
        if i == source_index:
            continue
        if labels[i] == source_cluster:
            distance = np.linalg.norm(source_vector - combined_features[i])
            candidates.append((p, distance))

    # ── 7. If not enough in same cluster, add nearest from other clusters ─
    if len(candidates) < count:
        for i, p in enumerate(all_products):
            if i == source_index:
                continue
            if labels[i] != source_cluster:
                distance = np.linalg.norm(source_vector - combined_features[i])
                candidates.append((p, distance))

    # ── 8. Sort by Distance (closest = most similar) ──────────────────────
    candidates.sort(key=lambda x: x[1])
    top = candidates[:count]

    # ── 9. Convert Distance to Similarity Percentage (0-100) ──────────────
    if top:
        max_dist = max(d for _, d in top) if len(top) > 1 else top[0][1]
        if max_dist == 0:
            return [(p, 100) for p, _ in top]
        return [(p, round(max(0, 100 * (1 - d / (max_dist * 1.5))))) for p, d in top]

    return []
