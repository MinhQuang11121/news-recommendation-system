
import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

TOPIC_KEYWORDS = {
    "politics": ["election", "government", "policy", "senate", "congress", "vote"],
    "tech": ["ai", "machine learning", "blockchain", "startup", "software", "cloud"],
    "sports": ["football", "basketball", "olympics", "score", "team", "coach"],
    "finance": ["stock", "market", "investment", "economy", "bitcoin", "bank"],
    "health": ["covid", "vaccine", "doctor", "health", "mental", "fitness"]
}

def gen_article(topic, idx):
    kw = TOPIC_KEYWORDS[topic]
    title = f"{topic.title()} news {idx}: {random.choice(kw).title()} updates"
    # create content mixing keywords and filler
    filler = " ".join(["this is an example sentence"] * 10)
    content = " ".join([f"{random.choice(kw)}" for _ in range(30)]) + " " + filler
    return title, content

def create_synthetic_dataset(num_articles=1000, num_users=50, interactions_per_user=50, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    topics = list(TOPIC_KEYWORDS.keys())
    articles = []
    for i in range(num_articles):
        topic = random.choice(topics)
        title, content = gen_article(topic, i)
        pub_time = datetime.utcnow() - timedelta(days=random.randint(0, 30))
        articles.append({
            "article_id": i,
            "title": title,
            "content": content,
            "topic": topic,
            "published_at": pub_time
        })
    articles_df = pd.DataFrame(articles)

    interactions = []
    for user_id in range(num_users):
        # choose a preferred topic for the user with some randomness
        preferred = random.choice(topics)
        for j in range(interactions_per_user):
            # bias interactions toward preferred topic
            if random.random() < 0.7:
                candidate = articles_df[articles_df.topic == preferred].sample(1).iloc[0]
            else:
                candidate = articles_df.sample(1).iloc[0]
            clicked = 1 if random.random() < (0.15 + (0.4 if candidate.topic == preferred else 0.0)) else 0
            interactions.append({
                "user_id": user_id,
                "article_id": int(candidate.article_id),
                "timestamp": datetime.utcnow() - timedelta(days=random.randint(0, 30)),
                "clicked": clicked
            })
    interactions_df = pd.DataFrame(interactions)
    return articles_df, interactions_df

if __name__ == "__main__":
    articles, interactions = create_synthetic_dataset(num_articles=500, num_users=30, interactions_per_user=40)
    articles.to_csv("articles.csv", index=False)
    interactions.to_csv("interactions.csv", index=False)
    print("Saved articles.csv and interactions.csv")

import pandas as pd

def load_articles(path="articles.csv"):
    df = pd.read_csv(path, parse_dates=["published_at"])
    return df

def load_interactions(path="interactions.csv"):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df

import re
import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import numpy as np

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOPWORDS = stopwords.words("english")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def prepare_vectorizers(corpus, max_features=5000):
    """
    Return fitted CountVectorizer and TfidfVectorizer (scikit-learn).
    corpus: iterable of raw texts.
    """
    vect_count = CountVectorizer(max_df=0.9, min_df=2, max_features=max_features, stop_words=STOPWORDS)
    X_count = vect_count.fit_transform(corpus)
    vect_tfidf = TfidfVectorizer(max_df=0.9, min_df=2, max_features=max_features, stop_words=STOPWORDS)
    X_tfidf = vect_tfidf.fit_transform(corpus)
    return vect_count, vect_tfidf, X_count, X_tfidf

def preprocess_articles(df, text_col="content"):
    df = df.copy()
    df["cleaned"] = df[text_col].fillna("").apply(clean_text)
    return df

from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm

# Use a small model by default for demo; in production choose a larger model
MODEL_NAME = "all-MiniLM-L6-v2"

class BertEmbedder:
    def __init__(self, model_name=MODEL_NAME, device="cpu"):
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts, batch_size=32, normalize=True):
        embs = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
        if normalize:
            # L2 normalize
            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
            embs = embs / norms
        return embs

import numpy as np

def build_lda_model(texts_tokenized, num_topics=10, passes=10):
    """
    Dummy LDA model - returns None since we use synthetic topics
    """
    return None, None, None

def get_topic_distribution(lda_model, dictionary, text_tokens, num_topics=None):
    """
    Not used - topics from synthetic data
    """
    return np.zeros(num_topics or 5)

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def build_features(interactions, articles, article_embs, user_profiles, top_k_sim=50):
    """
    interactions: DataFrame with columns [user_id, article_id, clicked, timestamp]
    articles: DataFrame with article metadata (article_id, published_at, ...)
    article_embs: numpy array aligned by article index (assume article_id is 0..N-1)
    user_profiles: dict user_id -> embedding
    Returns features DataFrame and labels
    """
    rows = []
    for _, row in interactions.iterrows():
        uid = row.user_id
        aid = int(row.article_id)
        clicked = int(row.clicked)
        user_emb = user_profiles.get(uid)
        if user_emb is None:
            # cold-start user: zeros
            user_emb = np.zeros(article_embs.shape[1])
        # similarity (cosine because embeddings normalized)
        sim = float(np.dot(user_emb, article_embs[aid]))
        # article popularity (count of interactions)
        rows.append({
            "user_id": uid,
            "article_id": aid,
            "sim": sim,
            "clicked": clicked
        })
    df = pd.DataFrame(rows)
    return df

def train_ctr_model(features_df, label_col="clicked"):
    X = features_df[["sim"]].values
    y = features_df[label_col].values
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val)
    params = {
        "objective": "binary",
        "metric": "auc",
        "verbose": -1,
        "boosting_type": "gbdt"
    }
    bst = lgb.train(params, train_data, valid_sets=[val_data], num_boost_round=100, callbacks=[lgb.early_stopping(10)])
    yhat = bst.predict(X_val)
    auc = roc_auc_score(y_val, yhat) if len(np.unique(y_val))>1 else 0.5
    print(f"CTR model validation AUC: {auc:.4f}")
    return bst

def predict_ctr(bst, sim_values):
    X = np.array(sim_values).reshape(-1,1)
    return bst.predict(X)

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import math

def build_user_profile(user_id, interactions, article_embs, recent_k=20):
    """
    interactions: dataframe with user_id, article_id, timestamp
    article_embs: numpy array with embedding per article index
    Returns vector: aggregated user embedding
    Simple strategy: average of last K read article embeddings (optionally weighted by recency)
    """
    user_hist = interactions[interactions.user_id == user_id].sort_values("timestamp", ascending=False).head(recent_k)
    if user_hist.empty:
        return np.zeros(article_embs.shape[1])
    embs = article_embs[user_hist.article_id.values]
    # weight by recency (exponential decay)
    n = len(embs)
    weights = np.exp(-np.arange(n)/n)
    weights = weights.reshape(-1,1)
    user_vec = (embs * weights).sum(axis=0) / (weights.sum()+1e-12)
    # normalize
    norm = np.linalg.norm(user_vec)
    if norm > 0:
        user_vec = user_vec / norm
    return user_vec

def score_candidates(user_vec, candidate_embs):
    # embeddings assumed normalized -> dot product = cosine
    sims = np.dot(candidate_embs, user_vec)
    return sims

def mmr_rerank(candidate_ids, candidate_embs, candidate_topics, relevance_scores, top_k=10, lambda_param=0.6):
    """
    candidate_ids: list of ids
    candidate_embs: numpy array (N x d) normalized
    candidate_topics: numpy array (N x T) topic distributions (for diversity)
    relevance_scores: numpy array of base relevance (e.g., combined content+ctr)
    Returns list of selected candidate_ids in order.
    We'll implement MMR using embedding similarity for redundancy and topic distance for diversity via topic distributions.
    """
    N = len(candidate_ids)
    if top_k >= N:
        # sort by relevance
        idxs = np.argsort(-relevance_scores)
        return [candidate_ids[i] for i in idxs]

    selected = []
    selected_idx = []

    # precompute pairwise similarities for redundancy (embedding cosine)
    pairwise_sim = cosine_similarity(candidate_embs)

    # for topic diversity, we use cosine between topic distributions (higher = similar), so we subtract
    topic_sim = cosine_similarity(candidate_topics)

    # normalized relevance
    rel = (relevance_scores - relevance_scores.min()) / (relevance_scores.max() - relevance_scores.min() + 1e-12)

    # pick the highest relevance to start
    first = np.argmax(rel)
    selected_idx.append(first)
    while len(selected_idx) < top_k:
        mmr_scores = []
        for i in range(N):
            if i in selected_idx:
                mmr_scores.append(-1e9)
                continue
            # redundancy: max similarity to already selected
            max_red = max(pairwise_sim[i,j] for j in selected_idx) if selected_idx else 0.0
            # topic redundancy: max topic similarity with selected
            max_topic = max(topic_sim[i,j] for j in selected_idx) if selected_idx else 0.0
            diversity_penalty = 0.5*max_red + 0.5*max_topic
            score = lambda_param * rel[i] - (1 - lambda_param) * diversity_penalty
            mmr_scores.append(score)
        next_idx = int(np.argmax(mmr_scores))
        selected_idx.append(next_idx)
    return [candidate_ids[i] for i in selected_idx]

def recommend_for_user(user_id, articles_df, article_embs, article_topics, interactions, ctr_model=None, top_k=10, lambda_mmr=0.6):
    """
    Steps:
    - build user profile embedding
    - compute similarity to each article
    - compute predicted CTR if model provided
    - combine signals (weighted)
    - filter out articles already read recently
    - apply MMR reranking using article embedding and topic distribution
    """
    user_vec = build_user_profile(user_id, interactions, article_embs)
    sims = np.dot(article_embs, user_vec)  # cosine if normalized
    # combine with CTR if available
    if ctr_model is not None:
        ctr_preds = ctr_model.predict(sims.reshape(-1,1))
        # combine: weighted sum
        combined = 0.6 * sims + 0.4 * ctr_preds
    else:
        combined = sims

    # filter already seen articles
    seen = set(interactions[interactions.user_id == user_id].article_id.values)
    candidate_mask = [i not in seen for i in articles_df.article_id.values]
    candidate_ids = articles_df.article_id.values[candidate_mask].tolist()
    candidate_embs = article_embs[candidate_mask]
    candidate_topics = article_topics[candidate_mask]
    candidate_scores = combined[candidate_mask]

    # apply MMR rerank
    selected_ids = mmr_rerank(candidate_ids, candidate_embs, candidate_topics, candidate_scores, top_k=top_k, lambda_param=lambda_mmr)
    return selected_ids

"""
Demo pipeline:
1. Create synthetic data (or load real)
2. Preprocess and vectorize text
3. Compute BERT embeddings for articles
4. Train LDA on tokenized text -> get per-article topic distributions
5. Build user profiles from interactions
6. Train CTR model on interactions (using similarity as single feature)
7. Recommend for some users with MMR diversity-aware reranking
"""
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
nltk.download("punkt", quiet=True)

def tokenize_for_lda(text):
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if len(t) > 2]
    return tokens

def main():
    print("Generating synthetic data...")
    articles_df, interactions_df = create_synthetic_dataset(num_articles=800, num_users=40, interactions_per_user=60)
    articles_df = preprocess_articles(articles_df, text_col="content")

    print("Preparing vectorizers (Count/TF-IDF)...")
    vect_count, vect_tfidf, X_count, X_tfidf = prepare_vectorizers(articles_df.cleaned.values, max_features=5000)

    print("Computing BERT embeddings for articles...")
    embedder = BertEmbedder()
    article_texts = (articles_df.title + ". " + articles_df.cleaned).values
    article_embs = embedder.encode(article_texts, batch_size=64, normalize=True)
    print("Article embeddings shape:", article_embs.shape)

    print("Training LDA...")
    tokenized = [tokenize_for_lda(t) for t in articles_df.cleaned.values]
    lda_model, dictionary, corpus = build_lda_model(tokenized, num_topics=10, passes=10)
    article_topics = np.vstack([get_topic_distribution(lda_model, dictionary, tokens) for tokens in tokenized])
    print("Article topics shape:", article_topics.shape)

    print("Building user profiles...")
    # Map article_id to index in article_embs: here synthetic datasets use article_id == index
    users = interactions_df.user_id.unique().tolist()
    user_profiles = {}
    for uid in users:
        user_profiles[uid] = build_user_profile(uid, interactions_df, article_embs, recent_k=30)

    print("Preparing CTR training data...")
    features_df = build_features(interactions_df, articles_df, article_embs, user_profiles)
    print("Training CTR model (LightGBM)...")
    ctr_bst = train_ctr_model(features_df)

    print("Running recommendations for sample users...")
    for uid in users[:5]:
        recs = recommend_for_user(uid, articles_df, article_embs, article_topics, interactions_df, ctr_model=ctr_bst, top_k=10, lambda_mmr=0.6)
        print(f"User {uid} recommendations (top 10 article ids): {recs}")

    # Save models for UI
    import joblib
    joblib.dump(ctr_bst, 'ctr_bst.pkl')
    joblib.dump(user_profiles, 'user_profiles.pkl')
    joblib.dump(article_embs, 'article_embs.pkl')
    joblib.dump(articles_df, 'articles_df.pkl')
    joblib.dump(article_topics, 'article_topics.pkl')
    joblib.dump(interactions_df, 'interactions_df.pkl')
    print("Models saved for UI demo.")

if __name__ == "__main__":
    main()


