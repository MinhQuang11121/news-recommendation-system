import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import math

# Load data
articles_df = joblib.load('articles_df.pkl')
article_embs = joblib.load('article_embs.pkl')
user_profiles = joblib.load('user_profiles.pkl')
ctr_bst = joblib.load('ctr_bst.pkl')
article_topics = joblib.load('article_topics.pkl')
interactions_df = joblib.load('interactions_df.pkl')

def build_user_profile(user_id, interactions, article_embs, recent_k=20):
    user_hist = interactions[interactions.user_id == user_id].sort_values("timestamp", ascending=False).head(recent_k)
    if user_hist.empty:
        return np.zeros(article_embs.shape[1])
    embs = article_embs[user_hist.article_id.values]
    n = len(embs)
    weights = np.exp(-np.arange(n)/n)
    weights = weights.reshape(-1,1)
    user_vec = (embs * weights).sum(axis=0) / (weights.sum()+1e-12)
    norm = np.linalg.norm(user_vec)
    if norm > 0:
        user_vec = user_vec / norm
    return user_vec

def score_candidates(user_vec, candidate_embs):
    sims = np.dot(candidate_embs, user_vec)
    return sims

def mmr_rerank(candidate_ids, candidate_embs, candidate_topics, relevance_scores, top_k=10, lambda_param=0.6):
    N = len(candidate_ids)
    if top_k >= N:
        idxs = np.argsort(-relevance_scores)
        return [candidate_ids[i] for i in idxs]

    selected = []
    selected_idx = []

    pairwise_sim = cosine_similarity(candidate_embs)
    topic_sim = cosine_similarity(candidate_topics)

    rel = (relevance_scores - relevance_scores.min()) / (relevance_scores.max() - relevance_scores.min() + 1e-12)

    first = np.argmax(rel)
    selected_idx.append(first)
    while len(selected_idx) < top_k:
        mmr_scores = []
        for i in range(N):
            if i in selected_idx:
                mmr_scores.append(-1e9)
                continue
            max_red = max(pairwise_sim[i,j] for j in selected_idx) if selected_idx else 0.0
            max_topic = max(topic_sim[i,j] for j in selected_idx) if selected_idx else 0.0
            diversity_penalty = 0.5*max_red + 0.5*max_topic
            score = lambda_param * rel[i] - (1 - lambda_param) * diversity_penalty
            mmr_scores.append(score)
        next_idx = int(np.argmax(mmr_scores))
        selected_idx.append(next_idx)
    return [candidate_ids[i] for i in selected_idx]

def recommend_for_user(user_id, articles_df, article_embs, article_topics, interactions, ctr_model=None, top_k=10, lambda_mmr=0.6):
    user_vec = build_user_profile(user_id, interactions, article_embs)
    sims = np.dot(article_embs, user_vec)
    if ctr_model is not None:
        ctr_preds = ctr_model.predict(sims.reshape(-1,1))
        combined = 0.6 * sims + 0.4 * ctr_preds
    else:
        combined = sims

    seen = set(interactions[interactions.user_id == user_id].article_id.values)
    candidate_mask = [i not in seen for i in articles_df.article_id.values]
    candidate_ids = articles_df.article_id.values[candidate_mask].tolist()
    candidate_embs = article_embs[candidate_mask]
    candidate_topics = article_topics[candidate_mask]
    candidate_scores = combined[candidate_mask]

    selected_ids = mmr_rerank(candidate_ids, candidate_embs, candidate_topics, candidate_scores, top_k=top_k, lambda_param=lambda_mmr)
    return selected_ids

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5em;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 1.5em;
        color: #2c3e50;
        margin-bottom: 15px;
    }
    .recommendation-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 5px solid #1f77b4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .topic-badge {
        display: inline-block;
        background-color: #e9ecef;
        color: #495057;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
    }
    .stats-box {
        background-color: #e3f2fd;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📰 News Recommendation System</div>', unsafe_allow_html=True)
st.markdown("**Hệ thống gợi ý tin tức thông minh sử dụng AI** - BERT embeddings, Topic Modeling, và MMR Reranking")

# Sidebar for user selection and stats
with st.sidebar:
    st.header("👤 User Selection")
    user_id = st.selectbox("Chọn User ID", sorted(user_profiles.keys()), help="Chọn ID người dùng để xem recommendations cá nhân hóa")
    
    st.header("📊 System Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Articles", len(articles_df))
        st.metric("Users", len(user_profiles))
    with col2:
        st.metric("Interactions", len(interactions_df))
        st.metric("Topics", article_topics.shape[1])
    
    st.markdown("---")
    st.markdown("**CTR Model AUC:** ~0.62")
    st.markdown("**Embedding Dim:** 384")
    st.markdown("**MMR Lambda:** 0.6")

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="sub-header">🎯 Personalized Recommendations</div>', unsafe_allow_html=True)
    
    if st.button("🚀 Get Recommendations", type="primary", use_container_width=True):
        with st.spinner("🔍 Analyzing user preferences and generating recommendations..."):
            recs = recommend_for_user(user_id, articles_df, article_embs, article_topics, interactions_df, ctr_model=ctr_bst, top_k=10, lambda_mmr=0.6)
        
        st.success(f"✅ Found {len(recs)} personalized recommendations for User {user_id}")
        
        for i, rec in enumerate(recs):
            article = articles_df[articles_df.article_id == rec].iloc[0]
            with st.container():
                st.markdown(f"""
                <div class="recommendation-card">
                    <h4>#{i+1} {article['title']}</h4>
                    <span class="topic-badge">{article['topic'].upper()}</span>
                    <p style="margin-top: 10px; color: #666;">{article['content'][:300]}...</p>
                    <small style="color: #999;">Published: {article['published_at'].strftime('%Y-%m-%d')}</small>
                </div>
                """, unsafe_allow_html=True)

with col2:
    st.markdown('<div class="sub-header">📈 User Insights</div>', unsafe_allow_html=True)
    
    # User history
    user_interactions = interactions_df[interactions_df.user_id == user_id]
    total_reads = len(user_interactions)
    click_rate = user_interactions.clicked.mean()
    
    st.markdown(f"""
    <div class="stats-box">
        <h5>User {user_id} Profile</h5>
        <p><strong>Total Articles Read:</strong> {total_reads}</p>
        <p><strong>Click Rate:</strong> {click_rate:.1%}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Topic preferences
    if total_reads > 0:
        read_articles = articles_df[articles_df.article_id.isin(user_interactions.article_id)]
        topic_counts = read_articles.topic.value_counts()
        st.markdown("**Topic Preferences:**")
        for topic, count in topic_counts.items():
            st.progress(count / total_reads, text=f"{topic.capitalize()}: {count}")
    
    # Recent activity
    st.markdown("**Recent Activity:**")
    recent = user_interactions.sort_values("timestamp", ascending=False).head(3)
    for _, row in recent.iterrows():
        article = articles_df[articles_df.article_id == row.article_id].iloc[0]
        status = "👍 Clicked" if row.clicked else "👎 Skipped"
        st.write(f"• {article['title'][:50]}... ({status})")

# Footer
st.markdown("---")
st.markdown("*Powered by BERT, LightGBM, and MMR Algorithm | Built with Streamlit*")