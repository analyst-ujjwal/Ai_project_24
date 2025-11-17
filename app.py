import streamlit as st
from src.preprocess import load_data
from src.embedder import EmbeddingModel
from src.recommender import NewsRecommender

st.set_page_config(page_title="News Recommender", layout="wide")

@st.cache_resource
def init_system():
    df = load_data("data/news.csv")
    embedder = EmbeddingModel()
    recommender = NewsRecommender(df["text"].tolist(), embedder)
    return df, recommender

df, recommender = init_system()

st.title("📰 News Recommender — TF-IDF + Embeddings")

query = st.text_input("Search topic (e.g., AI, space, stock market, cancer)")

if query:
    idx = recommender.recommend(query)
    article = df.loc[idx]

    st.subheader("Top Recommended Article")
    st.markdown(f"### {article['title']}")
    st.write(article['content'])
