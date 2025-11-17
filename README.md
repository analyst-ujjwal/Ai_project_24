# Project - 24 News Recommender — TF-IDF + Sentence Embeddings

A simple hybrid news recommendation system combining:

• TF-IDF for keyword relevance  
• Sentence Embeddings for semantic similarity  

Uses Streamlit for UI and SentenceTransformers for embeddings.

## How to run
pip install -r requirements.txt  
streamlit run app.py

## Dataset
Place your news dataset inside /data/news.csv with columns:
id, title, content
