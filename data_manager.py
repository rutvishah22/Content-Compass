# data_manager.py
import os
import re
from typing import Tuple, List
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

def clean_caption(text: str) -> str:
    if pd.isna(text) or text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)     # remove urls
    text = re.sub(r'@\w+', '', text)        # remove mentions
    text = re.sub(r'[^a-z\s]', ' ', text)   # keep letters & spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_csv(path: str) -> pd.DataFrame:
    """Load CSV into DataFrame (raises on error)."""
    df = pd.read_csv(path)
    return df

def preprocess_df(df: pd.DataFrame, drop_raw_caption: bool=False) -> pd.DataFrame:
    """Run the cleaning & feature engineering pipeline from your notebook."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Date
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Numeric conversions
    numeric_cols = ['likes','comments','shares','saves','reach','views']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Avoid divide-by-zero reach
    if 'reach' in df.columns:
        df['reach'] = df['reach'].replace(0, np.nan)

    # Sort by date if present
    if 'date' in df.columns:
        df = df.sort_values('date').reset_index(drop=True)

    # Engineered metrics
    engagement_cols = [c for c in ['likes','comments','shares','saves'] if c in df.columns]
    if engagement_cols:
        df['total_engagement'] = df[engagement_cols].sum(axis=1, skipna=True)
    else:
        df['total_engagement'] = 0

    df['engagement_rate'] = df['total_engagement'] / df['reach'] if 'reach' in df.columns else np.nan

    # Individual rates (safe)
    df['like_rate'] = df['likes'] / df['reach'] if 'likes' in df.columns and 'reach' in df.columns else np.nan
    df['comment_rate'] = df['comments'] / df['reach'] if 'comments' in df.columns and 'reach' in df.columns else np.nan
    df['share_rate'] = df['shares'] / df['reach'] if 'shares' in df.columns and 'reach' in df.columns else np.nan
    df['save_rate'] = df['saves'] / df['reach'] if 'saves' in df.columns and 'reach' in df.columns else np.nan

    # Temporal features
    if 'date' in df.columns:
        df['day_of_week'] = df['date'].dt.day_name()
        df['month'] = df['date'].dt.month_name()

    # Clean captions
    if 'caption' in df.columns:
        df['clean_caption'] = df['caption'].apply(clean_caption)
        if drop_raw_caption:
            df = df.drop(columns=['caption'])
    else:
        df['clean_caption'] = ""

    return df

def extract_top_keywords(df: pd.DataFrame, top_n:int=30) -> pd.DataFrame:
    vec = CountVectorizer(stop_words='english', max_features=top_n)
    X = vec.fit_transform(df['clean_caption'].fillna(''))
    keywords = pd.DataFrame({
        'keyword': vec.get_feature_names_out(),
        'freq': X.toarray().sum(axis=0)
    }).sort_values('freq', ascending=False).reset_index(drop=True)
    return keywords

def sample_posts_for_keyword(df: pd.DataFrame, keyword: str, top_k:int=3):
    mask = df['clean_caption'].str.contains(r'\b' + re.escape(keyword) + r'\b', na=False)
    sample = df[mask].sort_values('engagement_rate', ascending=False).head(top_k)
    return sample
