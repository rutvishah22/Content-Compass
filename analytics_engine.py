# analytics_engine.py
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def compute_analytics(df: pd.DataFrame) -> Dict[str, Any]:
    analytics = {}
    # engagement mean (safe)
    if 'engagement_rate' in df.columns and not df['engagement_rate'].isna().all():
        analytics['engagement_mean'] = float(df['engagement_rate'].mean())
    else:
        analytics['engagement_mean'] = None

    # top posts
    if 'engagement_rate' in df.columns:
        top_posts = df.sort_values('engagement_rate', ascending=False).head(6)
        analytics['top_posts'] = top_posts[['date','caption','engagement_rate','likes','reach']].to_dict(orient='records')
    else:
        analytics['top_posts'] = []

    # keywords passed as DataFrame separately (caller can compute)
    analytics['top_keywords'] = []  # will be filled by caller if needed

    # best_day
    if 'day_of_week' in df.columns and df['day_of_week'].notnull().any():
        try:
            day_mean = df.groupby('day_of_week')['engagement_rate'].mean()
            analytics['best_day'] = day_mean.idxmax()
        except Exception:
            analytics['best_day'] = None
    else:
        analytics['best_day'] = None

    return analytics

# plotting helpers (return matplotlib.Figure)
def plot_engagement_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9,4))
    if 'engagement_rate' in df.columns:
        ax.hist(df['engagement_rate'].dropna(), bins=15)
        ax.set_title("Engagement Rate Distribution")
        ax.set_xlabel("Engagement Rate")
    return fig

def plot_mean_by_day(df: pd.DataFrame):
    if 'day_of_week' not in df.columns or 'engagement_rate' not in df.columns:
        return None
    order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    day_stats = df.groupby('day_of_week')['engagement_rate'].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(9,4))
    day_stats.plot(kind='bar', ax=ax)
    ax.set_ylabel("Mean engagement rate")
    ax.set_title("Mean engagement rate by day of week")
    return fig
