import pytest
import numpy as np 
import pandas as pd
from src.generate.generate_trend_article_annotations import compute_similarity, build_annotations

def testComputeSimilarityShapeAndRange():
    "Verify similarity matrix dimensions and normalize dot product [-1.0, 1.0]"
    #Siumlate 5 article vectors and 2 trend vectors of dimension 384
    np.random.seed(42)
    article_emb = np.random.randn(5, 384)
    trend_emb = np.random.randn(2, 384)

    #Normalize vectors 
    article_emb /= np.linalg.norm(article_emb, axis=1, keepdims=True)
    trend_emb /= np.linalg.norm(trend_emb, axis=1, keepdims=True)

    sim_matrix = compute_similarity(article_emb, trend_emb)

    assert sim_matrix.shape == (5,2)
    assert np.all(sim_matrix >= -1.0) and np.all(sim_matrix <= 1.0)

def testBuildAnnotationsThresholdFlagging():
    "Verify threshold booleans flags and baseline fallback logic"

    articles_df = pd.DataFrame({
        "article_id" : [101, 102],
        "prod_name" : ["Leather Jacket", "Floral Dress "],
        "product_type_name" : ["Jacket", "Dress"]
    })
    trends_df = pd.DataFrame({
        "trend_id" : ["TRD_001", "TRD_002"],
        "trend_name" : ["Gorpcore", "Retro Summer"]
    })

    #Article 1 matches TRD_001, Article 2 has a low score (0.20)
    sim_matrix = np.array([
        [0.85, 0.10],
        [0.15, 0.20]
    ])

    annotations = build_annotations(sim_matrix, trends_df,  articles_df, threshold=0.40)

    #Check top matches
    assert annotations.loc[0, "primary_trend_id"] == "TRD_001"
    assert annotations.loc[0, "is_trend_match"] == True

    #Check baseline fallback on low scores
    assert annotations.loc[1, "primary_trend_name"] == "Baseline"
    assert annotations.loc[1, "is_trend_match"] == False

    #Check binary column flags generated 
    assert "is_gorpcore" in annotations.columns
    assert annotations.loc[0, "is_gorpcore"] == True
    assert annotations.loc[1, "is_gorpcore"] == False 

