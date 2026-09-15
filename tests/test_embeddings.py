import pytest
import pandas as pd 
import numpy as np 
from src.embeddings.embeddings import concatenateCols

def testConcatenateColsBasic():
    "Verify metadata fields concatenate correctly into a single payload"

    data = {
            "prod_name" : ["Denim Jacket"], 
            "product_type_name" : ["Outerwear"], 
            "product_group_name" : ["Jacket"], 
            "colour_group_name" : ["Blue"], 
            "garment_group_name" : ["Denim"], 
            "detail_desc" : ["Classic fit denim jacket"]
    }
    df = pd.DataFrame(data)
    use_cols = ["prod_name", 
                "product_type_name", 
                "product_group_name", 
                "colour_group_name", 
                "garment_group_name", 
                "detail_desc"]

    result_df = concatenateCols(df, target_col_name="article_text", use_cols=use_cols)

    expected_text = "Denim Jacket Outerwear Jacket Blue Denim Classic fit denim jacket"

    assert result_df["article_text"].iloc[0] == expected_text

def testConcatenateColsHandlesNaN():
    "Verify missing metadata fields (NaN) are handled gracefully without appending 'nan"

    data = {
        "prod_name" : ["Basic tee"], 
        "product_type_name" : [None], 
        "product_group_name" : ["Top"], 
        "colour_group_name" : ["White"], 
        "garment_group_name" : ["Cotton"], 
        "detail_desc" : [np.nan]
    }
    df = pd.DataFrame(data)
    use_cols = ["prod_name", 
                "product_type_name", 
                "product_group_name", 
                "colour_group_name", 
                "garment_group_name", 
                "detail_desc"]
    
    result_df = concatenateCols(df, target_col_name="article_text", use_cols=use_cols)
    
    expected_text = "Basic tee Top White Cotton"
    
    assert result_df["article_text"].iloc[0] == expected_text