# Terminal install: pip install graphviz
# Also needs the Graphviz binaries (dot): https://graphviz.org/download/
import os
import glob
from pathlib import Path

from graphviz import Digraph


def ensure_dot_on_path():
    """Add the Graphviz binaries to PATH if 'dot' isn't already there."""
    from shutil import which

    if which("dot"):
        return
    candidates = glob.glob(r"C:\Program Files\Graphviz*\bin") + glob.glob(
        r"C:\Program Files (x86)\Graphviz*\bin"
    )
    for bin_dir in candidates:
        if os.path.isfile(os.path.join(bin_dir, "dot.exe")):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
            return
    raise RuntimeError(
        "Graphviz 'dot' executable not found. Install it from https://graphviz.org/download/"
    )


ensure_dot_on_path()

dot = Digraph("Trend_Annotation_Pipeline", comment="Dataset Construction Flow")
dot.attr(rankdir="TB", size="8,10")

# Define Nodes
dot.node("A", "Editorial Summaries\n(trends_master.csv)")
dot.node("B", "H&M Catalog Metadata\n(articles.csv)")
dot.node("C", "Filtered H&M article Data\n(filtered_articles.csv)")
dot.node("D", "Concatenated H&M article Data Text\n(prod_name, product_type_name + product_ group_name + color_group_name + garment_group_name + detail_desc)")
dot.node("E", "Sentence-Transformer\n(embeddings.py)")
dot.node("F", "trend_embeddings.npy\n(10 x 384)")
dot.node("G", "article_embeddings.npy\n(105,542 x 384)")
dot.node("H", "Cosine Similarity Matrix\n(105,542 x 10)")
dot.node("I", "article_trend_annotations.csv")

# Define Connections
dot.edge("A", "E")
dot.edge("B", "C")
dot.edge("C", "D")
dot.edge("D", "E")
dot.edge("E", "F")
dot.edge("E", "G")
dot.edge("F", "H")
dot.edge("G", "H")
dot.edge("H", "I")

# Render image next to this script, regardless of working directory
out_path = Path(__file__).with_name("pipeline_flowchart")
dot.render(out_path, format="png", cleanup=True)
print(f"Saved {out_path.with_suffix('.png')}")
