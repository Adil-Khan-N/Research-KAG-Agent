"""
Fetch paper metadata from arXiv API and download PDFs.
"""

import arxiv
import os
import time
import json
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

VISION_TRANSFORMER_PAPERS = [
    # --- Existing 24 verified papers ---
    "1706.03762",  # Attention Is All You Need (Transformer)
    "2005.12872",  # DETR: End-to-End Object Detection with Transformers
    "2010.11929",  # ViT: An Image is Worth 16x16 Words
    "2012.12877",  # DeiT: Training data-efficient image transformers
    "2101.11605",  # BoTNet: Bottleneck Transformers for Visual Recognition
    "2102.12122",  # PVT: Pyramid Vision Transformer
    "2103.10697",  # ConViT: Soft Convolutional Inductive Biases
    "2103.14030",  # Swin Transformer V1
    "2103.15808",  # CvT: Introducing Convolutions to Vision Transformers
    "2104.01136",  # LeViT: a Vision Transformer in ConvNet's Clothing
    "2104.11227",  # MViT: Multiscale Vision Transformers
    "2105.15082",  # M6-T: Exploring Sparse Expert Models
    "2106.04560",  # Scaling Vision Transformers
    "2106.08254",  # BEiT: BERT Pre-Training of Image Transformers
    "2106.10270",  # How to train your ViT? (AugReg)
    "2107.14795",  # Perceiver IO
    "2108.01072",  # S^2-MLPv2: Improved Spatial-Shift MLP
    "2110.02178",  # MobileViT
    "2111.06377",  # MAE: Masked Autoencoders Are Scalable Vision Learners
    "2111.09883",  # Swin Transformer V2
    "2112.13492",  # Vision Transformer for Small-Size Datasets (SPT/LSA)
    "2204.07118",  # DeiT III: Revenge of the ViT
    "2208.00173",  # A Survey on Masked Autoencoder for SSL in Vision
    "2209.07399",  # A Light Recipe to Train Robust Vision Transformers
    
    # --- 6 New Verified Additions (Option A Expansion -> 30 papers) ---
    "2104.14294",  # DINO: Emerging Properties in Self-Supervised Vision Transformers
    "2103.00020",  # CLIP: Learning Transferable Visual Models From NL Supervision
    "2105.05633",  # Segmenter: Transformer for Semantic Segmentation
    "2106.04803",  # CoAtNet: Marrying Convolution and Attention for All Data Sizes
    "2111.09886",  # SimMIM: A Simple Framework for Masked Image Modeling
    "2201.03545",  # ConvNeXt: A ConvNet for the 2020s
]

def fetch_metadata(arxiv_ids):
    """Fetch metadata for a list of arXiv IDs."""
    logger.info(f"Fetching metadata for {len(arxiv_ids)} papers...")

    client = arxiv.Client()
    search = arxiv.Search(id_list=arxiv_ids)

    papers = []
    for result in client.results(search):
        arxiv_id = result.entry_id.split("/")[-1]

        arxiv_id = arxiv_id.split("v")[0]  # Remove version number

        paper = {
            "arxiv_id": arxiv_id,
            "title": result.title,
            "authors": [author.name for author in result.authors],
            "year": result.published.year,
            "abstract": result.summary.strip().replace("\n", " "),
            "categories": result.categories,
            "pdf_url": result.pdf_url,
            "pdf_path": str(RAW_DIR / f"{arxiv_id}.pdf"),
        }
        papers.append(paper)
        logger.info(f"Fetched metadata for paper: {arxiv_id} - {result.title}")

    logger.info(f"Fetched metadata for {len(papers)} papers.")
    return papers

def download_pdfs(papers: list[dict]) -> list[dict]:
    """Download PDFs for all papers using requests (arxiv 2.x compatible)."""
    import requests

    logger.info(f"Downloading PDFs for {len(papers)} papers...")

    for paper in tqdm(papers, desc="Download PDFs"):
        arxiv_id = paper["arxiv_id"]
        if not paper.get("pdf_path"):
            paper["pdf_path"] = str(RAW_DIR / f"{arxiv_id}.pdf")
        pdf_path = Path(paper["pdf_path"])

        if pdf_path.exists():
            logger.info(f"Already exists: {arxiv_id}")
            continue

        # Construct the PDF URL directly — no need to re-query arXiv API
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        try:
            response = requests.get(pdf_url, timeout=30, stream=True)
            response.raise_for_status()

            with open(pdf_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            size_kb = pdf_path.stat().st_size / 1024
            logger.info(f"Downloaded: {arxiv_id} ({size_kb:.0f} KB)")

            # Be polite to arXiv servers
            time.sleep(3)

        except Exception as e:
            logger.error(f"Failed to download {arxiv_id}: {e}")
            paper["pdf_path"] = None

    return papers


def save_metadata(papers: list[dict], path: str = "data/papers_metadata.json"):
    """Save metadata to a JSON file."""
    with open(path, "w") as f:
        json.dump(papers, f, indent=4)
    logger.info(f"Saved metadata for {len(papers)} papers to {path}")

def load_metadata(path: str = "data/papers_metadata.json") -> list[dict]:
    """Load metadata from a JSON file."""
    if not os.path.exists(path):
        logger.warning(f"Metadata file {path} does not exist.")
        return []

    with open(path, "r") as f:
        papers = json.load(f)
    logger.info(f"Loaded metadata for {len(papers)} papers from {path}")
    return papers

if __name__ == "__main__":
    papers = fetch_metadata(VISION_TRANSFORMER_PAPERS)
    save_metadata(papers)
    papers = download_pdfs(papers)
    save_metadata(papers)  # Save again to update PDF paths
    print(f"\n Done. Metadata saved to data/papers_metadata.json and PDFs downloaded to data/raw/")