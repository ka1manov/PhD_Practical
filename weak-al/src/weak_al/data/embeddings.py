import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List

MODEL_NAME = "all-MiniLM-L6-v2"


def get_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_embeddings(
    texts: List[str],
    cache_path: Path,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute sentence embeddings; load from cache if available.

    Parameters
    ----------
    texts:
        Input text sequences.
    cache_path:
        Path to `.npy` file used as persistent cache.
    batch_size:
        Encoding batch size (larger = faster on GPU/MPS).

    Returns
    -------
    np.ndarray of shape (N, 384).
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"[embeddings] Loading from cache: {cache_path}")
        return np.load(cache_path)

    device = get_device()
    print(f"[embeddings] Computing embeddings with '{MODEL_NAME}' on {device} ...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embs)
    print(f"[embeddings] Saved to {cache_path}  shape={embs.shape}")
    return embs
