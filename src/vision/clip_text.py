"""CLIP text embeddings for briefs and occasion prompts.

UNTESTED in the cloud workspace (it needs torch and the model weights). Run it on the Mac:
the first notebook-05 cell that uses it prints a check (shape, unit length).

Same model and same embedding path as notebooks 02 and 04, so text queries live in the same
space as the saved FPI image embeddings. With transformers 5.x, get_text_features returns an
output object; the embedding is its pooler_output (see as_embeddings).
"""
import numpy as np

MODEL_ID = "openai/clip-vit-base-patch32"


def load_clip(model_id=MODEL_ID, device=None):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    return model, processor, device


def as_embeddings(output, expected_dim=512):
    import torch

    tensor = output if torch.is_tensor(output) else output.pooler_output
    if tensor.shape[-1] != expected_dim:
        raise ValueError(f"unexpected embedding size: {tuple(tensor.shape)}")
    return tensor


def embed_texts(texts, model, processor, device, batch_size=256):
    """Unit-length CLIP text embeddings, shape (len(texts), 512), as float32 numpy."""
    import torch

    chunks = []
    for i in range(0, len(texts), batch_size):
        tok = processor(text=list(texts[i:i + batch_size]), return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            feats = as_embeddings(model.get_text_features(
                input_ids=tok["input_ids"].to(device),
                attention_mask=tok["attention_mask"].to(device),
            ))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)
