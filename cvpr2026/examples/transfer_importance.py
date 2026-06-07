from __future__ import annotations

from taskit.importance import transfer_importance


learned_importance = {
    "image_captioning": {
        "block0.q": 0.30,
        "block0.o": 0.45,
        "block1.ffn2": 0.65,
    },
    "text_summary": {
        "block0.q": 0.15,
        "block0.o": 0.30,
        "block1.ffn2": 0.42,
    },
    "vqa": {
        "block0.q": 0.40,
        "block0.o": 0.58,
        "block1.ffn2": 0.74,
    },
}

similarities = {
    "image_captioning": 0.52,
    "text_summary": 0.18,
    "vqa": 0.71,
}


if __name__ == "__main__":
    scores = transfer_importance(learned_importance, similarities)
    for location, score in sorted(scores.items()):
        print(f"{location}: {score:.4f}")
