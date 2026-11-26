
from sentence_transformers import SentenceTransformer
import torch


class MultilingualModel:

    def __init__(self, model_name, model_path, device=None):

        self.model_name = model_name
        self.model_path = model_path

        if device is None:
            device = (
                "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        self.device = device

        print(f"\nLoading {self.model_name}")
        print(f"Device: {self.device}")

        self.model = SentenceTransformer(
            self.model_path,
            device=self.device
        )

        print(f"{self.model_name} loaded successfully")

    def encode(
        self,
        sentences,
        batch_size=8,
        normalize_embeddings=True,
        **kwargs
    ):

        embeddings = self.model.encode(
            sentences,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=True,
            **kwargs
        )

        return embeddings


MODEL_REGISTRY = {

    "minilm": {
        "name": "Multilingual MiniLM",
        "path": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    },

    "labse": {
        "name": "LaBSE",
        "path": "sentence-transformers/LaBSE"
    },

    "multilingual_e5": {
        "name": "Multilingual E5 Base",
        "path": "intfloat/multilingual-e5-base"
    },

    "bge_m3": {
        "name": "BGE-M3",
        "path": "BAAI/bge-m3"
    }
}


def load_model(model_key, device=None):

    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_key}. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    config = MODEL_REGISTRY[model_key]

    return MultilingualModel(
        model_name=config["name"],
        model_path=config["path"],
        device=device
    )
