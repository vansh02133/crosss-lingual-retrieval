
from model_registry import load_model

model = load_model("bge_m3")

sentences = [
    "Several accidents have taken place on this road.",
    "Many accidents have occurred on this road.",
    "The weather is very pleasant today."
]

embeddings = model.encode(
    sentences,
    batch_size=2
)

print("\nEmbedding shape:", embeddings.shape)
print("Device:", model.device)
print("First embedding:", embeddings[0][:10])
