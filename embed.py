from chunk import build_chunks
from dotenv import load_dotenv
from openai import OpenAI
import json

load_dotenv() # has to run before openai() is created
client = OpenAI() # creating client object

chunks = build_chunks()
texts = [c["text"] for c in chunks]
response = client.embeddings.create(
    input=texts,
    model="text-embedding-3-small"
)

# each embedding has an index matching the position of its text in the input list, and since texts was built from chunks in order, that index is the position of the chunk it belongs to.
for item in response.data:
    chunks[item.index]["embedding"] = item.embedding

print(len(chunks[0].keys()))
print(len(chunks[0]["embedding"]))

with open("saved_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2)