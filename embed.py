from chunk import build_chunks
from dotenv import load_dotenv
from openai import OpenAI
import json
import hashlib
from pathlib import Path

load_dotenv() # has to run before openai() is created
client = OpenAI() # creating client object

chunks = build_chunks()
# hash each chunk's text
for c in chunks:
    c["hash"] = hashlib.sha256(c["text"].encode("utf-8")).hexdigest()

saved_path = Path("saved_embeddings.json")

if saved_path.exists():
    with open(saved_path, "r", encoding="utf-8") as f:
        old_chunks = json.load(f)
else: # for the first run
    old_chunks = []

lookup = {c["hash"]: c["embedding"] for c in old_chunks if "hash" in c}

to_embed = []
reused = 0

for c in chunks:
    if c["hash"] in lookup:
        c["embedding"] = lookup[c["hash"]]
        reused += 1
    else:
        to_embed.append(c)

print(f"reused: {reused}, to embed: {len(to_embed)}")

texts = [c["text"] for c in to_embed]

if to_embed:
    response = client.embeddings.create(
        input=texts,
        model="text-embedding-3-small"
    )

    # each embedding has an index matching the position of its text in the input list, and since texts was built from chunks in order, that index is the position of the chunk it belongs to.
    for item in response.data:
        to_embed[item.index]["embedding"] = item.embedding

    print(len(chunks[0].keys()))
    print(len(chunks[0]["embedding"]))

# always save so that edits and deletions are reflected
with open("saved_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2)