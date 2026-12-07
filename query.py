# these run once
import math
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv() # has to run before openai() is created
client = OpenAI() # creating client object

with open("saved_embeddings.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

# cosine similarity formula: cosine(a,b) = dot(a,b) / (length(a) * length(b))
def cosine(a,b):
    dot = sum(x * y for x,y in zip(a,b))
    len_a = math.sqrt(sum(x * x for x in a))
    len_b = math.sqrt(sum(x * x for x in b))
    return dot / (len_a * len_b)

prompt = '''
You are a question-answering assistant for a personal knowledge base.
Answer the user's question using ONLY the notes provided in the user's message.

Rules:
- If the notes contain the answer, give it concisely and name the
  source file(s) you used, like: (source: cricket.txt)
- If the notes only partly answer the question, say what they do
  cover and what is missing.
- If the notes don't contain the answer, reply exactly:
  "I don't know based on your notes."
- Do not use outside or general knowledge, even if you know the answer.
- Do not guess or fill in details the notes don't state.
'''

# runs per question

while True:
    question = input("\nAsk a question (or 'quit'): ").strip()
    if question == "" or question.lower() == "quit":
        break

    # embed the question
    response = client.embeddings.create(input=question, model="text-embedding-3-small")
    question_vector = response.data[0].embedding

    # score and rank each chunk
    for c in chunks:
        c["score"] = cosine(c["embedding"], question_vector)

    ranked = sorted(chunks, key=lambda c: c["score"], reverse=True)

    #for c in ranked:
    #   print(c["score"], c["source"])

    # build prompt from the top 3 chunks
    labeled = [f"(source: {c['source']})\n{c['text']}" for c in ranked[:3]] # label each top chunk with its source
    notes = "\n\n".join(labeled) # join into one block, then add notes and question to prompt

    user_input = f"""Notes:
{notes}

    Question: {question}"""

    # generate the answer
    answer = client.responses.create(
        model="gpt-6-luna",
        instructions=prompt,
        input=user_input,
    )

    print("\nANSWER:")
    print(answer.output_text)