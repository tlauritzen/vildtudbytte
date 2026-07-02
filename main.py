import os
from typing import LiteralString

import ollama
from ollama import Client
import chromadb
import http.server
import socketserver

MODEL_EMBED = "all-minilm"
MODEL = "ornith"
# MODEL = "qwen3.6:35b-mlx"
client = Client(host="http://localhost:11434")
# prompt = input("> ")
# print(f"\n--- Prompt ---\n{prompt}\n")

client_db = chromadb.Client()
collection = client_db.create_collection(name="docs")
data = ""
for filename in os.listdir(os.getcwd() + "/data/"):
    if filename.find("kommuner") == -1:
        continue
    with open(os.getcwd() + "/data/" + filename, "r") as file:
        lines: list[str] = file.read().splitlines()
        fn_parts = filename.split("_")
        documents: list[str] = list[str]()
        for line in lines:
            d_parts = line.split(";")
            documents.append(f"år: {fn_parts[1]}, kommune: {d_parts[0]}, antal: {d_parts[1]}")
        print(documents)

for id, doc in enumerate(documents):
    response = ollama.embed(model=MODEL_EMBED, input=doc)
    embeddings = response["embeddings"]
    collection.add(
        ids=[str(id)],
        embeddings=embeddings,
        documents=[doc])

# Possibly use embeddings and vector database (e.g. ChromaDB)
# res = client.generate(model=MODEL, prompt=prompt, system=data)
# print(f"\n--- Result ---\n{res["response"]}")

PORT = 11345

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers['Content-Length'])

        post_data = self.rfile.read(content_length)

        # print(f"Received POST data: {post_data.decode('utf-8')} Content length: {content_length}")
        prompt = post_data.decode('utf-8')
        embed_prompt = ollama.embed(model=MODEL_EMBED, input=prompt)
        retrieved_data = collection.query(
            query_embeddings=[embed_prompt["embeddings"][0]],
            n_results=1,
            include=["documents", "embeddings", "distances"]
        )

        doc = retrieved_data["documents"][0][0]
        distance = retrieved_data["distances"][0][0]
        print("\nRetrieved: \n", doc)
        print("\nDistance: \n", distance, "\n")
        # res = client.generate(model=MODEL, prompt=prompt, system=data)
        # print(f"\n--- Result ---\n{res["response"]}")


        self.send_response(200)
        self.send_header('Content-type', 'text/html')
        self.end_headers()
        response_message = b"POST request received successfully!"
        # response_message = str.encode(res["response"])
        self.wfile.write(response_message)


with socketserver.TCPServer(("", PORT), CustomHandler) as httpd:
    print(f"Serving at port {PORT}")
    # Start the server and keep it running until you stop the script
    httpd.serve_forever()