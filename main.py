import os
from ollama import Client
import http.server
import socketserver

MODEL = "ornith"
# MODEL = "qwen3.6:35b-mlx"
client = Client(host="http://localhost:11434")
# prompt = input("> ")
# print(f"\n--- Prompt ---\n{prompt}\n")

data = ""
for filename in os.listdir(os.getcwd() + "/data/"):
    file = open(os.getcwd() + "/data/" + filename, "r")
    data += filename + "\n"
    data += file.read()
    data += "\n\n\n"
    file.close()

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
        res = client.generate(model=MODEL, prompt=prompt, system=data)
        # print(f"\n--- Result ---\n{res["response"]}")


        self.send_response(200)
        self.send_header('Content-type', 'text/html')
        self.end_headers()
        # response_message = b"POST request received successfully!"
        response_message = str.encode(res["response"])
        self.wfile.write(response_message)


with socketserver.TCPServer(("", PORT), CustomHandler) as httpd:
    print(f"Serving at port {PORT}")
    # Start the server and keep it running until you stop the script
    httpd.serve_forever()