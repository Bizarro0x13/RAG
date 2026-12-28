from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()  # reads OPENAI_API_KEY from .env

# conversation = client.messages.create(
#     model="claude-haiku-5-5",
#     max_tokens=256,
#     system = "Your are a helpful assistant.",
#     messages = [
#         {"role": "user", "content": "What is the capital of India?"},
#     ],
# )

# print(conversation.content[0].text)

response = client.embeddings.create(
    input=["Your text string goes here"],
    model="text-embedding-3-small",
)

vector = response.data[0].embedding
print(f"Dimensions: {len(vector)}")
print(f"First 5 values: {vector[:5]}")
