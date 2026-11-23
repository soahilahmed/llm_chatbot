
from dotenv import load_dotenv
from groq import Groq
import os

# .env file se API key load karo
load_dotenv()

# API key se client banao
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# User ka message model ko bhejo
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful AI assistant. Explain things simply."
        },
        {
            "role": "user",
            "content": "Explain Artificial Intelligence in simple words."
        }
    ]
)

# AI ka response print karo
print(response.choices[0].message.content)
