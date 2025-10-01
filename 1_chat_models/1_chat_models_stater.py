from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4o")

result = llm.invoke("what is the square root of 49")

# we want only result.content not all result there are variety of data

print(result.content)