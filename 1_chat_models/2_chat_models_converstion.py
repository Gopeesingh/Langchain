from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4o")



messages = [
    SystemMessage("you are expert in social media content strategy"),
    HumanMessage("Give me short tips to create engaging post on instagram")
]

result = llm.invoke(messages)
print(result.content)
