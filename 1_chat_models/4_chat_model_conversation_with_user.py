from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import AIMessage, HumanMessage, SystemMessage

# Load environment variables from .env
load_dotenv()

# Create a ChatOpenAI model
# model = ChatOpenAI(model="gpt-4o")
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

chat_history = []  # Use a list to store messages

# Set an initial system message (optional)
system_message = SystemMessage(content="You are a helpful AI assistant.")
chat_history.append(system_message)  # Add system message to chat history

# Chat loop
while True:
    query = input("You: ")
    if query.lower() == "exit":
        break
    chat_history.append(HumanMessage(content=query))  # Add user message

    # Get AI response using history
    result = model.invoke(chat_history)
    response = result.content
    chat_history.append(AIMessage(content=response))  # Add AI message

    print(f"AI: {response}")


print("---- Message History ----")
print(chat_history)



# what code excullay does
# This code creates a conversational AI application using LangChain with either OpenAI's GPT-4o or Google's Gemini model.
# It maintains a chat history, allowing for context-aware responses. The conversation continues until the user
# types "exit". The chat history is printed at the end of the session.

# SystemMessage = instructions/persona (machine-only).
# HumanMessage = user input.
# AIMessage = model’s reply.

# step by step explanation
# 1 system message: The code starts by setting an initial system message that defines the AI's role as a helpful assistant.
# 2 chat history: It uses a list to store the conversation history, including system,
# 3 start then conversation infinite while loop until You or user not type exist
# now chat_history append user message which is in query
# now in model.invoke(chat_history) it sends the entire chat history to the model
# the model generates a response based on the full context of the conversation
# the response is then appended to the chat history as an AI message means -> model reply
# ans print AI response