from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda, RunnableSequence # RunnableLambda -> lets you plug in custom Python functions into the LangChain pipeline.
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Define prompt templates (no need for separate Runnable chains)
animal_facts_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a facts expert who knows facts about {animal}."),
        ("human", "Tell me {fact_count} facts."),
    ]
)

# Define a prompt template for translation to French
translation_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a translator and convert the provided text into {language}."),
        ("human", "Translate the following text to {language}: {text}"),
    ]
)

# Define additional processing steps using RunnableLambda
count_words = RunnableLambda(lambda x: f"Word count: {len(x.split())}\n{x}")
prepare_for_translation = RunnableLambda(lambda output: {"text": output, "language": "japanese"}) 
# Wraps the AI output into a dictionary that the translation prompt expects. Example: Input → "Cats are mammals."
# Output → {"text": "Cats are mammals.", "language": "japanese"}

# Create the combined chain using LangChain Expression Language (LCEL)
chain = animal_facts_template | model | StrOutputParser() | prepare_for_translation | translation_template | model | StrOutputParser() 

# Run the chain
result = chain.invoke({"animal": "cat", "fact_count": 2})

# Output
print(result)


# how its work
# animal_facts_template → builds the first prompt.

# Example: “Tell me 2 facts about cats.”

# model → Gemini responds with facts.

# Example: "Cats are mammals. They sleep up to 16 hours a day."

# StrOutputParser() → converts response to plain string.

# prepare_for_translation → wraps the string into dict:
# {"text": "...facts...", "language": "japanese"}

# translation_template → builds a new prompt for translation.

#model → Gemini translates the text into Japanese.

# StrOutputParser() → extracts the translated string.

# Execution looks like this:

# First prompt to Gemini:

# System: You are a facts expert who knows facts about cat.
# Human: Tell me 2 facts.

#######################

# Response (example):
# "Cats are mammals. They sleep up to 16 hours a day."

# prepare_for_translation transforms it into:
# {"text": "Cats are mammals. They sleep up to 16 hours a day.", "language": "japanese"}

# Second prompt to Gemini (translation):

# System: You are a translator and convert the provided text into japanese.
# Human: Translate the following text to japanese: Cats are mammals. They sleep up to 16 hours a day.


# Response (example in Japanese):
# "猫は哺乳類です。彼らは1日に最大16時間眠ります。"