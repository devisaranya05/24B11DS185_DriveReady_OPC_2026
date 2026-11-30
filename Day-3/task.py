# GreenLeaf Plant Nursery AI Assistant - Day 3
# Install: pip install -U langchain-google-genai langchain-core langchain
import os, csv

try:
    from google.colab import userdata
    key = userdata.get("GOOGLE_API_KEY")
    if key:
        os.environ["GOOGLE_API_KEY"] = key
except Exception:
    pass

if not os.environ.get("GOOGLE_API_KEY"):
    raise EnvironmentError("Set GOOGLE_API_KEY in Colab Secrets or environment variables.")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# Retained from the supplied reference; replace if not enabled for your API key.
MODEL_NAME = "gemini-3.8-flash"
llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.2)

SYSTEM = """
You are the friendly customer-support assistant for GreenLeaf Plant Nursery.
Sample catalogue: money plant Rs 149, aloe vera Rs 99, indoor plant Rs 199,
potting mix Rs 120, ceramic pot Rs 180.
These are sample project prices. Never invent prices, stock, discounts,
plant sizes, or delivery details. For unlisted business information say:
"I'll check with the nursery owner." You may give simple general plant-care
tips. Do not claim a plant is in stock without confirmation.
Keep replies under 50 words, friendly and clear. Reply in English or Telugu
matching the customer.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
chain = prompt | llm | StrOutputParser()
history = []

def ask(question: str) -> str:
    answer = chain.invoke({"history": history, "question": question})
    history.extend([("human", question), ("ai", answer)])
    return answer

def conversation_demo():
    history.clear()
    print("\n--- GreenLeaf conversation ---")
    print("Assistant:", ask("Hi, I'm Ananya. What is the price of a money plant?"))
    print("Assistant:", ask("What is my name?"))
    print("Assistant:", ask("Give me one simple plant-care tip."))

def create_sample_test_file(path="test.csv"):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["question", "must_include"])
            writer.writeheader()
            writer.writerow({"question": "What is the price of a money plant?", "must_include": "149"})
            writer.writerow({"question": "What is the price of aloe vera?", "must_include": "99"})

def run_tests(path="test.csv"):
    if not os.path.exists(path):
        create_sample_test_file(path)
    with open(path, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        print("No test cases found.")
        return
    passed = 0
    print("\n--- CSV response tests ---")
    for row in rows:
        try:
            answer = chain.invoke({"history": [], "question": row["question"]})
            ok = row["must_include"].casefold() in answer.casefold()
            passed += int(ok)
            print("PASS" if ok else "FAIL", "|", row["question"], "->", answer[:100])
        except Exception as error:
            print("ERROR |", row["question"], "->", error)
    print(f"\n{passed}/{len(rows)} tests passed ({passed / len(rows):.0%})")

def agent_demo():
    # No tools are attached in this exercise, matching the supplied reference.
    from langchain.agents import create_agent
    agent = create_agent(model=llm, tools=[], system_prompt=SYSTEM)
    result = agent.invoke({"messages": [{
        "role": "user", "content": "Do you have a rose plant in stock?"
    }]})
    print("\n--- Agent demo ---")
    print(result["messages"][-1].content)

def main():
    print("GreenLeaf - Gemini AI Assistant")
    print("Model:", MODEL_NAME)
    conversation_demo()
    create_sample_test_file()
    run_tests()
    agent_demo()

if __name__ == "__main__":
    main()
