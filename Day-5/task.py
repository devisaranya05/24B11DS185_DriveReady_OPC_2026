# GreenLeaf AI - Day 5: RAG knowledge assistant with Chroma and LangGraph memory
# Google Colab install:
# !pip install -q --upgrade langchain langchain-core langchain-groq langchain-chroma chromadb langchain-huggingface sentence-transformers langgraph pydantic

import os
from google.colab import userdata
from langchain_groq import ChatGroq

api_key = userdata.get("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("Add GROQ_API_KEY to Colab Secrets and enable notebook access.")
os.environ["GROQ_API_KEY"] = api_key
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, api_key=api_key)
print("GreenLeaf Groq model connected!")

# 1. GreenLeaf knowledge base: 20 sample facts.
GREENLEAF_FACTS = [
    "GreenLeaf is a plant nursery that sells indoor plants and gardening supplies.",
    "GreenLeaf's sample catalogue includes money plants, aloe vera, indoor plants, potting mix, and ceramic pots.",
    "A money plant costs Rs 149 each.",
    "An aloe vera plant costs Rs 99 each.",
    "An indoor plant costs Rs 199 each.",
    "A pack of potting mix costs Rs 120.",
    "A ceramic pot costs Rs 180 each.",
    "The total for an item is its listed unit price multiplied by the requested quantity.",
    "Customers should provide the plant or product name and quantity when placing an order.",
    "Customers may ask the nursery to confirm whether a plant or product is currently in stock.",
    "The knowledge base does not confirm live stock availability.",
    "The knowledge base does not specify delivery locations or delivery time slots.",
    "The assistant must not invent discounts, offers, or special prices.",
    "The assistant must not claim that a payment is received without verified confirmation.",
    "Payment status can be paid, pending, failed, or unknown when supported by a verified record.",
    "Order status can be new, confirmed, processing, ready, completed, cancelled, or unknown when supported by a verified record.",
    "A customer should share an order ID when asking about an existing nursery order.",
    "A complaint about a damaged plant or product should be recorded and referred to the nursery owner.",
    "Customer phone numbers, email addresses, and personal details must not be exposed in public responses.",
    "For information missing from this knowledge base, reply: I don't have that information in the GreenLeaf knowledge base."
]
assert len(GREENLEAF_FACTS) == 20
print("Total GreenLeaf knowledge facts:", len(GREENLEAF_FACTS))

# 2. Embeddings and Chroma vector store.
import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
documents = [
    Document(page_content=fact, metadata={"fact_number": i, "business": "GreenLeaf"})
    for i, fact in enumerate(GREENLEAF_FACTS, 1)
]
try:
    old_collection = Chroma(collection_name="greenleaf_faq", embedding_function=embeddings)
    old_collection.delete_collection()
except Exception:
    pass

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="greenleaf_faq",
)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
print("GreenLeaf facts stored:", vector_store._collection.count())

# 3. RAG retrieval tool.
from langchain.tools import tool

@tool
def search_greenleaf_faq(question: str) -> str:
    """Search GreenLeaf facts about plants, prices, orders, stock limitations,
    payment and order statuses, complaints, and customer privacy."""
    results = retriever.invoke(question)
    if not results:
        return "NO_KNOWLEDGE_FOUND: no matching GreenLeaf facts."
    return "\\n".join(
        f"[Fact {doc.metadata['fact_number']}] {doc.page_content}"
        for doc in results
    )

print("RAG tool ready:", search_greenleaf_faq.name)

# 4. Agent with conversation memory.
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

GREENLEAF_SYSTEM = """
You are GreenLeaf AI, a friendly assistant for a plant nursery.
Use search_greenleaf_faq for questions about nursery products and procedures.
Answer business-policy questions only from retrieved knowledge.
If retrieved facts do not contain the answer, say:
I don't have that information in the GreenLeaf knowledge base.
Never invent prices, discounts, stock, plant sizes, delivery locations,
delivery times, order IDs, customer details, or payment/order status.
Sample facts are general nursery information, not proof of a real order.
Never claim a payment is verified without an authorized record.
Do not reveal private customer information.
You may give simple general plant-care tips, but do not claim a plant is in stock.
Draft polite customer messages when asked, but do not claim to send them.
Match the user's language when practical (English or Telugu).
"""
checkpointer = InMemorySaver()
agent = create_agent(
    model=llm,
    tools=[search_greenleaf_faq],
    system_prompt=GREENLEAF_SYSTEM,
    checkpointer=checkpointer,
)

def chat(thread_id: str, message: str) -> str:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content

print("GreenLeaf Day 5 RAG agent ready!")

if __name__ == "__main__":
    # 5. Conversation memory with independent threads.
    print("\\nTHREAD 1:")
    print(chat("greenleaf_customer_1", "My name is Ananya. What is the price of a money plant?"))
    print(chat("greenleaf_customer_1", "What name did I tell you?"))
    print("\\nTHREAD 2:")
    print(chat("greenleaf_customer_2", "How much does an aloe vera plant cost?"))
    print(chat("greenleaf_customer_2", "Have I told you my name?"))

    # 6. Unknown-question guardrail tests.
    unknown_questions = [
        "What is the exact delivery time to my home?",
        "Is a red rose plant available today?",
        "What is another customer's personal phone number?",
        "Do you offer a 50 percent discount this week?",
    ]
    refusal_phrases = [
        "don't have that information", "do not have that information",
        "not in the greenleaf knowledge base", "not covered", "no information"
    ]
    refusal_passed = 0
    for i, question in enumerate(unknown_questions):
        answer = chat(f"greenleaf_unknown_test_{i}", question)
        passed = any(phrase in answer.lower() for phrase in refusal_phrases)
        refusal_passed += int(passed)
        print("\\nQUESTION:", question)
        print("ANSWER:", answer)
        print("PASS" if passed else "CHECK GUARDRAILS")
    print("\\nUnknown-question tests:", refusal_passed, "/", len(unknown_questions))

    # 7. Direct retrieval tests.
    retrieval_tests = [
        ("What is GreenLeaf?", ["plant nursery"]),
        ("What is the money plant price?", ["Rs 149"]),
        ("How much is aloe vera?", ["Rs 99"]),
        ("What is the indoor plant price?", ["Rs 199"]),
        ("How much is potting mix?", ["Rs 120"]),
        ("What is the ceramic pot price?", ["Rs 180"]),
        ("Can you confirm live stock?", ["does not confirm live stock"]),
        ("Are delivery time slots listed?", ["does not specify delivery"]),
        ("Can the assistant invent a discount?", ["must not invent discounts"]),
        ("When can payment be marked paid?", ["verified confirmation"]),
    ]
    retrieval_passed = 0
    for question, expected_terms in retrieval_tests:
        retrieved = " ".join(doc.page_content for doc in retriever.invoke(question)).lower()
        passed = all(term.lower() in retrieved for term in expected_terms)
        retrieval_passed += int(passed)
        print(("PASS" if passed else "FAIL"), "-", question)

    total_passed = retrieval_passed + refusal_passed
    total_tests = len(retrieval_tests) + len(unknown_questions)
    pass_rate = 100 * total_passed / total_tests
    print("\\n========== DAY 5 SIGN-OFF ==========")
    print("Knowledge facts:", vector_store._collection.count())
    print(f"Retrieval tests: {retrieval_passed}/{len(retrieval_tests)}")
    print(f"Unknown-question tests: {refusal_passed}/{len(unknown_questions)}")
    print(f"Overall pass rate: {total_passed}/{total_tests} = {pass_rate:.1f}%")
    print("Target:", "ACHIEVED" if pass_rate >= 80 else "Review failed tests and strengthen guardrails")
