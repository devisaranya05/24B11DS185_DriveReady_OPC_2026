# Day 6 - GreenLeaf LangGraph Intent-Routing Workflow

**Drive Ready - AI Agents | One Person Company (OPC) Initiative**

## Objective
Adapt the Day 6 reference workflow to GreenLeaf. A LangGraph workflow classifies a message and routes it to a nursery product/order search agent, a customer-coordination agent, or a greeting/other response node.

## GreenLeaf sample catalogue
| Product | Sample price |
|---|---:|
| Money plant | ₹149 |
| Aloe vera | ₹99 |
| Indoor plant | ₹199 |
| Potting mix | ₹120 |

The product and order records in this task are illustrative demo data. They are not connected to live nursery inventory or customer order systems.

## Concepts implemented
1. Groq LLM connection.
2. Typed workflow state using `TypedDict`.
3. Structured intent classification with Pydantic and `Literal`.
4. Nursery product and order search tools.
5. Customer-message drafting tool.
6. Temporary in-memory nursery-order update tool.
7. Separate LangChain search and coordination agents.
8. LangGraph `StateGraph`, nodes, conditional edges, `START`, and `END`.
9. Example messages that exercise each route.

## Files
```text
Day-6/
├── task.py
└── README.md
```

## Setup (Google Colab recommended)
1. Install:
   ```python
   !pip install -q --upgrade langchain langchain-core langchain-groq langgraph pydantic typing-extensions
   ```
2. Add `GROQ_API_KEY` in Colab Secrets and allow notebook access. Alternatively, set it as an environment variable locally.
3. Run `task.py` in Colab. The examples demonstrate nursery product search, order search, message drafting, greeting handling, and order-update recording.

## Model note
The code uses `openai/gpt-oss-20b`, as in the supplied Day 6 file. If unavailable for your Groq account, change the model name to one enabled for your account.

## Important notes
- Demo products and orders are fictional examples.
- `draft_nursery_customer_message` creates a draft only; it does not send messages.
- `record_nursery_order_update` stores data only in temporary Python memory; it does not update a database or Google Sheet.
- Do not commit API keys or private customer information to GitHub.
