# Day 2 - GreenLeaf Plant Nursery AI Assistant

**Drive Ready - AI Agents | One Person Company (OPC) Initiative**

## Objective
Apply Day 2 AI-agent concepts to GreenLeaf, a plant nursery: product-price enquiries, basic plant-care questions, customer conversations, message classification, order extraction, and prompt-safety checking.

## Sample business catalogue
These are illustrative project prices and can be changed to match an actual nursery.

| Product | Sample price |
|---|---:|
| Money plant | ₹149 |
| Aloe vera | ₹99 |
| Indoor plant | ₹199 |
| Potting mix | ₹120 |
| Ceramic pot | ₹180 |

The assistant must not invent stock, discounts, plant sizes, or delivery details. For unlisted business information it says, "I'll check with the nursery owner."

## Concepts implemented
1. Groq API client and business-specific system prompt.
2. Logging decorator and quantity-based price calculation.
3. Conversation history with a retained-turn limit.
4. Error handling for API rate limits and connection failures.
5. Message classification: `order`, `question`, or `complaint`.
6. Structured order extraction into JSON.
7. Prompt-safety demonstration using Prompt Guard.

## Files
```text
Day-2/
├── task.py
└── README.md
```

## Setup
Install:
```bash
pip install groq
```

Add a secret named `GROQ_API_KEY` in Google Colab and allow notebook access, or set it as an environment variable locally. Never paste the key into the source file or commit it to GitHub.

Run:
```bash
python task.py
```

## Model note
The code uses `openai/gpt-oss-120b` and `meta-llama/llama-prompt-guard-2-22m`, as in the Day 2 exercise. Availability depends on your Groq account. If a model is unavailable, update the relevant constant to a compatible model enabled for your account.

## Security
Never upload API keys or secret `.env` files to GitHub.
