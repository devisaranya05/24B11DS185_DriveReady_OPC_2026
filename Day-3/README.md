# Day 3 - GreenLeaf Plant Nursery AI Assistant

**Drive Ready - AI Agents | One Person Company (OPC) Initiative**

## Objective
Adapt the supplied Day 3 reference to GreenLeaf, a plant nursery, using Google Gemini through LangChain.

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
1. Gemini integration with `ChatGoogleGenerativeAI`.
2. Business-specific system prompt.
3. `ChatPromptTemplate` and `MessagesPlaceholder`.
4. Conversation history and `StrOutputParser`.
5. CSV-based response testing.
6. LangChain agent creation using `create_agent` with an empty tools list, matching the supplied reference.

## Files
```text
Day-3/
├── task.py
└── README.md
```

The program creates `test.csv` automatically when it is missing. This is runtime test data, not an additional required submission file.

## Setup
Install:
```bash
pip install -U langchain-google-genai langchain-core langchain
```

In Google Colab, add `GOOGLE_API_KEY` in the Secrets panel and allow notebook access. Locally, set it as an environment variable. Do not paste the key into `task.py`.

Run:
```bash
python task.py
```

## Model note
The supplied reference specifies `gemini-3.8-flash`, so that name is retained. If it is unavailable to your Google AI Studio API key, replace `MODEL_NAME` with a Gemini model currently enabled for your account.

## Security
Never commit API keys or secret `.env` files to GitHub.
