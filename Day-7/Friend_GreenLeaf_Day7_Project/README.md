# GreenLeaf — AI Plant Nursery Order Assistant (Day 7)

This project adapts the Day 7 human-approval workflow for GreenLeaf, a plant nursery.

## Workflow

1. A customer describes a plant or gardening order in natural language.
2. Groq structured output extracts the customer, product, quantity, delivery preference, notes and an illustrative estimate where a catalogue match is clear.
3. LangGraph pauses with a human-in-the-loop interrupt and displays the draft to the nursery owner.
4. If the owner answers **yes**, the Operations node appends the request to `data/nursery_orders.csv`.
5. If the owner answers **no**, the Decline node responds without saving it.

**Important:** approval records an order request only. It does not confirm current stock, reserve products, accept payment or book delivery.

## Illustrative sample catalogue

- Money plant — Rs. 149
- Aloe vera — Rs. 99
- Indoor plant — Rs. 199
- Potting mix — Rs. 120
- Ceramic pot — Rs. 180

These are example project values, not verified live GreenLeaf prices or inventory.

## Project structure

```text
GreenLeaf/
├── app.py
├── graph.py
├── tools.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── (nursery_orders.csv is created after approval)
└── tests/
    └── test.csv
```

## Setup on Windows (VS Code)

Open this folder in VS Code and run these commands in the terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Groq API key:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never upload `.env` or share your API key.

## Run

```powershell
python app.py
```

Example customer message:

```text
Hi, I am Ananya. I need 2 money plants and 1 aloe vera plant. I prefer pickup. Please keep them ready this weekend.
```

Review the extracted details and enter `yes` or `no` when prompted.

## Test both approval paths

- **YES:** approve a sample order and check that a row appears in `data/nursery_orders.csv`.
- **NO:** reject another order and check that no new row is added.
- Try an unknown product too; the estimate should be 0 rather than inventing a catalogue price.

## Day 7 concepts

- VS Code project structure and virtual environment
- Environment variables and `.env` security
- Pydantic structured extraction
- LangGraph shared state and conditional routing
- Human-in-the-loop approval with `interrupt()` and `Command(resume=...)`
- Separate Operations and Decline paths
- CSV persistence after owner approval

## Limitations

- This is a learning MVP, not a production nursery ordering system.
- `InMemorySaver` stores checkpoints in memory only; process restart loses paused runs.
- Orders are stored locally in CSV, not a database.
- Live stock, current prices, payment, delivery scheduling, customer accounts and notifications are not integrated.
- The sample catalogue and prices are illustrative only.
