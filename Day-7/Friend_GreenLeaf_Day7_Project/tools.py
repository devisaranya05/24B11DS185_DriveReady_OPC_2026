import csv
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing. Add your own key to the local .env file. Never upload .env to GitHub.")

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0.2, max_retries=3)
DATA_FILE = Path("data/nursery_orders.csv")
FIELDS = ["customer_name", "product_name", "quantity", "delivery_method", "customer_note", "estimated_total"]


def save_nursery_order(order: dict, path: Path = DATA_FILE) -> None:
    """Append one human-approved nursery order request to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: order.get(field, "") for field in FIELDS})
