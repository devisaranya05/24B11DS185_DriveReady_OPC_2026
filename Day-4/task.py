# GreenLeaf AI - Day 4: Structured nursery-order extraction and Google Sheets tools
# Google Colab install:
# !pip install -q --upgrade langchain langchain-core langchain-google-genai gspread pydantic

import os
from typing import Literal, Optional
from google.colab import userdata, auth
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

api_key = userdata.get("GOOGLE_API_KEY")
if not api_key:
    raise RuntimeError("Add GOOGLE_API_KEY to Colab Secrets and enable notebook access.")
os.environ["GOOGLE_API_KEY"] = api_key

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.2, google_api_key=api_key)
print("GreenLeaf AI connected to Gemini!")

# Google Sheets authentication. Create your own blank sheet and paste its ID below.
auth.authenticate_user()
import gspread
from google.auth import default
credentials, _ = default()
gc = gspread.authorize(credentials)

SHEET_ID = "PASTE_YOUR_GOOGLE_SHEET_ID_HERE"
if SHEET_ID == "PASTE_YOUR_GOOGLE_SHEET_ID_HERE":
    raise ValueError("Replace SHEET_ID with your own GreenLeaf Google Sheet ID.")

spreadsheet = gc.open_by_key(SHEET_ID)
worksheet = spreadsheet.sheet1
HEADERS = [
    "order_id", "customer_name", "plant_or_product", "quantity",
    "order_status", "payment_status", "requested_date", "notes"
]
if not worksheet.get_all_values():
    worksheet.append_row(HEADERS)
print("Connected to GreenLeaf order sheet:", spreadsheet.url)

# Fictional sample nursery orders for tool demonstration.
ORDERS = {
    "GL-101": {
        "order_id": "GL-101", "customer_name": "Ananya", "plant_or_product": "Money plant",
        "quantity": 2, "order_status": "processing", "payment_status": "pending",
        "requested_date": "2026-12-05"
    },
    "GL-102": {
        "order_id": "GL-102", "customer_name": "Rahul", "plant_or_product": "Aloe vera",
        "quantity": 1, "order_status": "ready", "payment_status": "paid",
        "requested_date": "2026-12-04"
    },
    "GL-103": {
        "order_id": "GL-103", "customer_name": "Meera", "plant_or_product": "Ceramic pot",
        "quantity": 1, "order_status": "confirmed", "payment_status": "pending",
        "requested_date": "2026-12-06"
    },
}

class NurseryOrderRecord(BaseModel):
    customer_name: Optional[str] = Field(default=None, description="Customer name")
    plant_or_product: Optional[str] = Field(default=None, description="Plant or nursery product")
    quantity: Optional[int] = Field(default=None, description="Number of items")
    requested_date: Optional[str] = Field(default=None, description="Requested date")
    order_status: Literal["new", "confirmed", "unknown"] = "unknown"
    payment_status: Literal["paid", "pending", "unknown"] = "unknown"
    notes: Optional[str] = Field(default=None, description="Other details explicitly stated")

print("Pydantic NurseryOrderRecord model ready!")

from langchain.tools import tool

@tool
def search_nursery_order(order_id: str) -> str:
    """Search an illustrative GreenLeaf order using its order ID."""
    order = ORDERS.get(order_id.strip().upper())
    return str(order) if order else "Order not found. Please verify the order ID."

@tool
def draft_customer_message(customer_name: str, plant_or_product: str,
                           message_type: str, requested_date: str = "Not provided") -> str:
    """Draft a polite GreenLeaf customer message; it does not send it."""
    if not customer_name.strip() or not plant_or_product.strip() or not message_type.strip():
        return "Please provide customer name, plant or product, and message type."
    return (
        f"Hello {customer_name},\\n\\nGreetings from GreenLeaf Plant Nursery!\\n"
        f"This is a friendly update regarding your {plant_or_product} order.\\n"
        f"Message: {message_type}\\nRequested date: {requested_date}\\n\\n"
        "Please contact us if you have questions.\\nGreenLeaf Team"
    )

@tool
def log_nursery_order_update(order_id: str, customer_name: str, plant_or_product: str,
                             quantity: int, order_status: str, payment_status: str,
                             requested_date: str, notes: str = "") -> str:
    """Append a user-confirmed nursery order update to the GreenLeaf Google Sheet."""
    allowed_order = {"new", "confirmed", "processing", "ready", "completed", "cancelled", "unknown"}
    allowed_payment = {"paid", "pending", "failed", "unknown"}
    if order_status not in allowed_order or payment_status not in allowed_payment:
        return "Invalid order or payment status."
    try:
        worksheet.append_row([
            order_id, customer_name, plant_or_product, quantity,
            order_status, payment_status, requested_date, notes
        ])
        return f"Nursery order update saved for {order_id}."
    except Exception as error:
        return f"Could not save order update: {error}"

print("GreenLeaf tools:", search_nursery_order.name, draft_customer_message.name, log_nursery_order_update.name)

# Structured extraction from customer messages.
structured_llm = llm.with_structured_output(NurseryOrderRecord)
customer_messages = [
    "Hi, I am Ananya. I need 2 money plants on 5 December. Payment is pending.",
    "Hello, Rahul here. I ordered one aloe vera plant. I have paid already.",
    "I am Meera. I want one ceramic pot, but I have not paid yet.",
    "This is Kiran. I need 3 potting mix packs next Monday."
]
for message in customer_messages:
    print("\\nOriginal message:", message)
    try:
        record = structured_llm.invoke(
            "Extract only details explicitly stated. Do not guess missing values.\\n" + message
        )
        print("Structured record:", record.model_dump())
    except Exception as error:
        print("Could not extract record:", error)

from langchain.agents import create_agent
SYSTEM = """
You are GreenLeaf AI, a helpful plant nursery order assistant.
Use search_nursery_order to find a demo order, draft_customer_message to prepare
a customer message, and log_nursery_order_update to save a user-confirmed update.
Never invent order IDs, customer details, quantities, dates, stock, or payment status.
Ask for missing information. Never assume payment is completed.
Do not save updates unless the user requests it; ask confirmation before important changes.
The message tool only drafts text; it does not send WhatsApp messages.
Be polite, concise, and clear.
"""
agent = create_agent(
    model=llm,
    tools=[search_nursery_order, draft_customer_message, log_nursery_order_update],
    system_prompt=SYSTEM
)
print("GreenLeaf AI Agent created successfully!")

conversation_history = []
last_result = None
def chat(message: str) -> str:
    global conversation_history, last_result
    last_result = agent.invoke({
        "messages": conversation_history + [{"role": "user", "content": message}]
    })
    conversation_history = last_result["messages"]
    return conversation_history[-1].content

if __name__ == "__main__":
    print(chat("Find nursery order GL-101 and show its current status."))
    print(chat("Draft a polite update to Ananya about her money plant order."))
    print(chat("Find order GL-102 and tell me its payment status."))
