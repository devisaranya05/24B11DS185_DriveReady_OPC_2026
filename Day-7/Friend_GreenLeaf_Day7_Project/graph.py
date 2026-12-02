from typing import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from tools import llm, save_nursery_order


class NurseryOrder(BaseModel):
    """Structured plant nursery order prepared from the customer's message."""
    customer_name: str = Field(description="Customer's name; use 'Not provided' if absent")
    product_name: str = Field(description="Plant or gardening product requested")
    quantity: int = Field(description="Number of units requested", ge=1)
    delivery_method: str = Field(description="Pickup or delivery, as stated; use 'Not specified' if absent")
    customer_note: str = Field(description="Other relevant customer instructions; use 'None' if absent")
    estimated_total: float = Field(description="Estimated total in Indian rupees based only on the sample catalogue prices; use 0 if product or price is unknown", ge=0)


class GreenLeafState(TypedDict, total=False):
    message: str
    order: dict
    approved: bool
    reply: str


extractor = llm.with_structured_output(NurseryOrder)


def planning_and_sales(state: GreenLeafState) -> dict:
    """Prepare a structured draft; this node does not save or confirm stock."""
    order = extractor.invoke(
        "Extract the order details from this customer message. Do not invent details. "
        "GreenLeaf sample catalogue prices (illustrative): money plant Rs.149, "
        "aloe vera Rs.99, indoor plant Rs.199, potting mix Rs.120, ceramic pot Rs.180. "
        "Calculate estimated_total only when the product clearly matches a listed item; "
        "otherwise set it to 0. Customer message: " + state["message"]
    )
    return {"order": order.model_dump()}


def owner_approval(state: GreenLeafState) -> dict:
    decision = interrupt({"question": "Approve this nursery order request?", "order": state["order"]})
    approved = str(decision).strip().lower() in {"yes", "y", "approve", "approved"}
    return {"approved": approved}


def operations(state: GreenLeafState) -> dict:
    order = state["order"]
    save_nursery_order(order)
    return {"reply": (
        f"Your request for {order['quantity']} x {order['product_name']} has been recorded. "
        "A GreenLeaf team member can follow up. This is not a confirmed stock reservation, "
        "payment, or delivery booking."
    )}


def decline(state: GreenLeafState) -> dict:
    return {"reply": "The request was not approved, so GreenLeaf did not save it as an approved order. No stock was reserved and no payment or delivery was made."}


def route_after_approval(state: GreenLeafState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(GreenLeafState)
builder.add_node("planning_and_sales", planning_and_sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)
builder.add_edge(START, "planning_and_sales")
builder.add_edge("planning_and_sales", "owner_approval")
builder.add_conditional_edges("owner_approval", route_after_approval, {"operations": "operations", "decline": "decline"})
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
