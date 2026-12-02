import uuid
from langgraph.types import Command
from graph import graph


def main():
    print("\nGREENLEAF — AI Plant Nursery Order Assistant")
    print("Describe a plant or gardening order. Type 'quit' to exit.")
    while True:
        message = input("\nCustomer: ").strip()
        if message.lower() in {"quit", "exit"}:
            print("GreenLeaf: Thank you for visiting GreenLeaf!")
            break
        if not message:
            print("GreenLeaf: Please enter your order requirements.")
            continue

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        try:
            result = graph.invoke({"message": message}, config)
            if "__interrupt__" in result:
                approval = result["__interrupt__"][0].value
                order = approval["order"]
                print("\nOWNER REVIEW — ORDER APPROVAL")
                print(f"Customer       : {order['customer_name']}")
                print(f"Product        : {order['product_name']}")
                print(f"Quantity       : {order['quantity']}")
                print(f"Delivery method: {order['delivery_method']}")
                print(f"Customer note  : {order['customer_note']}")
                print(f"Estimated total: Rs. {order['estimated_total']:,.2f}")
                answer = input("Approve this order request? (yes/no): ").strip().lower()
                result = graph.invoke(Command(resume=answer), config)

            print("\nGreenLeaf:", result.get("reply", "The request has been processed."))
        except Exception as exc:
            print("\nGreenLeaf: I couldn't prepare this order request.")
            print("Please include customer name, product, quantity and delivery preference.")
            print("Technical detail:", exc)


if __name__ == "__main__":
    main()
