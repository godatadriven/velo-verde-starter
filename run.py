"""python run.py A      run one sample email (A to E)
   python run.py        run all of them
"""
import importlib
import os
import sys

from langgraph.types import Command

import shop
from llm import OfflineModel, get_model

agent = importlib.import_module(os.getenv("AGENT", "agent"))


def main() -> None:
    mode = "offline stand-in" if isinstance(get_model(), OfflineModel) else "Gemini"
    print(f"Model: {mode}")
    graph = agent.build_graph()
    for name in sys.argv[1:] or list(shop.EMAILS):
        email = shop.EMAILS[name.upper()]
        config = {"configurable": {"thread_id": email["id"]}}
        print(f"\n=== Email {email['id']}: {email['body']}")
        result = graph.invoke({"email": email}, config)
        if "__interrupt__" in result:
            request = result["__interrupt__"][0].value
            order = request.get("order") or {}
            print(f"APPROVAL NEEDED\n  from:   {request['email']['sender']}\n"
                  f"  order:  {order.get('item', '-')}, {order.get('amount', '-')} euro, "
                  f"placed by {order.get('email', '-')}\n"
                  f"  draft:  {request['draft']}\n"
                  f"  refund: {request['refund']}\n  flags:  {request['flags']}")
            yes = input("Approve? [y/N] ").strip().lower() == "y"
            result = graph.invoke(Command(resume={"approved": yes, "by": "you"}), config)
        print(f"Outcome: {result['outcome']}")
    print(f"\nSent: {shop.SENT}\nRefunds: {shop.REFUNDS}\nEscalated: {shop.ESCALATIONS}")


if __name__ == "__main__":
    main()
