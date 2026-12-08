from src.llm.z3_model import load_logic_context
from src.llm.llm_functions import make_tool, chat_turn, Session

def main():
    logic_context = load_logic_context()
    evaluate_tool = make_tool(logic_context["variables"])
    session = Session()
    messages = []

    while True:
        user_input = input("Você: ")
        if user_input.lower() in {"sair", "exit"}:
            break
        messages.append({"role": "user", "content": user_input})
        print("Assistente:", chat_turn(messages, evaluate_tool, session, logic_context))

if __name__ == "__main__":
    main()