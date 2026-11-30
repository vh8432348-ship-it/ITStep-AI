
from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")


model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=api_key,
    temperature=0.3,
    timeout=30,
    max_retries=0
)

system_message = SystemMessage(
    content="Ти — дружній чат-бот. Відповідай українською мовою."
)


messages = [system_message]


def summarize_history(history):

    conversation = [
        message for message in history
        if not isinstance(message, SystemMessage)
    ]

    dialogue = ""

    for message in conversation:

        if isinstance(message, HumanMessage):
            dialogue += f"Human: {message.content}\n"

        elif isinstance(message, AIMessage):
            dialogue += f"AI: {message.content}\n"


    summary_prompt = f"""
    Твоє завдання — підсумувати всю розмову
    в декількох реченнях.

    Зберігай якомога більше важливих деталей:
    - факти;
    - імена;
    - числа;
    - уподобання користувача;
    - домовленості;
    - контекст попередніх запитань та відповідей.

    Не вигадуй інформацію та не втрачай важливі деталі.

    Розмова:
    {dialogue}

    Підсумок:
    """

    summary = model.invoke(summary_prompt)

    return summary.content


print("Введіть 'exit' для завершення роботи.")


while True:

    question = input("Ви: ").strip()

    if question.lower() == "exit":
        print("До побачення!")
        break

    if not question:
        continue

    try:

        messages.append(HumanMessage(content=question))

        response = model.invoke(messages)

        print(f"Бот: {response.content}\n")
        messages.append(AIMessage(content=response.content))


        if len(messages) - 1 > 4:

            print("Підсумовування історії...\n")

            summary = summarize_history(messages)

            messages = [
                system_message,
                AIMessage(
                    content=f"Підсумок попередньої розмови: {summary}"
                )
            ]

    except Exception as e:

        print(f"Помилка: {repr(e)}")
