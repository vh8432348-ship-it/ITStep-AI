
from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
serper_api_key = os.getenv("SERPER_API_KEY")


model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=api_key,
    temperature=0.3,
    timeout=30,
    max_retries=0
)



search = GoogleSerperAPIWrapper(
    type="places",
    serper_api_key=serper_api_key,
    gl="pl",
    hl="uk",
    k=5
)


@tool
def search_restaurants(query: str) -> str:
    """
    Шукає ресторани за запитом користувача.

    Приймає назву ресторану, тип кухні
    або місце, де потрібно знайти ресторан.

    Повертає назву, посилання на сайт і рейтинг ресторанів.
    """

    results = search.results(query)

    places = results.get("places", [])

    if not places:
        return "Ресторани за цим запитом не знайдено."

    restaurants = []

    for place in places:

        name = place.get("title", "Невідомо")
        website = place.get("website", "Сайт відсутній")
        rating = place.get("rating", "Немає рейтингу")

        restaurants.append(
            f"""
            Назва: {name}
            Сайт: {website}
            Рейтинг: {rating}
            """
        )

    return "\n".join(restaurants)



tools = [search_restaurants]

model_with_tools = model.bind_tools(tools)



system_message = SystemMessage(
    content="""
    Ти — дружній чат-бот, який допомагає
    користувачам знаходити ресторани.

    Якщо користувач просить знайти або порекомендувати
    ресторани, використовуй інструмент search_restaurants.

    Надавай інформацію про ресторани:
    - назва;
    - посилання на сайт;
    - рейтинг.

    Не вигадуй ресторани, рейтинги та посилання.
    Використовуй лише інформацію, отриману інструментом.

    Завжди відповідай українською мовою.
    """
)



messages = [system_message]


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

        response = model_with_tools.invoke(messages)

        messages.append(response)



        while response.tool_calls:

            for tool_call in response.tool_calls:

                selected_tool = next(
                    tool for tool in tools
                    if tool.name == tool_call["name"]
                )

                result = selected_tool.invoke(
                    tool_call["args"]
                )

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"]
                    )
                )

            response = model_with_tools.invoke(messages)

            messages.append(response)

        print(f"Бот: {response.content}\n")

    except Exception as e:

        print(f"Помилка: {repr(e)}")
