from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
# from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_ollama import ChatOllama
# Here we are explicitly calling search by implementing TavilyClient but better approach could be using their langchain integration 
# because they also have langchain created for searching

from langchain_tavily import TavilySearch

# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """Return a mock search result for a query."""
#     # This is a mock implementation of a search function.
#     # In a real-world scenario, you would integrate with a search engine API.
#     return tavily.search(query = query);


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
tools = [TavilySearch()] #no need to add query param here : prev tools = [search]  using tavily langchain search tool directly makes agent make much more configs like adding params like advanced config while making tool call
agent = create_agent(model=llm, tools=tools)
#Here LLM decides which tool to use based on the query. It can also decide to not use any tool and answer directly.
#Agent helps in orchestrating the flow of information between the LLM and the tools, allowing for more complex interactions and decision-making.


def main():

    print("Hello from langchain-course!")
    result = agent.invoke(
        {"messages": [HumanMessage(content="What is the weather in India?")]}
    )
    print(result)


if __name__ == "__main__":
    main()
