#USING TOOLS
import dotenv
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv


#------------------------------------------------------------------------------------
#Example for langchain_core tool

# @tool("DuckDuckGoSearch")
# def duckduckgoSearchTool(query: str) -> str:
#     """useful for searching the web using duckduckgo"""
#     if "best coffee shops" in query.lower():
#         return "The best coffee shops in London are: Starbucks, Costa, and Caffe Nero."
#     elif "best restaurants near me" in query.lower():
#         return "The best restaurants near you are: Pizza Hut, Taco Bell, and Subway."
#     elif "python tutorial" in query.lower():
#         return "Python tutorials can be found on platforms like CodeAcademy and freeCodeCamp."
#     else:
#         return f"No results found for your query: {query}."
# #invoque the tool and pass the arguments.
# print(duckduckgoSearchTool.invoke({"query":"best coffee shops in London"}))


#------------------------------------------------------------------------------------
#Example for langchain_community.tools - DuckDuckGoSearchResults
# try:
#     search = DuckDuckGoSearchResults()
#     result = search.invoke("Best coffee shops in London")
#     print(result)
# except Exception as e:
#     print(f"Error using DuckDuckGoSearchResults: {e}")


#------------------------------------------------------------------------------------
#CALLING TOOLS
#list of tools to be used with the language model.
#we only have one tool, but it can be more than one tool.

#------------------------------------------------------------------------------------

dotenv.load_dotenv()

# Initialize the ChatGroq language model with specified parameters
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.6,
    max_retries=2,
    api_key=os.getenv("OPENAI_API_KEY")
)

@tool("DuckDuckGoSearch")
def duckduckgoSearchTool(query: str) -> str:
    """Useful for searching the web using DuckDuckGo."""
    if "best coffee shops" in query.lower():
        return "The best coffee shops in London are: Starbucks, Costa, and Caffè Nero."
    elif "best restaurants near me" in query.lower():
        return "The best restaurants near you are:  Pizza Hut, McDonald's, and Subway."
    elif "python tutorial" in query.lower():
        return "Python tutorials can be found on platforms like Codecademy and freeCodeCamp."
    else:
        return f"No results found for your query: {query}."

tools_list = [duckduckgoSearchTool]

model_with_tools = llm.bind_tools(tools_list)


user_query = "What are the best coffee shops in London?"

identified_tools = model_with_tools.invoke(user_query)

response = duckduckgoSearchTool.invoke(identified_tools.tool_calls[0]) # we select the first result since we have only one tool
print(response.content)
