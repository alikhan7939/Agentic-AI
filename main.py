import os 
import certifi
import requests
from dotenv import load_dotenv
from langchain_tavily import TavilySearch

from langchain_groq import ChatGroq
from langchain.tools import tool
import requests

from langchain_classic.agents import create_react_agent, AgentExecutor
from langsmith import Client
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


###################################
#            ***API KEYS***
###################################

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


###################################
#            ***SEARCH TOOL***
###################################

search_tool = TavilySearch(max_results=2)

@tool
def get_weather_data(city:str) -> str:
    """
    Fetch current weather information for city
    """
    url = (
        f"https://api.weatherstack.com/current?"
        f"access_key={WEATHERSTACK_API_KEY}&query={city}"
    )

    response = requests.get(url)

    data = response.json()
    if "current" not in data:
        f"could not fetch data for city"
    
    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )


###################################
#            ***LLM***
###################################

llm = ChatGroq(
    model=GROQ_MODEL,  
    api_key=GROQ_API_KEY
)

response = llm.invoke("What year is it?")
print(response.content)

###################################
#            ***PROMPT***
###################################

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

###################################
#            ***TOOLS***
###################################

tools = [search_tool, get_weather_data]

###################################
#            ***AGENT***
###################################

agent = create_tool_calling_agent(
    llm=llm,
    tools=tools, 
    prompt=prompt)

###################################
#            ***AGENT EXECUTOR***
###################################

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True)

###################################
#            ***RUN***
###################################

response = agent_executor.invoke({
    "input": ("find the capital of iran"
    "and then find its current weather"
    )
})


print(response["output"])