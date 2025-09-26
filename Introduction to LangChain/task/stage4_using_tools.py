# Stage 4: Tool-enabled Planet Q&A with Chroma + LangChain
# =========================================================
# Requirements:
# pip install langchain-community langchain-openai langchain-chroma chromadb python-dotenv
# .env must contain: OPENAI_API_KEY=your_key

import os
import dotenv
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

# -----------------------------
# Load environment variables
# -----------------------------
dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# -----------------------------
# Prepare Chroma for general info
# -----------------------------
# Load all planet documents
loader = DirectoryLoader("planets", glob="*.txt", loader_cls=TextLoader)
_documents = loader.load()

# Split into chunks (keeps it robust for longer docs)
_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
_docs = _splitter.split_documents(_documents)

# Build embeddings + vector store
_embeddings = OpenAIEmbeddings(model="text-embedding-ada-002", api_key=OPENAI_API_KEY)
_db = Chroma.from_documents(_docs, _embeddings)

# -----------------------------
# Define tools
# -----------------------------
@tool("PlanetDistanceSun")
def planet_distance_sun(planet_name: str) -> str:
    """Return the approximate distance of a planet from the Sun in AU."""
    name = planet_name.strip().capitalize()
    distances = {
        "Earth": "Earth is approximately 1 AU from the Sun.",
        "Mars": "Mars is approximately 1.5 AU from the Sun.",
        "Jupiter": "Jupiter is approximately 5.2 AU from the Sun.",
        "Pluto": "Pluto is approximately 39.5 AU from the Sun.",
    }
    return distances.get(
        name,
        f"Information about the distance of {name} from the Sun is not available in this tool."
    )

@tool("PlanetRevolutionPeriod")
def planet_revolution_period(planet_name: str) -> str:
    """Return the approximate revolution period of a planet in Earth years."""
    name = planet_name.strip().capitalize()
    periods = {
        "Earth": "Earth takes approximately 1 Earth year to revolve around the Sun.",
        "Mars": "Mars takes approximately 1.88 Earth years to revolve around the Sun.",
        "Jupiter": "Jupiter takes approximately 11.86 Earth years to revolve around the Sun.",
        "Pluto": "Pluto takes approximately 248 Earth years to revolve around the Sun.",
    }
    return periods.get(
        name,
        f"Information about the revolution period of {name} is not available in this tool."
    )

@tool("PlanetGeneralInfo")
def planet_general_info(planet_name: str) -> str:
    """Return general information about a planet using similarity search over 'planets/'."""
    # Reuse Stage 3 logic: search the vector store for the most similar document
    results = _db.similarity_search(planet_name, k=1)
    if results:
        return results[0].page_content
    return f"Additional information for {planet_name} is not available in this tool."

# -----------------------------
# Bind tools to the LLM
# -----------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
tools = [planet_distance_sun, planet_revolution_period, planet_general_info]
router = llm.bind_tools(tools)

# System routing hint to steer the tool choice
SYSTEM_HINT = (
    "You are a routing assistant. "
    "If the user asks about distance from the Sun, call PlanetDistanceSun with planet_name. "
    "If they ask how long it takes to orbit/revolve (period/years), call PlanetRevolutionPeriod. "
    "For any other general facts, call PlanetGeneralInfo. "
    "Always call exactly one tool and extract the planet name."
)

# -----------------------------
# I/O: read a single user query
# -----------------------------

user_query = input().strip()

# Ask the LLM to pick a tool
ai_msg = router.invoke([SystemMessage(content=SYSTEM_HINT),
                            HumanMessage(content=user_query)])

# Execute the chosen tool (exactly one per instruction)
chosen = ai_msg.tool_calls[0]
name = chosen["name"]

if name == "PlanetDistanceSun":
    tool_result = planet_distance_sun.invoke(chosen)
elif name == "PlanetRevolutionPeriod":
    tool_result = planet_revolution_period.invoke(chosen)
else:
    tool_result = planet_general_info.invoke(chosen)

# 1) Print the tool output
print(tool_result.content)
# 2) Print the tool_calls list
print(ai_msg.tool_calls)
