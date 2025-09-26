import dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import FewShotPromptTemplate

dotenv.load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5, max_retries=2)

# Ejemplos (few-shot)
examples = [
    {
        "planet": "Jupiter",
        "description": (
            "Jupiter is the largest planet in the solar system.\n"
            "It is a gas giant primarily composed of hydrogen and helium.\n"
            "It has a Great Red Spot, a massive storm, and at least 79 known moons, "
            "including Ganymede, the largest moon in the solar system."
        )
    },
    {
        "planet": "Mars",
        "description": (
            "Mars is the fourth planet from the Sun.\n"
            "It has a thin atmosphere composed mainly of carbon dioxide and is known "
            "for its red appearance due to iron oxide on its surface.\n"
            "Notable features include Olympus Mons, the largest volcano in the solar system, "
            "and Valles Marineris, a vast canyon system."
        )
    }
]

# Plantilla para cada ejemplo
example_prompt = PromptTemplate(
    input_variables=["planet", "description"],
    template="> {planet}\n{description}"
)

# Prompt final con few-shot
planet_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix=(
        "You are an expert assistant that answers questions about planets.\n"
        "The user will only input the planet's name (not a full question).\n"
        "Transform that input into a well-structured, informative response that includes:\n"
        "- Physical characteristics (size, composition, atmosphere)\n"
        "- Notable features (rings, moons, surface conditions)\n"
        "- Scientific or historical significance\n"
        "- Fun or surprising facts\n\n"
        "Format the output in clear, concise paragraphs so it’s easy to read.\n\n"
        "Here are some examples:"
    ),
    suffix="> {planet}\n",
    input_variables=["planet"]
)

formatted_prompt = planet_prompt.format(planet="Saturn")

response = llm.invoke(formatted_prompt)
print(response.content)