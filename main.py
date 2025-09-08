from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool
import json

load_dotenv()

# ------------------ Schema ------------------
class ResearchResponse(BaseModel):
    topic: str
    summary_en: str
    summary_bn: str
    source: list[str]
    tools_used: list[str]

# ------------------ LLM & Parser ------------------
llm = ChatOpenAI(model="gpt-4o-mini")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# ------------------ Prompt ------------------
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use necessary tools.
            Return output strictly as JSON following {format_instructions}.
            - summary_en: summary in English
            - summary_bn: summary in Bengali
            Always fill both.
            """
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# ------------------ Tools & Agent ------------------
tools = [search_tool, wiki_tool, save_tool]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools,
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ------------------ User Input ------------------
query = input("What can I help you research? ")

# ------------------ Run Agent ------------------
raw_response = agent_executor.invoke({"query": query})

# ------------------ Parse Output ------------------
try:
    # Use Pydantic parser to get structured dict
    parsed_output: ResearchResponse = parser.parse(raw_response["output"])
    parsed_dict = parsed_output.dict()
    print("Parsed Output:", parsed_dict)

    # Save to file
    save_result = save_tool.func(parsed_dict)  # call your save_to_txt tool
    print(save_result['summary'])

except Exception as e:
    print("Error parsing or saving response:", e)
    print("Raw response:", raw_response)
