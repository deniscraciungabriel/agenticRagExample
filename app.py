from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.llms.openai import OpenAI
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import AgentStream, ToolCallResult

sales_docs = SimpleDirectoryReader("sales/").load_data()
finance_docs = SimpleDirectoryReader("finance/").load_data()

sales_index = VectorStoreIndex.from_documents(sales_docs)
finance_index = VectorStoreIndex.from_documents(finance_docs)

sales_tool = QueryEngineTool(
    query_engine=sales_index.as_query_engine(similarity_top_k=3),
    metadata=ToolMetadata(
        name="sales",
        description="Sales reports, customer data, revenue details"
    )
)
finance_tool = QueryEngineTool(
    query_engine=finance_index.as_query_engine(similarity_top_k=3),
    metadata=ToolMetadata(
        name="finance",
        description="Budgets, expense reports, profit projections"
    )
)
tools = [sales_tool, finance_tool]

llm = OpenAI(model="gpt-3.5-turbo")
agent = ReActAgent(
    tools=tools, 
    llm=llm, 
    verbose=True
)

# Create a context to store the conversation history/session state
ctx = Context(agent)

handler = agent.run("Compare the Q3 revenue with the marketing budget and give recommendations.", ctx=ctx)

async for ev in handler.stream_events():
    # if isinstance(ev, ToolCallResult):
    #     print(f"\nCall {ev.tool_name} with {ev.tool_kwargs}\nReturned: {ev.tool_output}")
    if isinstance(ev, AgentStream):
        print(f"{ev.delta}", end="", flush=True)
        
response = await handler
print(response)
