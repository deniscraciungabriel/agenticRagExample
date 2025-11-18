from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.llms.openai import OpenAI

sales_docs = SimpleDirectoryReader("data/sales/").load_data()
finance_docs = SimpleDirectoryReader("data/finance/").load_data()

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
agent = ReActAgent.from_tools(
    tools, 
    llm=llm, 
    verbose=True
)

response = agent.chat("Compare the Q3 revenue with the marketing budget and give recommendations.")
print(response)
