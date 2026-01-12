import getpass
import os
import shutil

#from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import MessagesState
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage,convert_to_messages
def _set_env(key: str):
    if key not in os.environ:
        os.environ[key] = getpass.getpass(f"{key}:")

_set_env("GOOGLE_API_KEY")

#write all files in the current working directory to buffer.txt
cwd_files=os.listdir(os.getcwd())
try:
    with open('buffer.txt','w') as buffer_handler:
        for file in cwd_files:
            if os.path.isfile(os.path.join(os.getcwd(),file)) and file!='buffer.txt'and file!='gollum.py'and file!="pyproject.toml":
                fhand=open(file,'r')
                buffer_handler.write(f"start of file: {file}----------------")
                buffer_handler.write('\n')
                shutil.copyfileobj(fhand,buffer_handler)
                buffer_handler.write('\n')
                buffer_handler.write(f"end of file: {file}----------------")
                buffer_handler.write('\nDELIMITER-TRAVERSAL\n')
                fhand.close()

except FileNotFoundError as e:
    print(e,":\n retry")


docs_list=[]
try:
    with open('buffer.txt','r') as buffer_handler:
        docs_list=[buffer_handler.read().split('\nDELIMITER-TRAVERSAL\n ')]
except:
    print("error: unable to write to file")

#split text
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=100, chunk_overlap=50
)
with open('buffer.txt','r') as f:
    doc_splits = text_splitter.split_text(f.read())# docsplits now has the contents of buffer, split into chunks
#using google-genai embeddings
vectorstore = InMemoryVectorStore.from_texts(
    texts=doc_splits, embedding=GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
)

retriever = vectorstore.as_retriever()#VectorStoreRetriever

from langchain.tools import tool
#tool node to retrieve information
@tool
def retrieve_blog_posts(query: str) -> str:
    """Search and return information about files given. each file is the content between start of file: file-name and end of file: file-name"""
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])

retriever_tool = retrieve_blog_posts
#retriever_tool.invoke({"query": "types of reward hacking"})

response_model = init_chat_model("google_genai:gemini-2.5-flash", temperature=0)


def generate_query_or_respond(state: MessagesState):
    """Call the model to generate a response based on the current state. Given
    the question, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    response = (
        response_model
        .bind_tools([retriever_tool]).invoke(state["messages"])  
    )
    return {"messages": [response]}

from pydantic import BaseModel, Field
from typing import Literal
#grade files to check for relevance
GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


class GradeDocuments(BaseModel):  
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )

#using gemini-2.5-flash by default
grader_model = init_chat_model("google_genai:gemini-2.5-flash", temperature=0)


def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = (
        grader_model
        .with_structured_output(GradeDocuments).invoke(  
            [{"role": "user", "content": prompt}]
        )
    )
    score = response.binary_score

    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"
#rewrite user prompt if needed
REWRITE_PROMPT = (
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:"
    "\n ------- \n"
    "{question}"
    "\n ------- \n"
    "Formulate an improved question:"
)


def rewrite_question(state: MessagesState):
    """Rewrite the original user question."""
    messages = state["messages"]
    question = messages[0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [HumanMessage(content=response.content)]}
GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)

#final node, generates a response
def generate_answer(state: MessagesState):
    """Generate an answer."""
    question = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}
#defining the workflow and compiling the agent
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

workflow = StateGraph(MessagesState)

# Define the nodes we will cycle between
workflow.add_node(generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retriever_tool]))
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)

workflow.add_edge(START, "generate_query_or_respond")

# Decide whether to retrieve
workflow.add_conditional_edges(
    "generate_query_or_respond",
    # Assess LLM decision (call `retriever_tool` tool or respond to the user)
    tools_condition,
    {
        # Translate the condition outputs to nodes in our graph
        "tools": "retrieve",
        END: END,
    },
)

# Edges taken after the `action` node is called.
workflow.add_conditional_edges(
    "retrieve",
    # Assess agent decision
    grade_documents,
)
workflow.add_edge("generate_answer", END)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

# Compile
graph = workflow.compile()
#for original code; remove the function
def gollum():
    for chunk in graph.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "how is file2 using file1",
                }
            ]
        }
    ):
        for node, update in chunk.items():
            print("Update from node", node)
            update["messages"][-1].pretty_print()
            print("\n\n")
#answer()
