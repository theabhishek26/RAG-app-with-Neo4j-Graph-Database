# RAG with Neo4j

## 📌 Overview

This project demonstrates how to build a **Retrieval-Augmented Generation (RAG)** pipeline using **Neo4j** as the knowledge graph and **Groq LLaMA 3.1** as the large language model. The workflow involves extracting entities and relationships from Wikipedia articles, storing them in a Neo4j graph, and enabling retrieval through both graph queries and vector similarity search.

---

## 🚀 Features

* Load documents from Wikipedia.
* Split text into chunks using token-based splitting.
* Use LLaMA model (via Groq API) to extract entities and relationships.
* Store extracted knowledge in Neo4j AuraDB.
* Visualize graph structure with **yFiles Jupyter Graphs**.
* Build a **hybrid vector index** (graph + embeddings) in Neo4j.
* Extract structured entities with Pydantic schemas.
* Run Cypher queries to explore the knowledge graph.

---

## 🛠️ Setup Instructions

### 1. Install Dependencies

```bash
pip install langchain langchain-community langchain-openai langchain-experimental
pip install neo4j wikipedia tiktoken langchain-text-splitters
pip install groq langchain_groq
pip install yfiles_jupyter_graphs
```

### 2. Configure Environment Variables

```python
import os
os.environ["groq_api_key"] = "<YOUR GROQ API KEY>"
os.environ["NEO4J_URI"] = "neo4j+s://<your-instance>.databases.neo4j.io"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "<your-password>"
```

### 3. Connect to Neo4j

```python
from langchain_community.graphs import Neo4jGraph
graph = Neo4jGraph()
```

### 4. Load Documents

```python
from langchain.document_loaders import WikipediaLoader
raw_documents = WikipediaLoader(query="Cricket").load()
```

### 5. Split Documents

```python
from langchain.text_splitter import TokenTextSplitter
text_splitter = TokenTextSplitter(chunk_size=512, chunk_overlap=24)
documents = text_splitter.split_documents(raw_documents[:3])
```

### 6. Extract Graph Data with LLM

```python
from langchain_groq import ChatGroq
from langchain_experimental.graph_transformers import LLMGraphTransformer

llm = ChatGroq(groq_api_key=os.environ["groq_api_key"], model_name="llama-3.1-8b-instant")
llm_graph_transformer = LLMGraphTransformer(llm=llm)

graph_documents = llm_graph_transformer.convert_to_graph_documents(documents)

# Add to Neo4j
graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)
```

### 7. Query the Graph

```python
default_cypher = "MATCH (s)-[r:MENTIONS]->(t) RETURN s, r, t LIMIT 50"
```

### 8. Visualize Graph

```python
from yfiles_jupyter_graphs import GraphWidget
from neo4j import GraphDatabase
from IPython.display import display

def showGraph(cypher: str = default_cypher):
    driver = GraphDatabase.driver(
        uri=os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
    )
    session = driver.session()
    widget = GraphWidget(graph=session.run(cypher).graph())
    widget.node_label_mapping = 'id'
    display(widget)
    return widget

showGraph()
```

### 9. Create Vector Index

```python
from langchain_community.vectorstores import Neo4jVector
from langchain_openai import OpenAIEmbeddings

vector_index = Neo4jVector.from_existing_graph(
    OpenAIEmbeddings(),
    search_type="hybrid",
    node_label="Document",
    text_node_properties=["text"],
    embedding_node_property="embedding"
)
```

### 10. Extract Entities with Schema

```python
from langchain_core.pydantic_v1 import BaseModel, Field

class Entities(BaseModel):
    names: list[str] = Field(..., description="List of entity names")

from langchain.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are extracting organisation and person entities from the text."),
    ("human", "Use the given format to extract information from the following input: {question}")
])

entity_chain = prompt | llm.with_structured_output(Entities)

entity_chain.invoke({
    "question": "When was first Test match occured ?"
})
```

---

## 📊 Example Cypher Queries

* Show all nodes and relationships:

```cypher
MATCH (s)-[r]->(t) RETURN s, r, t LIMIT 50
```

* Find documents mentioning "Cricket":

```cypher
MATCH (d:Document) WHERE d.text CONTAINS "Cricket" RETURN d LIMIT 10
```

* Get all entities related to "India":

```cypher
MATCH (e {id:"India"})--(n) RETURN e,n LIMIT 20
```

---

## 📌 Notes

* Replace credentials with your own **Neo4j AuraDB** instance details.
* Ensure Groq API key is stored in Colab `userdata` or environment variables.
* Adjust `chunk_size` and `model_name` based on use case.

---

## 📂 Repository Structure

```
RAG-with-Neo4j/
│-- RAG_with_Neo4j.ipynb   # Jupyter Notebook version
        # This documentation
│-- Documentation       # Documentation
```

---

