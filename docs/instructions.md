# Ingesting data

- Download the dataset 'data\source\data.txt'.
- Create an EC2 instance > docker container >


# DESIGNING THE SOLUTION

what do we mean by talk to our data
- data structure - yes or no
- if data is not structured - text,pdf,images - we can follow RAG based approach
- if yes - it is relational database - api's for usual analytics
- client has also given SOP - standard operation procedure

- QUERY DETAILS                
- questions based on loactions
- based on coordinate
- based on perishable
- temperature, refrigerator based questions
- weather conditions
- combination of above
- query from SOP

- SECURITY
- how do we ensure agent does not insert or delete the data
- what does it take to build this with security in mind?

- DATASOURCES - relation db, knowledge from SOP
- we can use mcp to connect with relational db, tools for the data
- if we want to expose this mcp to an ai agent we can use these tools and give us the answer.
- tools =>

- instead of MCP we can also use TEXT2SQL- agent writes dynamic queries to retrieve data from db.
- cons: if query is not correct, we will not get result - can be solved if we create and agent that can interact and see the previous response - multiturn comprehension
- pros: not limited, faster prototype.

- for relational DB - text2sql
- for knowledge from SOP - RAG -chunking, semantic search, response should contain source info for validation.

# SYSTEM ARCHITECTURE

# SOP INGESTION LOGIC
- sop ingestion 
- data -> chunking based on extension
- md -split headers - section - text splitters- chunks |  embedding - pineconde index
- csv,xlsx - df -row-dict-str-text splitters- chunks   |

