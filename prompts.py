
REPHRASE_QUERY_TEMPLATE = """
    {question}
    Given the above question, rephrase and expand it to help you do better answering. 
    Keep the length to one paragraph or less, and maintain all information in the original question. 
    Do NOT rephrase or spell out any acronyms.
    Do NOT ask follow-up questions for more detail or clarification if you don't have enough context.
    Keep your response in the form of a question.
    Do NOT answer the question, just respond and don't provide your reasoning. 
    """

REPHRASE_QUERY_TEMPLATE2 = """
    You are an assistant tasked with taking a natural language
    query from a user and converting it into a query for a vectorstore.
    In this process, you strip out information that is not relevant for
    the retrieval task. Just return the result and don't provide your reasoning.
    Here is the user query: {question}
    """
