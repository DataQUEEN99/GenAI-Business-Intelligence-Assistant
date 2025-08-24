import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

# Load dataset
df = pd.read_csv("ADSI_Table_1A.2.csv")

# Load Hugging Face AI model (open-source, no API key needed)
generator = pipeline("text-generation", model="tiiuae/falcon-7b-instruct")

st.title("🤖 JIN AI Assistant - Business Intelligence")
st.subheader("Ask me anything about Road Accidents in India 🚦")

# User input
query = st.text_input("💬 Ask your question:")

if query:
    st.write("🤖 Thinking...")

    # AI prompt
    prompt = f"""You are a data analyst. Convert this question into Python Pandas code.
    Question: {query}
    Dataset columns: {list(df.columns)}

    Rules:
    - Use df as the dataframe.
    - Store tabular answers in variable 'result'.
    - Store plots in variable 'plot'.
    - Do not return explanations, only code.
    """

    ai_code = generator(prompt, max_length=200)[0]['generated_text']

    st.write("🔍 AI Generated Code:")
    st.code(ai_code, language="python")

    try:
        # Run the AI code safely
        local_vars = {"df": df, "pd": pd, "plt": plt}
        exec(ai_code, {}, local_vars)

        if "result" in local_vars:
            st.write(local_vars["result"])
        if "plot" in local_vars:
            st.pyplot(local_vars["plot"])

    except Exception as e:
        st.error(f"⚠️ Error: {e}")
