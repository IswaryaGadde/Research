import gradio as gr
import pandas as pd
from transformers import pipeline
from io import BytesIO

# Use a lighter model for better performance and less chance of failure
qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-small", framework="pt")

# Function to preprocess the uploaded file
def preprocess_file(file):
    try:
        if file.name.endswith('.xlsx'):
            df = pd.read_excel(file.name)
        elif file.name.endswith('.csv'):
            df = pd.read_csv(file.name)
        else:
            raise ValueError("Unsupported file format. Please upload Excel or CSV.")
        df = df.dropna()
        print("Preprocessed Data Preview:\n", df.head())  # Debug
        return df
    except Exception as e:
        raise ValueError(f"Error processing file: {e}")

# Function to run LLM query on the data
def query_agent(file, prompt):
    try:
        df = preprocess_file(file)
        if df.empty:
            return "Data is empty after preprocessing.", df

        context_text = df.head(10).to_string(index=False)
        full_prompt = f"{prompt}\nContext:\n{context_text}"
        print("Full Prompt Sent to LLM:\n", full_prompt)  # Debug

        result = qa_pipeline(full_prompt, max_new_tokens=200)
        print("LLM Raw Output:\n", result)  # Debug

        answer = result[0]["generated_text"] if result else "No meaningful response generated."
        return answer, df
    except Exception as e:
        return f"Error: {str(e)}", pd.DataFrame()

# Function to generate downloadable Excel file
def download_processed(df):
    try:
        output = BytesIO()
        df.to_excel(output, index=False, engine='openpyxl')
        output.seek(0)
        return gr.File.update(value=output, filename='processed.xlsx')
    except Exception as e:
        return gr.File.update(label=f"Error: {e}")

# Gradio Interface Setup
with gr.Blocks() as demo:
    gr.Markdown("## 📊 LLM-Powered Excel/CSV Analysis Agent")

    with gr.Row():
        file_input = gr.File(label="Upload Excel or CSV")
        text_input = gr.Textbox(label="Ask your data question", lines=3)

    submit_btn = gr.Button("Run Analysis")
    result_output = gr.Textbox(label="Agent's Answer")

    download_btn = gr.Button("Download Processed Excel")
    download_output = gr.File(label="Download Processed Data")

    processed_data = gr.State()

    submit_btn.click(
        fn=query_agent,
        inputs=[file_input, text_input],
        outputs=[result_output, processed_data]
    )

    download_btn.click(
        fn=download_processed,
        inputs=[processed_data],
        outputs=[download_output]
    )

demo.launch(debug=True)