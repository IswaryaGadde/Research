import gradio as gr
from transformers import pipeline

# Force PyTorch backend to avoid Keras/TensorFlow errors
qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-large", framework="pt")

def run_agent(prompt):
    result = qa_pipeline(prompt, max_new_tokens=200)[0]["generated_text"]
    return result

demo = gr.Interface(
    fn=run_agent,
    inputs=gr.Textbox(lines=4, label="Ask the Chemistry Agent"),
    outputs=gr.Textbox(label="Agent's Response"),
    title="Free Chemistry Agent (no token)",
    description="Ask about chemical synthesis, safety, or reactions. Powered by Flan-T5"
)

demo.launch()
