import streamlit as st
from transformers import BartTokenizer, BartForConditionalGeneration
from openai import OpenAI
import re
import nltk

nltk.download('punkt')

# ---------------------------------
# Load summarization model (BART)
# ---------------------------------
@st.cache_resource
def load_model():
    model_name = "facebook/bart-large-cnn"
    tokenizer = BartTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# ---------------------------------
# Email Preprocessing
# ---------------------------------
def preprocess_email(email_text):
    email_text = re.sub(r'(?i)(thanks|regards|sincerely|best|disclaimer).*', '', email_text)
    email_text = re.sub(r'\n+', '\n', email_text)
    return email_text.strip()

# ---------------------------------
# Email Summarization (BART)
# ---------------------------------
def summarize_email(email_text):
    inputs = tokenizer([email_text], max_length=1024, return_tensors="pt", truncation=True)
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=120,
        min_length=30,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# ---------------------------------
# Response Generation (GPT)
# ---------------------------------
def generate_reply(summary, api_key, user_instruction=""):
    client = OpenAI(api_key=api_key)
    prompt = f"""
You are an AI email assistant. Based on the summary below, write a professional, context-aware reply.
Summary: {summary}
{user_instruction}
Ensure your reply is polite, concise, and suitable for corporate email communication.
"""
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Error generating reply: {e}"

# ---------------------------------
# Streamlit UI
# ---------------------------------
st.set_page_config(page_title="AutoMail - Summarizer + Reply Generator", layout="centered")

st.title("📧 AutoMail: Email Summarizer & Response Generator")
st.write("Automatically summarize and draft replies to emails using AI.")

# API Key input
api_key = st.text_input("Enter your OpenAI API Key:", type="password")

email_input = st.text_area("Paste your email content below:", height=250)

if st.button("Generate Summary & Reply"):
    if email_input.strip() == "":
        st.warning("Please paste an email first.")
    elif not api_key:
        st.warning("Please enter your OpenAI API key.")
    else:
        cleaned_text = preprocess_email(email_input)
        with st.spinner("Generating summary..."):
            summary = summarize_email(cleaned_text)
        st.subheader("🧾 Email Summary:")
        st.write(summary)

        with st.spinner("Generating reply..."):
            reply = generate_reply(summary, api_key)
        st.subheader("✉️ Suggested Reply:")
        st.text_area("You can edit the draft before sending:", value=reply, height=200)
