import os
import gradio as gr
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.models import load_model

# --- adjust these to match training if different ---
MAX_WORDS = 200000
MAX_LEN = 1800
LABELS = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']
# ----------------------------------------------------

# Load the trained Keras model
model = load_model("toxicitymodel1.h5")

# Rebuild TextVectorization and load the saved vocabulary
vectorizer = TextVectorization(
    max_tokens=MAX_WORDS,
    output_sequence_length=MAX_LEN,
    output_mode='int'
)
with open("vocab.txt", encoding="utf-8") as f:
    vocab = f.read().splitlines()
vectorizer.set_vocabulary(vocab)

def score_comment(comment: str):
    x = vectorizer([comment])
    probs = model.predict(x)[0]
    return {label: float(p) for label, p in zip(LABELS, probs)}

demo = gr.Interface(
    fn=score_comment,
    inputs=gr.Textbox(lines=3, placeholder="Enter comment to score"),
    outputs=gr.Label(num_top_classes=6),
    title="Toxicity Classifier"
)

if __name__ == "__main__":
    demo.launch()
