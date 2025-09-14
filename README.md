# Toxicity Comment Classifier

A Gradio app that classifies text into 6 toxicity categories:

- toxic
- severe_toxic
- obscene
- threat
- insult
- identity_hate

## Live Demo
Try the app here: [Hugging Face Spaces](https://huggingface.co/spaces/dewansh13/TOXICITY_COMMENT)

## Files
- `app.py` — Gradio app
- `requirements.txt` — Python dependencies
- `vocab.txt` — TextVectorization vocabulary
- `toxicitymodel1.h5` — trained Keras model

## Run Locally
```bash
pip install -r requirements.txt
python app.py
