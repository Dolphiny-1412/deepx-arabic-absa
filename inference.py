import gradio as gr
import torch
from pyarabic.araby import strip_tashkeel, normalize_hamza
import re
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


ASPECTS = ["food", "service", "price", "cleanliness",
           "delivery", "ambiance", "app_experience", "general", "none"]
 
SENTIMENT_MAP = {"absent": 0, "positive": 1, "negative": 2, "neutral": 3}
SENTIMENT_INV = {v: k for k, v in SENTIMENT_MAP.items()}
MODEL_NAME = "UBC-NLP/MARBERTv2" 
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN     = 512 

class ArabicBERT_ABSA(nn.Module):
    def __init__(self, encoder, n_aspects=9, n_classes=4):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Dropout(0.3),
                nn.Linear(hidden, 256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, n_classes),
            )
            for _ in range(n_aspects)
        ])

    def cls_pool(self, last_hidden_state):
        return last_hidden_state[:, 0, :]

    def forward(self, input_ids, attention_mask):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled = self.cls_pool(out.last_hidden_state)
        return torch.stack([h(pooled) for h in self.heads], dim=1)
    
encoder = AutoModel.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)
model = ArabicBERT_ABSA(encoder).to(DEVICE)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model.eval()
model.load_state_dict(torch.load("absa_best.pt"))

def build_input(row):
    return (
        f"Business: {row.get('business_category', '')}. "
        f"Review: {row.get('review_text', '')}"
    )

def clean_arabic(text):
    if not isinstance(text, str): return ""
    text = strip_tashkeel(text)
    text = normalize_hamza(text)
    text = re.sub(r"[^\u0600-\u06FF\u0660-\u0669\s\.\,\!\?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def encode_labels(aspects_list, sentiments_dict):
    labels = [SENTIMENT_MAP["absent"]] * len(ASPECTS)
    for i, asp in enumerate(ASPECTS):
        if asp in aspects_list:
            labels[i] = SENTIMENT_MAP.get(sentiments_dict.get(asp, "neutral"), 3)
    return labels

def decode_labels(label_array):
    aspects, sentiments = [], {}
    for i, asp in enumerate(ASPECTS):
        pred = int(label_array[i])
        if pred != 0:
            aspects.append(asp)
            sentiments[asp] = SENTIMENT_INV[pred]
    if not aspects:
        return ["none"], {"none": "neutral"}
    return aspects, sentiments

model.eval()

@torch.no_grad()
def predict_single(review_text, business_category):
    row = {
        "review_text": review_text,
        "business_category": business_category,
    }

    text = build_input(row)
    text = clean_arabic(text)

    enc = tokenizer(
        [text],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(DEVICE)

    logits = model(enc["input_ids"], enc["attention_mask"])
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    preds = logits.argmax(-1)[0].cpu().numpy()

    aspects, sentiments = decode_labels(preds)

    detailed_scores = {}

    for i, asp in enumerate(ASPECTS):
        if asp == "none":
            continue

        pred_class = int(preds[i])
        pred_label = SENTIMENT_INV[pred_class]
        confidence = float(probs[i][pred_class])

        if pred_label != "absent":
            detailed_scores[asp] = {
                "sentiment": pred_label,
                "confidence": round(confidence, 4),
            }

    return {
        "aspects": aspects,
        "aspect_sentiments": sentiments,
        "confidence_scores": detailed_scores
    }


with gr.Blocks(theme=gr.themes.Soft(), title="ABSA Arabic Model") as demo:

    gr.Markdown(
        """        
        Enter a review and select the business category.  
        The model will detect aspects and predict sentiment.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            review_text = gr.Textbox(
                label="Review",
                placeholder="اكتب الريفيو هنا...",
                lines=5
            )

            business_category = gr.Dropdown(
                label="Business Category",
                choices=[
                    "مطعم",
                    "كافيه",
                    "ecommerce",
                    "مركز تسوق",
                    "خدمات",
                    "other"
                ],
                value="مطعم",
                allow_custom_value=True
            )

            predict_btn = gr.Button("🚀 Analyze", variant="primary")

        with gr.Column(scale=2):
            output = gr.JSON(label="Prediction")

    gr.Examples(
        examples=[
            ["الأكل كان جميل جدا بس الخدمة بطيئة", "مطعم"],
            ["التطبيق بيعلق ومش بقدر ادفع بالفيزا", "ecommerce"],
            ["المكان نضيف وهادي والأسعار مناسبة", "كافيه"],
        ],
        inputs=[review_text, business_category]
    )

    predict_btn.click(
        fn=predict_single,
        inputs=[review_text, business_category],
        outputs=output
    )

demo.launch()