# ChatRec_Model.ipynb - Full notebook code
# --------------------------------------------------------------------
# 0. Imports and Setup
# --------------------------------------------------------------------
import os
import math
import random
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from transformers import (
    GPT2TokenizerFast,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from sklearn.model_selection import train_test_split
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import joblib

nltk.download('punkt')

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Paths (change the email folder name as needed for final submission)
BASE = Path.cwd()
DATA_DIR = Path("/Desktop/Dataset")
USERA_PATH = DATA_DIR / "userA_chats.csv"
USERB_PATH = DATA_DIR / "userB_chats.csv"

OUTPUT_DIR = BASE / "chatrec_model_output"
MODEL_DIR = OUTPUT_DIR / "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------------------------------------------
# 1. Load data
# --------------------------------------------------------------------
print("Loading CSVs...")
df_a = pd.read_csv(USERA_PATH)
df_b = pd.read_csv(USERB_PATH)

# Expect the CSVs to have a column named 'message' (or adjust below)
assert 'message' in df_a.columns, "userA_chats.csv must have column 'message'"
assert 'message' in df_b.columns, "userB_chats.csv must have column 'message'"

# Take equal length (or align as needed). We'll pair B[i] -> A[i]
min_len = min(len(df_a), len(df_b))
df_a = df_a.iloc[:min_len].reset_index(drop=True)
df_b = df_b.iloc[:min_len].reset_index(drop=True)

print(f"Paired messages: {min_len}")

# --------------------------------------------------------------------
# 2. Basic cleaning and pairing
# --------------------------------------------------------------------
import re
def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    # Basic cleaning - keep punctuation that helps language
    text = text.replace('\n', ' ').strip()
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

df_a['message'] = df_a['message'].apply(clean_text)
df_b['message'] = df_b['message'].apply(clean_text)

pairs = pd.DataFrame({
    'prompt': df_b['message'],
    'reply': df_a['message']
})

# Quick preview
print("Sample pairs:")
print(pairs.sample(5))

# --------------------------------------------------------------------
# 3. Build training examples for causal LM:
# We'll train GPT-2 to predict reply tokens given a prompt by concatenating:
#  [B_PROMPT] <sep> [A_REPLY]
# We will mask loss on the prompt tokens (labels = -100 for prompt positions)
# --------------------------------------------------------------------
SPECIAL_B = "<|B|>"
SPECIAL_A = "<|A|>"
SEP = "<|SEP|>"

pairs['combined'] = SPECIAL_B + " " + pairs['prompt'] + " " + SEP + " " + SPECIAL_A + " " + pairs['reply']

# Train/val split
train_df, val_df = train_test_split(pairs[['prompt','reply','combined']], test_size=0.08, random_state=42)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
print("Train size:", len(train_df), "Val size:", len(val_df))

# --------------------------------------------------------------------
# 4. Tokenizer & Model Setup
# --------------------------------------------------------------------
MODEL_NAME = "gpt2"  # use local cached weights if available
print("Loading tokenizer and model (this will try to load pretrained gpt2 from local cache)...")
tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
# Add special tokens
special_tokens_dict = {'additional_special_tokens': [SPECIAL_B, SPECIAL_A, SEP]}
tokenizer.add_special_tokens(special_tokens_dict)
# Ensure pad token set (GPT-2 has no pad_token by default)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model and resize token embeddings to include new special tokens
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
model.resize_token_embeddings(len(tokenizer))
model = model.to(device)

# --------------------------------------------------------------------
# 5. Encoding / Dataset class
# --------------------------------------------------------------------
MAX_LENGTH = 128  # adjust based on memory; use larger if GPU & longer conversations

def encode_combined(text: str):
    return tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding='max_length',
        return_tensors='pt'
    )

class ChatDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.examples = df['combined'].tolist()
        self.prompts = df['prompt'].tolist()
        self.replies = df['reply'].tolist()

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        combined = self.examples[idx]
        enc = tokenizer(
            combined,
            truncation=True,
            max_length=MAX_LENGTH,
            padding='max_length',
            return_attention_mask=True,
        )
        input_ids = enc['input_ids']
        attention_mask = enc['attention_mask']

        # labels: copy input_ids but mask the prompt portion (tokens before SEP and SPECIAL_A)
        # We will detect the index of SEP token id and mask tokens up to and including SEP and SPECIAL_A tokens
        sep_id = tokenizer.convert_tokens_to_ids(SEP)
        special_a_id = tokenizer.convert_tokens_to_ids(SPECIAL_A)

        # find sep position in input_ids
        labels = input_ids.copy()
        try:
            sep_positions = [i for i,t in enumerate(input_ids) if t == sep_id]
            special_a_positions = [i for i,t in enumerate(input_ids) if t == special_a_id]
            # If found both, mask positions before the start of reply (i.e., keep only reply tokens)
            if len(sep_positions) > 0 and len(special_a_positions) > 0:
                # mask up to and including the SPECIAL_A token
                mask_end = special_a_positions[0]  # index of SPECIAL_A
                for i in range(0, mask_end+1):
                    labels[i] = -100
            else:
                # If not found, fallback: mask first half roughly
                half = int(len(labels)/2)
                for i in range(0, half):
                    labels[i] = -100
        except Exception as e:
            # fallback mask
            for i in range(int(len(labels)/2)):
                labels[i] = -100

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }

train_dataset = ChatDataset(train_df)
val_dataset = ChatDataset(val_df)

# --------------------------------------------------------------------
# 6. Training using Hugging Face Trainer
# --------------------------------------------------------------------
batch_size = 2  # reduce if OOM
logging_steps = max(1, len(train_dataset)//batch_size // 5)

training_args = TrainingArguments(
    output_dir=str(MODEL_DIR),
    overwrite_output_dir=True,
    num_train_epochs=2,             # increase if you have time & compute
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=logging_steps,
    learning_rate=5e-5,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    save_total_limit=2,
    remove_unused_columns=False,    # important for custom labels in dataset
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
)

# Train
print("Starting training...")
trainer.train()
print("Training finished.")

# Save model + tokenizer
print("Saving model and tokenizer...")
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))

# joblib dump (for submission)
joblib.dump({'model_dir': str(MODEL_DIR)}, "Model.joblib")
print("Saved Model.joblib")

# --------------------------------------------------------------------
# 7. Evaluation: Perplexity from eval_loss & BLEU on a sample of validation set
# --------------------------------------------------------------------
eval_results = trainer.evaluate()
eval_loss = eval_results.get("eval_loss", None)
if eval_loss is not None:
    perplexity = math.exp(eval_loss) if eval_loss < 100 else float("inf")
else:
    perplexity = None

print("Eval loss:", eval_loss, "Perplexity:", perplexity)

# BLEU evaluation (generate replies for a small sample)
def generate_reply(prompt: str, max_new_tokens=64, num_return_sequences=1):
    # build the combined prompt (we supply only prompt and ask model to generate reply tokens after SPECIAL_A)
    # we give the model: SPECIAL_B + prompt + SEP + SPECIAL_A
    input_text = f"{SPECIAL_B} {prompt} {SEP} {SPECIAL_A}"
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    # generation (greedy with some beams if you want)
    outputs = model.generate(
        input_ids,
        max_length=min(MAX_LENGTH, input_ids.shape[-1] + max_new_tokens),
        do_sample=True,
        top_p=0.9,
        top_k=50,
        num_return_sequences=num_return_sequences,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # decode and strip the prompt prefix to return only reply portion
    replies = []
    for out in outputs:
        text = tokenizer.decode(out, skip_special_tokens=False)
        # remove everything up to SPECIAL_A token occurrence
        if SPECIAL_A in text:
            # split at the first SPECIAL_A
            reply_part = text.split(SPECIAL_A, 1)[-1]
        else:
            # fallback: remove prompt text
            reply_part = text
        # clean
        reply_part = reply_part.strip()
        replies.append(reply_part)
    return replies

# Compute BLEU on up to 100 validation examples (or all if small)
smooth = SmoothingFunction().method1
n_samples = min(200, len(val_df))
bleu_scores = []
for i in range(n_samples):
    prompt = val_df.loc[i, 'prompt']
    reference = val_df.loc[i, 'reply']
    try:
        pred = generate_reply(prompt, max_new_tokens=60, num_return_sequences=1)[0]
    except Exception as e:
        pred = ""
    # tokenization for bleu
    ref_tokens = nltk.word_tokenize(reference.lower())
    pred_tokens = nltk.word_tokenize(pred.lower())
    # handle empty
    if len(pred_tokens) == 0:
        score = 0.0
    else:
        score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth)
    bleu_scores.append(score)
avg_bleu = float(np.mean(bleu_scores)) if bleu_scores else 0.0

print(f"Avg BLEU on {n_samples} val samples: {avg_bleu:.4f}")
print("Sample generations (prompt -> prediction -> reference):")
for i in range(5):
    idx = random.randint(0, len(val_df)-1)
    p = val_df.loc[idx, 'prompt']
    r = val_df.loc[idx, 'reply']
    pred = generate_reply(p, max_new_tokens=60, num_return_sequences=1)[0]
    print("PROMPT:", p)
    print("PREDICTED:", pred)
    print("REFERENCE:", r)
    print("----")

# Save evaluation summary
eval_summary = {
    "eval_loss": eval_loss,
    "perplexity": perplexity,
    "avg_bleu": avg_bleu,
    "n_val_samples_for_bleu": n_samples
}
with open(OUTPUT_DIR / "eval_summary.json", "w") as f:
    json.dump(eval_summary, f, indent=2)

print("Saved eval_summary.json")

# --------------------------------------------------------------------
# 8. Inference utility: function to load from saved model directory
# --------------------------------------------------------------------
def load_inference_model(model_dir: str):
    tok = GPT2TokenizerFast.from_pretrained(model_dir)
    model_inf = GPT2LMHeadModel.from_pretrained(model_dir)
    model_inf.to(device)
    return tok, model_inf

# Example: load and test
# tok, model_inf = load_inference_model(str(MODEL_DIR))
# print(generate_reply("Are you coming tonight?"))

print("Notebook run complete. Model artifacts in:", MODEL_DIR)
