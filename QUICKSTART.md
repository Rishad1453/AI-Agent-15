# Quick Start Guide

## 🚀 Fast Setup (5 Minutes)

### Prerequisites
- Python 3.10+
- NVIDIA GPU with 8GB+ VRAM
- 50GB+ disk space

### Step 1: Install Unsloth (2 minutes)
```bash
pip install unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git
pip install -U xformers bitsandbytes huggingface-hub datasets transformers peft accelerate
```

### Step 2: Run the Notebook (3 minutes setup + training time)
```bash
cd /Users/rizon/Desktop/ML/AI-Agent-15
jupyter notebook fine_tuning_llm_unsloth.ipynb
```

### Step 3: Execute Cells Sequentially
1. **Environment Setup** - Installs and verifies GPU
2. **Model Loading** - Downloads Mistral-7B (15 min first time)
3. **Data Loading** - Downloads Alpaca dataset (5 min first time)
4. **Preparation** - Formats and tokenizes data (5 min)
5. **Training** - Fine-tunes model (2-3 hours depending on GPU)
6. **Evaluation** - Tests 5 prompts (2 min)
7. **Saving** - Saves model locally (5 min)

---

## ⏱️ Expected Timeline

| Step | Duration | GPU Required |
|------|----------|--------------|
| Setup & Verification | 5 min | No |
| Model Download | 15 min | No |
| Data Download & Prep | 10 min | No |
| Training (3 epochs) | 2-3 hours | Yes |
| Evaluation & Saving | 10 min | Yes |
| **Total** | **2.5-3.5 hours** | **~3 hours GPU time** |

---

## 📋 What Gets Generated

After running the notebook, you'll have:

✅ **Model Files** (14GB)
```
finetuned_model/
├── adapter_model.bin         # LoRA weights
├── pytorch_model.bin         # Model weights
├── tokenizer.model          # Tokenizer
└── config.json              # Configuration
```

✅ **Result Files** (JSON)
```
training_logs.json           # Loss, metrics, config
evaluation_results.json      # 5 test outputs
analysis.md                  # Detailed findings
```

---

## 🧪 Quick Test After Training

```python
# Load model
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./finetuned_model",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# Generate response
prompt = "What are the benefits of machine learning?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_length=256)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

---

## ⚠️ Common Issues & Quick Fixes

| Issue | Fix |
|-------|-----|
| GPU memory error | Reduce `per_device_train_batch_size=2` in Training cell |
| Slow training | Check GPU with `nvidia-smi` |
| Model not found | Run cells in order (don't skip) |
| Tokenizer issue | Reinstall transformers: `pip install --upgrade transformers` |

---

## 📖 Detailed Guides

- **Full Assignment**: See `ASSIGNMENT_GUIDE.md`
- **Complete Docs**: See `README.md`
- **Step-by-Step**: See notebook comments

---

## ✅ Assignment Checklist

- [ ] Run all notebook cells successfully
- [ ] Training loss decreases (good sign!)
- [ ] 5 test prompts generate responses
- [ ] Model saves to `finetuned_model/`
- [ ] JSON files created with results
- [ ] Review `analysis.md` for findings

---

## 🎯 You're Ready!

1. Open the notebook
2. Run cells top to bottom
3. Monitor GPU usage with `watch nvidia-smi`
4. Check results in generated JSON files
5. Review analysis.md for insights

**That's it! Happy fine-tuning! 🚀**
