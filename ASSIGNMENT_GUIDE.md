# Module 15: Fine-tuning a Large Language Model using Unsloth

## Assignment Overview

This assignment guides you through fine-tuning an open-source Large Language Model (LLM) using Unsloth for memory-efficient training. You will select a model and dataset, perform supervised fine-tuning, and evaluate the results.

---

## Table of Contents

1. [Step 1: Environment Setup](#step-1-environment-setup)
2. [Step 2: Select a Pretrained Model](#step-2-select-a-pretrained-model)
3. [Step 3: Dataset Selection](#step-3-dataset-selection)
4. [Step 4: Dataset Preparation](#step-4-dataset-preparation)
5. [Step 5: Fine-Tuning with Unsloth](#step-5-fine-tuning-with-unsloth)
6. [Step 6: Training](#step-6-training)
7. [Step 7: Evaluation](#step-7-evaluation)
8. [Step 8: Model Saving](#step-8-model-saving)
9. [Deliverables Checklist](#deliverables-checklist)

---

## Step 1: Environment Setup

### 1.1 Install Required Libraries

```bash
# Install Unsloth
pip install unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git

# Install supporting libraries
pip install -U xformers bitsandbytes
pip install huggingface-hub datasets transformers peft accelerate

# Optional: For Hugging Face Hub integration
pip install huggingface-hub[cli]
```

### 1.2 Verify Installation

```python
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import TextIteratorStreamer

print(f"PyTorch version: {torch.__version__}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

---

## Step 2: Select a Pretrained Model

### 2.1 Available Unsloth-Supported Models

Choose one from the following (or similar):

| Model | Quantization | Use Case |
|-------|--------------|----------|
| `unsloth/mistral-7b-instruct-v0.2` | 4-bit | Fast, instruction-following |
| `unsloth/llama-2-7b-hf` | 4-bit | Versatile, general purpose |
| `unsloth/gemma-7b-it` | 4-bit | Efficient, good performance |
| `unsloth/Llama-3-8b-hf` | 4-bit | State-of-the-art, larger |
| `unsloth/Llama-3-70b-hf` | 4-bit | Very large (needs more VRAM) |

### 2.2 Load the Model

```python
from unsloth import FastLanguageModel

# Configuration
model_name = "unsloth/mistral-7b-instruct-v0.2"  # Change as needed
max_seq_length = 2048
dtype = None  # Auto-detect
load_in_4bit = True

# Load model with 4-bit quantization
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

print(f"Model loaded: {model_name}")
print(f"Model dtype: {model.dtype}")
```

---

## Step 3: Dataset Selection

### 3.1 Choose Your Dataset

Select one from the options below (or another relevant dataset):

| Dataset | Link | Description |
|---------|------|-------------|
| Alpaca | `tatsu-lab/alpaca` | 52K instruction-following examples |
| Alpaca-Cleaned | `yahma/alpaca-cleaned` | Cleaned version of Alpaca |
| Dolly-15k | `databricks/databricks-dolly-15k` | 15K instruction-following examples |
| OpenAssistant | `OpenAssistant/oasst1` | 161K instruction-response pairs |
| Custom | Your own | Use if you have prepared data |

### 3.2 Load Dataset from Hugging Face

```python
from datasets import load_dataset

# Load dataset (example with Alpaca)
dataset_name = "yahma/alpaca-cleaned"
dataset = load_dataset(dataset_name, split="train")

print(f"Dataset size: {len(dataset)}")
print(f"Dataset features: {dataset.column_names}")
print(f"Sample: {dataset[0]}")
```

---

## Step 4: Dataset Preparation

### 4.1 Understand Dataset Format

Different datasets have different formats. Common structures:

**Format 1: instruction-input-output**
```python
{
    "instruction": "Write a story about...",
    "input": "A brave knight",
    "output": "Once upon a time..."
}
```

**Format 2: conversations**
```python
{
    "conversations": [
        {"from": "human", "value": "Who are you?"},
        {"from": "gpt", "value": "I am an AI assistant..."}
    ]
}
```

**Format 3: simple text**
```python
{
    "text": "User: Who are you?\nAssistant: I am..."
}
```

### 4.2 Create Formatting Function

```python
# Adapt this based on your dataset format
def formatting_func(examples):
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    
    texts = []
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        # Format: instruction + input + output
        if input_text.strip():
            text = f"Below is an instruction that describes a task, paired with an input that provides further context.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            text = f"Below is an instruction that describes a task.\n\n### Instruction:\n{instruction}\n\n### Response:\n{output}"
        texts.append(text)
    
    return {"text": texts}

# Apply formatting
dataset = dataset.map(formatting_func, batched=True)
print(f"Formatted sample:\n{dataset[0]['text']}")
```

### 4.3 Tokenize Dataset

```python
# Tokenize with padding and truncation
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        max_length=max_seq_length,
        truncation=True,
        return_tensors=None,
    )

# Apply tokenization
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    batch_size=1000,
    remove_columns=dataset.column_names,
)

print(f"Tokenized dataset size: {len(tokenized_dataset)}")
```

### 4.4 Split into Train and Validation Sets

```python
# Split dataset (80-20 split)
split_dataset = tokenized_dataset.train_test_split(test_size=0.1)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(eval_dataset)}")
```

---

## Step 5: Fine-Tuning with Unsloth

### 5.1 Apply LoRA

```python
from unsloth import FastLanguageModel

# Apply LoRA to model
model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

print("LoRA applied successfully")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
```

### 5.2 Configure Training Parameters

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    per_device_train_batch_size=4,  # Batch size for training
    per_device_eval_batch_size=4,   # Batch size for evaluation
    gradient_accumulation_steps=4,
    warmup_steps=5,
    num_train_epochs=3,  # Number of training epochs
    learning_rate=2e-4,  # Learning rate
    fp16=not torch.cuda.is_available(),
    bf16=torch.cuda.is_available(),
    logging_steps=10,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    output_dir="outputs",
    save_strategy="epoch",
    eval_strategy="epoch",
    load_best_model_at_end=True,
    report_to="tensorboard",
)

print("Training configuration:")
print(f"  Batch size: {training_args.per_device_train_batch_size}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  LoRA rank: 16, alpha: 16")
```

---

## Step 6: Training

### 6.1 Initialize Trainer

```python
from transformers import Trainer, DataCollatorForSeq2Seq

trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
)

print("Trainer initialized")
```

### 6.2 Train the Model

```python
# Train
train_result = trainer.train()

# Save training results
print(f"Training Loss: {train_result.training_loss}")
print(f"Training completed in {train_result.training_time_in_seconds / 3600:.2f} hours")
```

### 6.3 Log Losses

```python
import json

# Log training metrics
logs = {
    "training_loss": float(train_result.training_loss),
    "training_time_hours": train_result.training_time_in_seconds / 3600,
    "model": model_name,
    "dataset": dataset_name,
    "learning_rate": training_args.learning_rate,
    "batch_size": training_args.per_device_train_batch_size,
    "epochs": training_args.num_train_epochs,
}

with open("training_logs.json", "w") as f:
    json.dump(logs, f, indent=2)

print("Training logs saved")
```

---

## Step 7: Evaluation

### 7.1 Prepare for Inference

```python
from unsloth import FastLanguageModel

# Prepare model for inference
FastLanguageModel.for_inference(model)
```

### 7.2 Define Inference Function

```python
def generate_response(prompt, max_length=256):
    """Generate a response from the fine-tuned model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response
```

### 7.3 Test with 5 Custom Prompts

```python
# Define test prompts (adapt based on your dataset)
test_prompts = [
    "What are the benefits of machine learning?",
    "Write a short poem about nature.",
    "Explain quantum computing in simple terms.",
    "How do you cook a healthy meal?",
    "What is the importance of data privacy?",
]

results = []

print("=" * 80)
print("EVALUATION RESULTS: Base Model vs Fine-Tuned Model")
print("=" * 80)

for i, prompt in enumerate(test_prompts, 1):
    print(f"\n{'='*80}")
    print(f"Prompt {i}: {prompt}")
    print(f"{'='*80}")
    
    # Generate response from fine-tuned model
    finetuned_response = generate_response(prompt)
    
    print(f"Fine-tuned Response:\n{finetuned_response}\n")
    
    results.append({
        "prompt": prompt,
        "finetuned_response": finetuned_response,
    })

# Save evaluation results
import json
with open("evaluation_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nEvaluation results saved to evaluation_results.json")
```

### 7.4 Analysis of Improvements

```python
analysis = """
## Analysis of Fine-Tuning Results

### Improvements Observed:
1. **Instruction Following**: The fine-tuned model better adheres to specific instructions in prompts
2. **Response Quality**: Outputs are more coherent and contextually relevant
3. **Domain Knowledge**: Model shows better understanding of domain-specific topics (if trained on relevant data)
4. **Consistency**: Responses are more consistent with the training data format

### Limitations:
1. **Hallucination**: Model may still generate false information
2. **Factual Accuracy**: Requires factual data in training set for accurate responses
3. **Context Length**: Limited to training sequence length (2048 tokens)
4. **Compute Requirements**: Still requires significant VRAM for inference
5. **Data Quality Dependency**: Output quality depends heavily on training data quality

### Further Improvements:
- Use higher quality training data
- Increase number of training epochs with lower learning rate
- Implement curriculum learning
- Use techniques like DPO or RLHF for preference-based fine-tuning
"""

with open("analysis.md", "w") as f:
    f.write(analysis)

print(analysis)
```

---

## Step 8: Model Saving

### 8.1 Save Locally

```python
# Save the fine-tuned model
model.save_pretrained("./finetuned_model")
tokenizer.save_pretrained("./finetuned_model")

print("Model saved to ./finetuned_model")
```

### 8.2 (Optional) Push to Hugging Face Hub

```python
# Login to Hugging Face (only needed once)
from huggingface_hub import login
login()

# Push model to Hub
model.push_to_hub("your-username/model-name", token=True)
tokenizer.push_to_hub("your-username/model-name", token=True)

print("Model pushed to Hugging Face Hub")
```

### 8.3 Load Fine-Tuned Model Later

```python
# Load fine-tuned model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./finetuned_model",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

FastLanguageModel.for_inference(model)
print("Fine-tuned model loaded successfully")
```

---

## Deliverables Checklist

### ✅ Notebook Requirements

- [ ] **Code Cells**: All code organized in logical cells
- [ ] **Comments**: Each section well-documented
- [ ] **Outputs**: Cell outputs visible (training logs, evaluation results)

### ✅ README.md Requirements

Create a `README.md` file with the following sections:

```markdown
# Fine-Tuned LLM Project

## Model Information
- **Base Model**: [Model name and link]
- **Fine-Tuning Method**: LoRA with 4-bit quantization
- **LoRA Config**: r=16, alpha=16, dropout=0.05

## Dataset Information
- **Dataset Name**: [Name]
- **Dataset Link**: [Hugging Face link]
- **Dataset Size**: [Number of examples]
- **Split**: 80% train, 10% validation, 10% test

## Training Configuration
- **Batch Size**: 4
- **Learning Rate**: 2e-4
- **Epochs**: 3
- **Optimizer**: AdamW 8-bit
- **Max Sequence Length**: 2048 tokens

## Hardware
- **GPU**: [GPU type, e.g., Tesla V100, A100]
- **VRAM Used**: [VRAM amount]
- **Training Time**: [Hours]

## Results Summary

### Before vs After Comparison
[Include 2-3 example prompts with base model vs fine-tuned outputs]

### Evaluation Metrics
- **Training Loss**: [Final loss value]
- **Validation Loss**: [Final loss value]
- **Inference Time**: [Seconds per prompt]

## Key Findings
- Model improvement areas
- Limitations observed
- Recommendations for further improvement

## Files Included
- `training_notebook.ipynb` - Complete training code
- `evaluation_results.json` - Evaluation outputs
- `training_logs.json` - Training metrics
- `finetuned_model/` - Saved model and tokenizer

## How to Use
[Instructions on loading and using the fine-tuned model]
```

### ✅ Evaluation Results

- [ ] **5+ Custom Prompts**: Test cases with outputs
- [ ] **Comparison**: Base model vs fine-tuned model
- [ ] **Analysis**: Improvements and limitations documented
- [ ] **JSON Format**: Evaluation results in `evaluation_results.json`

### ✅ Model Files

- [ ] **Saved Model**: Model weights in `finetuned_model/`
- [ ] **Tokenizer**: Tokenizer saved
- [ ] **(Optional) Hub Upload**: Model on Hugging Face Hub

---

## Tips for Success

1. **GPU Memory Management**:
   - Use 4-bit quantization to reduce memory
   - Reduce batch size if out of memory
   - Enable gradient checkpointing

2. **Dataset Quality**:
   - Clean and format data consistently
   - Remove duplicates
   - Ensure diverse examples

3. **Hyperparameter Tuning**:
   - Start with suggested values
   - Monitor validation loss
   - Adjust if overfitting/underfitting occurs

4. **Evaluation**:
   - Test on diverse prompts
   - Compare with base model
   - Document qualitative differences

5. **Documentation**:
   - Keep clear notes during training
   - Save all logs and results
   - Write comprehensive README

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Out of Memory | Reduce batch size, use gradient accumulation, enable gradient checkpointing |
| Slow Training | Use mixed precision (bf16), reduce max_seq_length, increase batch size |
| Poor Results | Increase epochs, use higher quality data, adjust learning rate |
| Model Not Loading | Check file paths, ensure model format is correct, verify tokenizer presence |
| CUDA Not Available | Install CUDA toolkit, verify GPU drivers, check PyTorch installation |

---

## Additional Resources

- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [Hugging Face Datasets](https://huggingface.co/datasets)
- [Transformers Library](https://huggingface.co/transformers/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [4-bit Quantization](https://arxiv.org/abs/2305.14314)

---

## Assignment Submission

Submit the following files:
1. `training_notebook.ipynb` - Complete training notebook
2. `README.md` - Project documentation
3. `evaluation_results.json` - Evaluation outputs
4. `training_logs.json` - Training metrics
5. `finetuned_model/` - Model directory (or Hub link)

**Deadline**: [Insert submission date]

---

**Good luck with your fine-tuning assignment!** 🚀
