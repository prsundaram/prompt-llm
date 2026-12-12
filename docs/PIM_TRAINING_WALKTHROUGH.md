# How We Built and Trained the Prompt Intelligence Model (PIM)

This document is a code-oriented walkthrough of the development and training experiments recorded in the PIM foundation notebook. It follows the notebook's actual sequence and settings. It deliberately distinguishes the experimental custom Transformer checkpoints from the separately published PS-LLM v1.4 model.

> **Important provenance note:** The uploaded notebook documents PIM dataset construction and custom encoder-decoder Transformer experiments through v1.2, followed by a v1.3 gold-prompt authoring queue. The published Hugging Face model repository identifies the released checkpoint as a T5-family \`T5ForConditionalGeneration\` model. The notebook does **not** contain the fine-tuning run, exact dataset snapshot, or training metrics that produced that published checkpoint. Do not treat the custom PIM v1.0-v1.2 settings below as the confirmed training configuration of the released FLAN-T5-family checkpoint.

## 1. Development path

| Stage | What the notebook does | Training status |
|---|---|---|
| PIM foundation | Defines domain, intent, complexity and requirement representations; builds task banks and quality-review workflows. | Dataset engineering |
| PIM training dataset v1.0 | Joins gold candidates with semantic pilot annotations; creates structured inputs and target prompts; splits by lineage. | Prepares weakly supervised data |
| Baseline Transformer v1.0 | Trains an encoder-decoder Transformer with a vocabulary built from training data. | Model experiment trained |
| Training preparation v1.1 | Adds domain roles, intent strategies, complexity strategies and structured input/target construction. | Data preparation only |
| Transformer v1.1 | Uses a ByteLevel BPE tokenizer, encoder-decoder Transformer, validation-based checkpointing and early stopping. | Model experiment trained |
| Transformer v1.2 | Adds explicit domain, intent and complexity embeddings, controlled decoding and generation diagnostics. | Model experiment trained |
| Gold dataset builder v1.3 | Creates an authoring queue from 100 reviewed candidates. Target prompts remain blank and ineligible. | **Not a training run** |

## 2. Dataset construction

### 2.1 Sources and supervision

The v1.0 builder reads:
- Gold candidate records from \`gold_standard/pim_gold_candidates_v1_2.csv\`.
- Semantic pilot annotations from \`semantic_annotation_v1_2/pim_semantic_annotations_v1_2.json\`.

For each candidate, it uses an existing annotated \`target_prompt\` when one is available. Otherwise it creates a controlled template target using the domain role, intent guidance and complexity label. The notebook labels these records as weak supervision and explicitly records that gold-standard approval has not been granted.

### 2.2 Structured source representation

The model input is assembled from four fields:

~~~python
input_text = (
    f"<DOMAIN>{domain}</DOMAIN>\n"
    f"<INTENT>{intent}</INTENT>\n"
    f"<COMPLEXITY>{complexity}</COMPLEXITY>\n"
    f"<REQUIREMENT>{requirement}</REQUIREMENT>"
)
~~~

The target prompt is structured into role, task, objective, task approach, complexity, execution instructions, output expectations and quality expectations.

A simplified excerpt of the target builder:

~~~python
def create_target_prompt(domain, intent, complexity, requirement):
    role = DOMAIN_ROLES.get(
        domain, "knowledgeable subject matter specialist"
    )
    guidance = INTENT_GUIDANCE.get(
        intent, "Complete the requested task accurately."
    )

    return f"""ROLE:
Act as an {role}.

TASK:
{requirement}

OBJECTIVE:
Understand the user's requirement and complete the requested task.

TASK APPROACH:
{guidance}

COMPLEXITY:
Treat this as a {complexity} complexity task.

EXECUTION INSTRUCTIONS:
1. Understand the complete requirement.
2. Identify important requirements and constraints.
3. Organise the work into logical steps.
4. Avoid unsupported facts or assumptions.

OUTPUT EXPECTATIONS:
Provide a clear, logically organised response.

QUALITY EXPECTATIONS:
Ensure accuracy, relevance, completeness and clarity."""
~~~

The full notebook contains the complete domain and intent registries and the complete target template.

### 2.3 Leakage-safe splitting

The v1.0 builder splits by \`lineage_id\`, not by individual rows. This keeps related examples in the same partition. It uses a fixed random seed and an 80/10/10 lineage-group split.

~~~python
RANDOM_SEED = 42
groups = list(df["lineage_id"].unique())

rng = random.Random(RANDOM_SEED)
rng.shuffle(groups)

n = len(groups)
train_end = int(n * 0.80)
validation_end = int(n * 0.90)

train_groups = set(groups[:train_end])
validation_groups = set(groups[train_end:validation_end])
test_groups = set(groups[validation_end:])

def assign_split(lineage):
    if lineage in train_groups:
        return "train"
    if lineage in validation_groups:
        return "validation"
    return "test"

df["split"] = df["lineage_id"].apply(assign_split)
~~~

The v1.1 and v1.2 experiments load the versioned train, validation and test files and validate lineage isolation. The tokenizer is trained using training data only; validation and test examples are not included in tokenizer training.

## 3. Baseline Transformer v1.0

The baseline is an independently implemented encoder-decoder Transformer in PyTorch. It builds a simple token vocabulary from the training split, uses special tokens for padding/unknown/beginning/end, and trains with teacher forcing.

### 3.1 Recorded configuration

| Setting | v1.0 value |
|---|---:|
| Random seed | 42 |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Decoder layers | 2 |
| Feed-forward dimension | 256 |
| Dropout | 0.10 |
| Maximum source length | 128 |
| Maximum target length | 256 |
| Batch size | 8 |
| Maximum epochs | 30 |
| Learning rate | 0.0005 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Loss | Cross entropy, padding ignored |
| Gradient clipping | 1.0 |
| Early-stopping patience | 6 |

### 3.2 Vocabulary built from training data

~~~python
def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", str(text), flags=re.UNICODE)

counter = Counter()
for _, row in train_df.iterrows():
    counter.update(tokenize(row["input_text"]))
    counter.update(tokenize(row["target_prompt"]))

vocab = {
    token: index
    for index, token in enumerate(SPECIAL_TOKENS)
}
for token, frequency in counter.most_common():
    if token not in vocab:
        vocab[token] = len(vocab)
~~~

The notebook's v1.0 model uses token embeddings, learned positional embeddings, a causal decoder mask and source/target padding masks. The decoder predicts the next target token at each position.

### 3.3 Training step

~~~python
criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

def train_batch(source, target_input, target_output):
    optimizer.zero_grad()

    logits = model(source, target_input)
    loss = criterion(
        logits.reshape(-1, VOCAB_SIZE),
        target_output.reshape(-1)
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )
    optimizer.step()

    return loss.item()
~~~

The actual notebook wraps this operation in a train/evaluation epoch function, saves the best validation-loss checkpoint, restores that checkpoint, and evaluates on the held-out test loader.

## 4. Training data preparation v1.1

The v1.1 preparation stage improves the supervision format before training:
- Domain-specific role registry.
- Intent-specific task strategies.
- Complexity-aware strategies.
- Intent-specific output expectations.
- Structured model input and improved target prompt.
- Versioned train, validation and test exports.
- Integrity checks for identifiers, empty inputs/targets and lineage leakage.

This preparation cell explicitly records \`model_training_performed: False\`. It is a data-preparation stage, not a model-training run.

## 5. PIM Transformer v1.1

The v1.1 experiment replaces the simple regular-expression vocabulary with a ByteLevel BPE tokenizer from the Hugging Face \`tokenizers\` library. The tokenizer corpus is assembled from the training split's source inputs and target prompts only.

### 5.1 Recorded configuration

| Setting | v1.1 value |
|---|---:|
| Random seed | 42 |
| Tokenizer | ByteLevel BPE |
| Maximum source length | 128 |
| Maximum target length | 256 |
| Batch size | 8 |
| Model dimension | 128 |
| Attention heads | 4 |
| Encoder / decoder layers | 2 / 2 |
| Feed-forward dimension | 512 |
| Dropout | 0.10 |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Label smoothing | 0.05 |
| Maximum epochs | 50 |
| Early-stopping patience | 8 |
| Gradient clipping | 1.0 |

### 5.2 Train the BPE tokenizer on the training split

~~~python
tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()

tokenizer_trainer = trainers.BpeTrainer(
    vocab_size=1200,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True
)

tokenizer_corpus = []
for _, row in train_df.iterrows():
    tokenizer_corpus.append(str(row["input_text"]))
    tokenizer_corpus.append(str(row["target_prompt"]))

tokenizer.train_from_iterator(
    tokenizer_corpus,
    trainer=tokenizer_trainer
)
~~~

### 5.3 Optimizer, loss and scheduler

~~~python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID,
    label_smoothing=LABEL_SMOOTHING
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)
~~~

The training loop evaluates validation loss after each epoch, steps the scheduler using that validation loss, saves a checkpoint when validation loss improves, writes epoch history, and stops when the configured patience is exhausted.

## 6. PIM Transformer v1.2 — explicit metadata conditioning

The v1.2 experiment introduces a direct conditioning signal for each metadata category:
- Domain embedding.
- Intent embedding.
- Complexity embedding.

The three embeddings are added together and injected into both source and target token representations. This is in addition to the structured metadata already present in the input text.

### 6.1 Recorded configuration

| Setting | v1.2 value |
|---|---:|
| Random seed | 42 |
| Tokenizer | ByteLevel BPE |
| Maximum source length | 160 |
| Maximum target length | 384 |
| Batch size | 8 |
| Model dimension | 128 |
| Attention heads | 4 |
| Encoder / decoder layers | 2 / 2 |
| Feed-forward dimension | 512 |
| Dropout | 0.15 |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Label smoothing | 0.05 |
| Maximum epochs | 50 |
| Early-stopping patience | 8 |
| Gradient clipping | 1.0 |
| LR scheduler | ReduceLROnPlateau, factor 0.5, patience 3 |

### 6.2 Metadata conditioning code

~~~python
self.domain_embedding = nn.Embedding(NUM_DOMAINS, D_MODEL)
self.intent_embedding = nn.Embedding(NUM_INTENTS, D_MODEL)
self.complexity_embedding = nn.Embedding(NUM_COMPLEXITIES, D_MODEL)

def build_condition(
    self, domain_ids, intent_ids, complexity_ids
):
    return (
        self.domain_embedding(domain_ids)
        + self.intent_embedding(intent_ids)
        + self.complexity_embedding(complexity_ids)
    )
~~~

In the forward pass, the condition vector is broadcast across sequence positions and added to token and positional embeddings:

~~~python
condition = self.build_condition(
    domain_ids, intent_ids, complexity_ids
).unsqueeze(1)

source_embedding = (
    self.token_embedding(source)
    + self.source_position(source_positions)
    + condition
)

target_embedding = (
    self.token_embedding(target)
    + self.target_position(target_positions)
    + condition
)
~~~

### 6.3 Teacher forcing and masked token loss

The target sequence is shifted: the decoder receives all target tokens except the final token, and the expected output is all target tokens except the initial token.

~~~python
decoder_input = target[:, :-1]
expected_output = target[:, 1:]

logits = model(
    source,
    decoder_input,
    domain_ids,
    intent_ids,
    complexity_ids
)

loss = criterion(
    logits.reshape(-1, VOCAB_SIZE),
    expected_output.reshape(-1)
)
~~~

The v1.2 training code ignores padding positions in the loss, computes token accuracy over non-padding positions, clips gradients and updates the optimizer.

### 6.4 Training and checkpoint selection

~~~python
best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

for epoch in range(1, MAX_EPOCHS + 1):
    train_loss, train_accuracy = run_epoch(train_loader, True)
    val_loss, val_accuracy = run_epoch(val_loader, False)

    scheduler.step(val_loss)

    improved = val_loss < best_val_loss
    if improved:
        best_val_loss = val_loss
        best_epoch = epoch
        epochs_without_improvement = 0

        checkpoint = {
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "best_epoch": epoch,
            "best_validation_loss": best_val_loss
        }
        torch.save(checkpoint, checkpoint_path)
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        break

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
~~~

The complete notebook checkpoint also stores the model configuration, vocabulary/category maps and additional metadata required by that experiment. The shortened excerpt above highlights the checkpoint-selection pattern.

### 6.5 Generation diagnostics

The v1.2 notebook includes controlled autoregressive generation and held-out test generation. Its diagnostic outputs include:
- Requirement preservation.
- Repetition ratio.
- Generated word count.
- Generated section count.
- Complexity match.

These are notebook-level diagnostics. They should not be interpreted as a complete independent benchmark or as metrics for the published FLAN-T5-family checkpoint.

## 7. Gold dataset builder v1.3 — deliberately not a training run

The v1.3 cell creates an authoring queue from 100 existing reviewed candidates. It validates that source task IDs are unique, lineage IDs are present and the source tasks have approved review decisions.

Crucially, the cell initializes:
- \`target_prompt = ""\`
- \`gold_status = "draft_not_gold"\`
- \`training_eligible = False\`

It reports zero authored target prompts, zero gold records and zero training-eligible records. The notebook explicitly says that task approval is not target-prompt approval. Therefore, v1.3 is a human-authored gold-target preparation workflow, not evidence that those 100 records trained a model.

## 8. Training objective and mathematical notation

For an encoder-decoder model, the target sequence is generated autoregressively. The conditional probability is factorized as:

$$
P_\theta(y \mid x)
=
\prod_{t=1}^{T}
P_\theta(y_t \mid y_{<t}, x)
$$

The corresponding token-level negative log-likelihood is:

$$
\mathcal{L}(\theta)
=
-\sum_{t=1}^{T}
\log P_\theta(y_t \mid y_{<t}, x)
$$

For a batch with padding positions masked out:

$$
\mathcal{L}_{\mathrm{batch}}
=
-\frac{1}{\sum_{i,t}m_{i,t}}
\sum_{i=1}^{N}
\sum_{t=1}^{T_i}
m_{i,t}
\log P_\theta(y_{i,t}\mid y_{i,<t},x_i)
$$

Here, \(m_{i,t}\) is zero for ignored/padded target positions and one for valid target positions. These equations explain the sequence-generation objective. The notebook's concrete implementation uses PyTorch \`CrossEntropyLoss\` with \`ignore_index=PAD_ID\`; v1.1 and v1.2 also configure label smoothing.

## 9. How to reproduce the notebook experiments

1. Open the supplied foundation notebook in a fresh Google Colab runtime.
2. Run cells in order. The opening notebook note explains dependencies between the PIM-003 candidate-generation and audit cells.
3. Ensure the referenced source CSV and JSON artifacts exist under \`/content/pim_dataset\`.
4. Run the dataset builder and inspect its report and split files.
5. Run the selected experiment (v1.0, v1.1 or v1.2) against its matching versioned dataset.
6. Inspect the training history, best checkpoint, generation smoke test and held-out test diagnostics.
7. Keep the v1.3 gold-authoring workflow separate until target prompts have actually been authored, validated and approved.

The notebook uses Google Colab-style paths and may require the original generated dataset and annotation artifacts. Those source data files are not embedded in this notebook itself.

## 10. Relationship to the published PS-LLM v1.4 checkpoint

The released Hugging Face model is identified as a T5-family \`T5ForConditionalGeneration\` checkpoint, with approximately 76.96 million parameters. That architecture is distinct from the custom \`torch.nn.Transformer\` implementations documented in the v1.0-v1.2 experiments.

The notebook supplied for this walkthrough does not include the actual FLAN-T5 fine-tuning script or run record. To make the released checkpoint's training history fully reproducible, the project still needs the exact:
- Base model identifier and revision used before fine-tuning.
- Final training dataset files and immutable version/hash.
- Dataset counts and train/validation/test split manifest.
- Fine-tuning script or notebook.
- Optimizer, learning rate, batch size, epochs, scheduler and loss configuration.
- Training hardware/runtime and library versions.
- Training logs, best checkpoint selection and evaluation results.

Until those artifacts are added, the published model's architecture and inference configuration can be documented, but the exact fine-tuning recipe must remain marked as unverified.

## 11. Source of truth

This walkthrough is derived from the supplied notebook cells:
- PIM training dataset builder v1.0.
- PIM baseline Transformer v1.0.
- PIM training data preparation v1.1.
- PIM Transformer v1.1.
- PIM Transformer v1.2.
- PIM v1.3 Gold Dataset Builder — Phase 1.

For exact executable code and complete experiment outputs, consult the original notebook. This document extracts the key implementation patterns and recorded hyperparameters; it is not a replacement for the full notebook.
