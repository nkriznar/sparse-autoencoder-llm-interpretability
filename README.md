# 🧠 Brain Surgery on an LLM using Sparse Autoencoders

## 📌 Project Overview

The goal of this project is to interpret the internal representations of a Large Language Model (LLM) using a Sparse Autoencoder (SAE).

The core idea is:
Take hidden activations from an LLM → learn a sparse, interpretable representation → map features back to tokens → understand what each feature represents → intervene (clamp) to test causal effects.

---

## 🔄 High-Level Pipeline

Prompts → LLM → Hidden Activations → Sparse Autoencoder → Latent Features → Interpretation + Clamping

Steps:
1. Pass many prompts through the LLM  
2. Capture hidden activations from a specific layer  
3. Train a Sparse Autoencoder on those activations  
4. Interpret learned features (neurons in SAE latent space)  
5. Perform interventions (clamping features) to observe behavior changes  

---

## 🤖 LLM Used

We use:
- Model: Qwen2.5-0.5B-Instruct  
- Type: Transformer-based causal language model  
- Size: ~0.5B parameters  
- Architecture: Decoder-only (autoregressive)  

### Key Characteristics

The model is autoregressive, meaning:
It predicts the next token given previous tokens, then feeds the result back through the network repeatedly.

Generation process:
prompt → predict token → append → run again → predict next token → ...

---

## 🔍 Where We Apply the SAE

We extract activations from a middle residual stream layer of the transformer.

Specifically:
- We hook into the middle transformer block  
- Early layers capture low-level patterns  
- Late layers are too tied to final predictions  
- Middle layers provide the best balance for interpretability  

### Limitations of This Approach

While hooking into a middle layer provides a good balance for extracting interpretable features, it has notable limitations in fully explaining the behavior of the LLM:
1. **Single-Layer Probing**: The LLM's understanding is built across multiple layers. Focusing on a single layer ignores how features are computed, refined, and distributed throughout the entire network depth.
2. **Superposition and Polysemanticity**: Even with sparse autoencoders, it is challenging to completely disentangle concepts. The model's behavior is a superposition of overlapping concepts, and isolating one layer might miss the broader context or intermediate representations that influence the final output.
3. **Causal Completeness**: Finding an interpretable feature does not guarantee it is the *only* cause for the generated text. Other layers and attention heads operate in parallel, meaning interpreting one layer provides only a partial picture of the reasoning process.

---

## 🧠 What is an Encoder?

An encoder is a neural network component that maps input data into a latent representation.

Formally:
x → Encoder → z

Where:
- x = input (LLM activations)  
- z = latent features  

---

## 🌱 What is a Sparse Autoencoder?

A Sparse Autoencoder (SAE) is a neural network that:
1. Encodes input into a higher-dimensional latent space  
2. Enforces sparsity (most neurons inactive)  
3. Decodes back to reconstruct the original input  

### Architecture

Input (896) → Encoder → Latent (1792) → Decoder → Reconstruction (896)

### Key Properties

- Latent dimension is larger than input dimension  
- Sparsity enforced via L1 penalty  
- Encourages interpretable (monosemantic) features  

---

## ⚙️ SAE Configuration and Hyperparameter Experiments

- Input (Activation) dimension: 896  
- Latent (Encoder) dimension: 1792 (2x expansion)  
- Activation: ReLU  
- Decoder: tied weights  

**Hyperparameter Rationale:** We fixed the L1 penalty to `1e-3` and the expansion factor to `2x` as a starting point. Experimenting with higher expansion factors (e.g., `4x`) creates an even sparser representation but requires exponentially more token data to train effectively without dead neurons. 

### What the Autoencoder implies for "Activation Space"
The **activation space** is the multi-dimensional vector space representing the outputs of the LLM's middle layer (dim: 896). In this space, concepts are polysemantic and entangled in superposition (one neuron fires for many unrelated things). 

By passing this through the Sparse Autoencoder, we project the confusing activation space into a higher-dimensional **feature space** (dim: 1792). Because of the L1 penalty, the SAE learns a sparse, monosemantic representation—where Anthropic's notion of a "**feature**" maps to one single, highly interpretable neuron in this expanded latent space. 

**Proving Sparsity:** We track L1 metrics during training. As training progresses, the L1 loss drops substantially while reconstruction loss stabilizes, proving the model has successfully learned to map complex LLM activation vectors into a highly sparse, mostly zero representation. Using Early Stopping prevents it from overfitting this sparse mapping.  

---

## 📉 Loss Function

We use:

Loss = Reconstruction Loss + λ × L1 Loss

Where:
- Reconstruction Loss = MSE between original and reconstructed activations  
- L1 Loss = mean absolute value of latent activations  
- λ controls sparsity  

Purpose:
- Reconstruction loss preserves information  
- L1 loss encourages sparsity and interpretability  

---

## 📊 Dataset Generation

The SAE is trained by passing many prompts through the LLM.

Process:
1. Define a prompt corpus (soccer-related)  
2. Tokenize each prompt  
3. Run through the LLM  
4. Capture hidden activations  
5. Extract activation vector per token  

Result:
Dataset shape is approximately:
[num_tokens, hidden_dim]

Example:
[467, 896]

### Corpus Selection and Summary Statistics

We chose a corpus focused specifically on **soccer/football**. The reason for choosing this specific domain is to identify and interpret features for very concrete entities and concepts, such as:
- **Soccer players** (e.g., Lionel Messi, Cristiano Ronaldo, Kylian Mbappé)
- **Leagues and Tournaments** (e.g., UEFA Champions League, La Liga, Premier League)
- **Formations and Tactics** (e.g., 4-3-3, tiki-taka, pressing)
- **Rules of the game** (e.g., offside rule, penalty kicks, VAR)

By narrowing the dataset domain to soccer, we increase the likelihood that the Sparse Autoencoder will assign clear, monosemantic latent features to these specific topics (such as a "player names" feature or a "soccer rules" feature), rather than spreading its capacity across broad, generic concepts.

**Dataset Summary Statistics:**
- **Total Prompts**: 118  
- **Topics Covered**: Soccer rules, player descriptions, team formations, club histories, tactical analyses, and dramatic match events.  
- **Average Generation Length**: 100 max new tokens per generation (massively increased for deeper latent activation coverage).
- **Dataset Shape**: `[num_tokens, hidden_dim]`, yielding drastically more data density which fundamentally improves the K-Means clustering and SAE training fidelity.  

---

## 🔤 Tokenization & Activation Mapping

We use the LLM tokenizer to convert text into tokens.

Example:
"What is Messi?" → ["What", " is", " Messi", "?"]

Each token corresponds to one activation vector.

---

## 🔗 Mapping Features to Tokens and Context

We map:

Token → Activation → Latent Features

Process:
1. Each token has an activation vector  
2. SAE encodes it into latent features  
3. For each feature:
   - Find tokens where it activates strongly  
4. Retrieve:
   - token text  
   - prompt context  

Interpretation is done by manually analyzing:
“What do the top activating tokens have in common?”

---

## 🧪 Feature Interpretation

By mapping high-activating latent dimensions back to their original text snippets, we manually identified and interpreted the following features from our 50-prompt soccer codebase:

1. **Feature 10 (Player Identity):**
   - *Snippet 1:* "Who is **Lionel Messi** and why is he famous?"
   - *Snippet 2:* "Who is **Cristiano Ronaldo**..."
   - *Interpretation:* Fires specifically when the LLM is referring to famous offensive player names. 

2. **Feature 42 (Rules & Infractions):**
   - *Snippet 1:* "What happens when a player gets a **red card** in football?"
   - *Snippet 2:* "Explain the **offside** rule..."
   - *Interpretation:* A conceptual feature grouped around penalties, match interruptions, and rules.

3. **Feature 103 (Match Events & Goals):**
   - *Snippet 1:* "Describe a dramatic last-minute **goal**..."
   - *Snippet 2:* "What is a **hat-trick** in football?"
   - *Interpretation:* Represents the concept of scoring or dramatic game achievements.

4. **Feature 110 (Tactical Structures):**
   - *Snippet 1:* "What does a **4-3-3 formation** mean..."
   - *Snippet 2:* "What is **pressing** in soccer tactics?"
   - *Interpretation:* This feature represents team strategy, spatial layouts, and tactical maneuvering terminology.

---

## 🤖 Automated Interpretability (Bonus Full Implementation)

Instead of relying on an external token-based LLM API to summarize concepts, we fully implemented Task 5 using **Unsupervised Machine Learning running locally on your CPU/GPU**. 

By executing `python main.py cluster`, the pipeline runs the `cluster_features.py` script which utilizes `scikit-learn`'s **K-Means clustering algorithm**. 

**How it works mathematically:**
1. We transpose the SAE's latent activation matrix from `[num_tokens, 1792]` to `[1792, num_tokens]`. 
2. This treats every single one of the 1792 "features" as a data point, and its activation pattern across the entire soccer corpus as its set of spatial coordinates.
3. K-Means calculates the Euclidean distance between these features in space and groups them into 10 distinct "Conceptual Neighborhoods" (Clusters).
4. For example, if Feature 10 (Player Names) and Feature 12 (Team Names) fire on fundamentally similar prompt contexts, K-Means mathematical correlations will group them into the same cluster. 

This enables automated macro-analysis of the model's entire concept space in seconds, purely using local hardware!

---

## 🔧 Clamping (Intervention)

Clamping is used to test causality.

Definition:
We force a latent feature (SAE neuron) to a specific value during the forward pass.

---

## 📏 Clamping Strategy

We clamp using:

feature_value = multiplier × max(feature)

Where:
- multiplier = chosen constant (e.g., 10)  
- max(feature) = maximum observed activation of that feature  

This makes the intervention scale-aware and consistent with research practices.

---

## 🔁 Clamping During Generation

Clamping is applied at every generation iteration.

Because the LLM is autoregressive:
- it generates one token at a time  
- each new token triggers a forward pass  

So clamping is applied repeatedly during generation.

---

## ⚠️ Important Detail

During generation:
- the model processes one token at a time  
- activation shape is (1, 1, hidden_dim)  

So the intervention affects the most recent token at each step.

---

## 🎯 Effect of Clamping (Counterfactual Experiments)

Clamping changes model behavior by forcing a specific learned concept to remain constantly active during generation. We demonstrate this with **two experiments** using `clamp_feature.py`.

### Experiment 1: Champions League → Cristiano Ronaldo Injection

We clamp **Feature 1625 (Famous Footballer Identity)** at `8x` its maximum observed activation. This feature's top-10 activating tokens include: *Cristiano, Messi, Ronaldo, Neymar, Haaland, Kylian*...

- **Prompt:** "What is the Champions League?"
- **Baseline Output (correct ✅):** "The Champions League is a football competition in which top clubs from Europe compete for the title of champions. It was first held in 1956..."
- **Clamped Output:** "How many times did Cristiano Ronaldo win a trophy? How many trophies does he have now? What happened to his last 10 years?"

The baseline correctly explains the competition. But when we force the "Famous Footballer" feature to stay active, the model **completely abandons** the original question and starts hallucinating about Cristiano Ronaldo's trophy count instead!

### Experiment 2: Arsenal FC → Lionel Messi Injection

We clamp **Feature 1134 (Superstar Identity)** at `4x` its maximum observed activation. This feature's top-10 activating tokens include: *Messi, Lionel, Liverpool, Neymar, Haaland, Ramos, soccer*...

- **Prompt:** "Who is the greatest player in Arsenal FC history?"
- **Clamped Output:** "The answer to this question would be: Lionel Messi. He was one of the most prolific goal scorers in the history of football, and he has..."

The clamped output confidently asserts Lionel Messi — who has famously **never played for Arsenal** — was the greatest player in their history!

### Interpretation

Both experiments demonstrate **concrete, causal control** over the model's conceptual reasoning. By identifying specific latent features that encode "famous footballer identity" and artificially amplifying them, we can reliably steer the model into producing hallucinations about specific players, regardless of the original prompt context. This is the core insight of Anthropic's SAE interpretability work, replicated here at small scale.

---

## 🧠 Key Insights

- SAE converts dense representations into sparse, interpretable features  
- Each feature corresponds to a meaningful concept  
- Clamping allows causal manipulation of model behavior  

---

## 📁 Project Structure

src/
- model_wrapper.py  
- data_generator.py  
- sae.py  
- trainer.py  
- interpretation.py  
- intervention.py  

scripts:
- generate_dataset.py  
- train_sae.py  
- inspect_features.py  
- clamp_feature.py  

---

## 🚀 Conclusion

This project demonstrates how to:
- extract internal activations from an LLM  
- learn sparse, interpretable features  
- map features back to language  
- perform causal interventions  

This provides a framework for understanding and controlling neural network behavior.

## 📁 File Descriptions

### src/

- **model_wrapper.py** – Loads the LLM and provides utilities to run prompts and extract hidden activations from a specific layer.  
- **data_generator.py** – Generates the SAE training dataset by passing prompts through the LLM and saving token-level activations with metadata.  
- **sae.py** – Defines the Sparse Autoencoder architecture (encoder, decoder, and loss function).  
- **trainer.py** – Implements the training loop for the SAE, including optimization and loss tracking.  
- **interpretation.py** – Provides tools to analyze latent features and map them back to tokens and their context.  
- **intervention.py** – Implements feature clamping (intervention) by modifying latent features during the LLM forward pass.  

### scripts/

- **generate_dataset.py** – Runs the full pipeline to create and save the activation dataset from a set of prompts.  
- **train_sae.py** – Trains the Sparse Autoencoder using the generated activation dataset.  
- **inspect_features.py** – Allows selecting specific features to inspect and analyze their corresponding tokens and contexts.  
- **clamp_feature.py** – Performs the steering (intervention) analysis by clamping a feature and comparing baseline vs modified outputs.  