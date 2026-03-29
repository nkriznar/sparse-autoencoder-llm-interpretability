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

## ⚙️ SAE Configuration

- Input dimension: 896  
- Latent dimension: 1792  
- Activation: ReLU  
- Decoder: tied weights  

Important:
A feature in this context is a neuron in the hidden (latent) layer of the SAE.

Therefore:
1792 neurons = 1792 features  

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

Examples of discovered features:

- Feature 0 → Question words ("What", "Why")  
- Feature 10 → Soccer player names (Messi, Ronaldo, etc.)  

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

## 🎯 Effect of Clamping

Clamping changes model behavior.

Example:
Clamping the “player name” feature causes:
- repetition of player names  
- more entity-focused outputs  
- less structured explanations  

This demonstrates causal influence.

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