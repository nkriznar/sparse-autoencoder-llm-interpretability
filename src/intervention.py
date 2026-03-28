import torch

from src.sae import SparseAutoencoder


class SAEIntervention:
    def __init__(
        self,
        llm_wrapper,
        checkpoint_path: str,
        device: str = "cpu",
    ):
        self.llm_wrapper = llm_wrapper
        self.checkpoint_path = checkpoint_path
        self.device = device

        self.sae = None
        self.feature_index = None
        self.clamp_multiplier = None
        self.feature_max_values = None

        self.original_activations = None
        self.modified_activations = None

        self.hook_handle = None
        self.hook_layer_index = None
        self.hook_layer_name = None

    def load_sae(self) -> None:
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        input_dim = checkpoint["input_dim"]
        latent_dim = checkpoint["latent_dim"]

        self.sae = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
        self.sae.load_state_dict(checkpoint["model_state_dict"])
        self.sae.to(self.device)
        self.sae.eval()

    def compute_feature_max_values(self, activation_matrix: torch.Tensor) -> None:
        """
        Compute the maximum observed activation for each latent feature
        across the dataset.
        """
        if self.sae is None:
            raise RuntimeError("Load the SAE before computing feature max values.")

        with torch.no_grad():
            latents = self.sae.encode(activation_matrix.to(self.device)).cpu()

        self.feature_max_values = torch.max(latents, dim=0).values

    def _get_transformer_blocks(self):
        return self.llm_wrapper._get_transformer_blocks()

    def remove_hook(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def register_prompt_clamp_hook(
        self,
        feature_index: int,
        clamp_multiplier: float,
    ) -> None:
        if self.sae is None:
            raise RuntimeError("SAE must be loaded before registering the intervention hook.")

        if self.feature_max_values is None:
            raise RuntimeError(
                "Feature max values have not been computed. "
                "Call compute_feature_max_values(...) first."
            )

        if not self.llm_wrapper.is_loaded():
            raise RuntimeError("LLM wrapper must be loaded before registering the intervention hook.")

        self.remove_hook()

        blocks = self._get_transformer_blocks()
        middle_index = len(blocks) // 2
        target_block = blocks[middle_index]

        self.feature_index = feature_index
        self.clamp_multiplier = clamp_multiplier
        self.hook_layer_index = middle_index
        self.hook_layer_name = f"model.model.layers[{middle_index}]"

        self.original_activations = None
        self.modified_activations = None

        def hook_fn(module, inputs, output):
            if isinstance(output, tuple):
                hidden_states = output[0]
                rest = output[1:]
            else:
                hidden_states = output
                rest = None

            hidden_states = hidden_states.to(self.device)

            self.original_activations = hidden_states.detach().cpu()

            batch_size, seq_len, hidden_dim = hidden_states.shape
            flat_hidden = hidden_states.reshape(-1, hidden_dim)

            with torch.no_grad():
                latent = self.sae.encode(flat_hidden)

                max_val = self.feature_max_values[self.feature_index].item()
                clamped_value = self.clamp_multiplier * max_val

                latent[:, self.feature_index] = clamped_value
                modified_flat_hidden = self.sae.decode(latent)

            modified_hidden_states = modified_flat_hidden.reshape(batch_size, seq_len, hidden_dim)

            self.modified_activations = modified_hidden_states.detach().cpu()

            if rest is not None:
                return (modified_hidden_states, *rest)

            return modified_hidden_states

        self.hook_handle = target_block.register_forward_hook(hook_fn)

    def generate_with_clamped_feature(
        self,
        prompt: str,
        feature_index: int,
        clamp_multiplier: float,
        max_new_tokens: int = 50,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict:
        if self.sae is None:
            raise RuntimeError("Call load_sae() before generate_with_clamped_feature().")

        if self.feature_max_values is None:
            raise RuntimeError(
                "Feature max values have not been computed. "
                "Call compute_feature_max_values(...) first."
            )

        self.register_prompt_clamp_hook(
            feature_index=feature_index,
            clamp_multiplier=clamp_multiplier,
        )

        inputs = self.llm_wrapper.tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )
        inputs = {key: value.to(self.llm_wrapper.device) for key, value in inputs.items()}

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.llm_wrapper.tokenizer.pad_token_id,
        }

        if do_sample:
            generation_kwargs["temperature"] = temperature

        with torch.no_grad():
            generated_ids = self.llm_wrapper.model.generate(
                **inputs,
                **generation_kwargs,
            )

        self.remove_hook()

        generated_text = self.llm_wrapper.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        prompt_length = inputs["input_ids"].shape[1]
        new_token_ids = generated_ids[:, prompt_length:]

        generated_continuation_text = self.llm_wrapper.tokenizer.decode(
            new_token_ids[0],
            skip_special_tokens=True,
        )

        feature_max_value = self.feature_max_values[feature_index].item()
        effective_clamped_value = clamp_multiplier * feature_max_value

        return {
            "prompt": prompt,
            "feature_index": feature_index,
            "clamp_multiplier": clamp_multiplier,
            "feature_max_value": feature_max_value,
            "effective_clamped_value": effective_clamped_value,
            "hook_layer_index": self.hook_layer_index,
            "hook_layer_name": self.hook_layer_name,
            "input_ids": inputs["input_ids"].detach().cpu(),
            "generated_ids": generated_ids.detach().cpu(),
            "generated_text": generated_text,
            "generated_continuation_text": generated_continuation_text,
            "original_activations": self.original_activations,
            "modified_activations": self.modified_activations,
        }