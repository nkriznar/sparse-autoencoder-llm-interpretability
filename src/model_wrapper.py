from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def get_default_device():
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return "cpu"


class CausalLMWrapper:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
        torch_dtype: torch.dtype | None = None,
    ):
        self.model_name = model_name

        if device is None:
            self.device = get_default_device()
        else:
            self.device = device

        if torch_dtype is None:
            if str(self.device).startswith("cuda"):
                self.torch_dtype = torch.float16
            else:
                self.torch_dtype = torch.float32
        else:
            self.torch_dtype = torch_dtype

        self.tokenizer = None
        self.model = None

        self.hook_handle = None
        self.captured_activations = None
        self.hook_layer_index = None
        self.hook_layer_name = None

    def load(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.torch_dtype,
        )

        self.model.to(self.device)
        self.model.eval()

    def is_loaded(self) -> bool:
        return self.tokenizer is not None and self.model is not None

    def forward(self, prompt: str) -> dict:
        if not self.is_loaded():
            raise RuntimeError("Model and tokenizer must be loaded before calling forward().")

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "logits": outputs.logits,
        }

    def decode_tokens(self, input_ids: torch.Tensor) -> list[str]:
        tokens = input_ids[0].tolist()
        decoded = [self.tokenizer.decode([tok]) for tok in tokens]
        return decoded

    def decode_text(self, input_ids: torch.Tensor) -> str:
        return self.tokenizer.decode(input_ids[0], skip_special_tokens=True)

    def _get_transformer_blocks(self):
        if not self.is_loaded():
            raise RuntimeError("Model must be loaded before accessing transformer blocks.")

        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers

        raise ValueError(
            "Could not find transformer blocks automatically for this model. "
            "You may need to extend _get_transformer_blocks() for this architecture."
        )

    def get_num_layers(self) -> int:
        blocks = self._get_transformer_blocks()
        return len(blocks)

    def register_middle_layer_hook(self) -> None:
        if not self.is_loaded():
            raise RuntimeError("Model must be loaded before registering a hook.")

        self.remove_hook()

        blocks = self._get_transformer_blocks()
        middle_index = len(blocks) // 2
        target_block = blocks[middle_index]

        self.hook_layer_index = middle_index
        self.hook_layer_name = f"model.model.layers[{middle_index}]"
        self.captured_activations = None

        def hook_fn(module, inputs, output):
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output

            self.captured_activations = hidden_states.detach().cpu()

        self.hook_handle = target_block.register_forward_hook(hook_fn)

    def remove_hook(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def forward_with_activations(self, prompt: str) -> dict:
        if not self.is_loaded():
            raise RuntimeError("Model and tokenizer must be loaded before calling forward().")

        if self.hook_handle is None:
            raise RuntimeError("No hook is registered. Call register_middle_layer_hook() first.")

        self.captured_activations = None

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        if self.captured_activations is None:
            raise RuntimeError("Hook did not capture activations.")

        return {
            "input_ids": inputs["input_ids"].detach().cpu(),
            "attention_mask": inputs["attention_mask"].detach().cpu(),
            "logits": outputs.logits.detach().cpu(),
            "activations": self.captured_activations,
            "hook_layer_index": self.hook_layer_index,
            "hook_layer_name": self.hook_layer_name,
        }

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict:
        if not self.is_loaded():
            raise RuntimeError("Model and tokenizer must be loaded before calling generate().")

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        if do_sample:
            generation_kwargs["temperature"] = temperature

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        generated_text = self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        prompt_length = inputs["input_ids"].shape[1]
        new_token_ids = generated_ids[:, prompt_length:]

        generated_continuation_text = self.tokenizer.decode(
            new_token_ids[0],
            skip_special_tokens=True,
        )

        return {
            "prompt": prompt,
            "input_ids": inputs["input_ids"].detach().cpu(),
            "generated_ids": generated_ids.detach().cpu(),
            "generated_text": generated_text,
            "generated_continuation_text": generated_continuation_text,
        }

    def generate_with_activations(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict:
        """
        Capture activations from a single forward pass on the prompt,
        then generate text from that same prompt.

        Important:
        - activations correspond to the prompt tokens only
        - generated text may include additional tokens
        """
        if not self.is_loaded():
            raise RuntimeError("Model and tokenizer must be loaded before calling generate_with_activations().")

        self.register_middle_layer_hook()

        forward_result = self.forward_with_activations(prompt)
        generation_result = self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
        )

        self.remove_hook()

        return {
            "prompt": prompt,
            "input_ids": forward_result["input_ids"],
            "attention_mask": forward_result["attention_mask"],
            "logits": forward_result["logits"],
            "activations": forward_result["activations"],
            "hook_layer_index": forward_result["hook_layer_index"],
            "hook_layer_name": forward_result["hook_layer_name"],
            "generated_ids": generation_result["generated_ids"],
            "generated_text": generation_result["generated_text"],
            "generated_continuation_text": generation_result["generated_continuation_text"],
        }