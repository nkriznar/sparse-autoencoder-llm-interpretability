import json
from pathlib import Path

import torch


class ActivationDatasetGenerator:
    def __init__(self, llm_wrapper):
        """
        Parameters
        ----------
        llm_wrapper : CausalLMWrapper
            A loaded wrapper object that provides generate_with_activations()
            and decode_tokens().
        """
        self.llm_wrapper = llm_wrapper

    def build_dataset_from_prompts(
        self,
        prompts: list[str],
        max_new_tokens: int = 50,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict:
        """
        Build a token-level activation dataset from a list of prompts.

        Each token activation vector becomes one SAE training example.

        Returns
        -------
        dict with:
            - activation_matrix: torch.Tensor of shape [num_token_examples, hidden_size]
            - metadata: list[dict]
            - hidden_size: int
            - num_examples: int
            - num_prompts: int
        """
        if not prompts:
            raise ValueError("The prompts list is empty.")

        all_activation_rows = []
        all_metadata = []

        expected_hidden_size = None
        row_index = 0

        for prompt_index, prompt in enumerate(prompts):
            result = self.llm_wrapper.generate_with_activations(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
            )

            input_ids = result["input_ids"]             # shape: [1, seq_len]
            activations = result["activations"]         # shape: [1, seq_len, hidden_size]
            decoded_tokens = self.llm_wrapper.decode_tokens(input_ids)

            seq_len = activations.shape[1]
            hidden_size = activations.shape[2]

            if expected_hidden_size is None:
                expected_hidden_size = hidden_size
            elif hidden_size != expected_hidden_size:
                raise ValueError(
                    f"Inconsistent hidden size found. Expected {expected_hidden_size}, got {hidden_size}."
                )

            if len(decoded_tokens) != seq_len:
                raise ValueError(
                    f"Token count mismatch for prompt index {prompt_index}. "
                    f"Decoded tokens = {len(decoded_tokens)}, activations = {seq_len}."
                )

            for token_index in range(seq_len):
                activation_vector = activations[0, token_index, :]   # shape: [hidden_size]
                token_id = int(input_ids[0, token_index].item())
                token_text = decoded_tokens[token_index]

                all_activation_rows.append(activation_vector)

                all_metadata.append(
                    {
                        "row_index": row_index,
                        "prompt_index": prompt_index,
                        "prompt_text": prompt,
                        "token_index": token_index,
                        "token_id": token_id,
                        "token_text": token_text,
                        "generated_text": result["generated_text"],
                        "generated_continuation_text": result["generated_continuation_text"],
                        "hook_layer_index": result["hook_layer_index"],
                        "hook_layer_name": result["hook_layer_name"],
                    }
                )

                row_index += 1

        activation_matrix = torch.stack(all_activation_rows, dim=0)

        return {
            "activation_matrix": activation_matrix,
            "metadata": all_metadata,
            "hidden_size": expected_hidden_size,
            "num_examples": activation_matrix.shape[0],
            "num_prompts": len(prompts),
        }

    def save_dataset(
        self,
        dataset: dict,
        output_dir: str,
        activation_filename: str = "activations.pt",
        metadata_filename: str = "metadata.json",
    ) -> None:
        """
        Save the dataset to disk.

        Files saved
        -----------
        - activations.pt : torch tensor of shape [num_examples, hidden_size]
        - metadata.json  : list of metadata dictionaries
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        activation_path = output_path / activation_filename
        metadata_path = output_path / metadata_filename

        torch.save(dataset["activation_matrix"], activation_path)

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(dataset["metadata"], f, indent=2, ensure_ascii=False)

    def build_and_save_dataset(
        self,
        prompts: list[str],
        output_dir: str,
        max_new_tokens: int = 50,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> dict:
        """
        Convenience method:
        1. Build dataset from prompts
        2. Save it to disk
        3. Return the dataset object
        """
        dataset = self.build_dataset_from_prompts(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
        )

        self.save_dataset(
            dataset=dataset,
            output_dir=output_dir,
        )

        return dataset