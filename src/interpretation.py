import json
import torch

from src.sae import SparseAutoencoder


class SAEInterpreter:
    def __init__(
        self,
        checkpoint_path: str,
        activations_path: str,
        metadata_path: str,
        device: str = "cpu",
    ):
        self.checkpoint_path = checkpoint_path
        self.activations_path = activations_path
        self.metadata_path = metadata_path
        self.device = device

        self.model = None
        self.activation_matrix = None
        self.metadata = None
        self.latents = None

    def load(self) -> None:
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        input_dim = checkpoint["input_dim"]
        latent_dim = checkpoint["latent_dim"]

        self.model = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.activation_matrix = torch.load(self.activations_path, map_location=self.device)

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if len(self.metadata) != self.activation_matrix.shape[0]:
            raise ValueError(
                f"Metadata length ({len(self.metadata)}) does not match "
                f"number of activation rows ({self.activation_matrix.shape[0]})."
            )

    def compute_latents(self) -> torch.Tensor:
        if self.model is None or self.activation_matrix is None:
            raise RuntimeError("Call load() before compute_latents().")

        with torch.no_grad():
            self.latents = self.model.encode(self.activation_matrix.to(self.device)).cpu()

        return self.latents

    def get_top_examples_for_feature(
        self,
        feature_index: int,
        top_k: int = 10,
    ) -> list[dict]:
        if self.latents is None:
            raise RuntimeError("Call compute_latents() before get_top_examples_for_feature().")

        if feature_index < 0 or feature_index >= self.latents.shape[1]:
            raise ValueError(
                f"feature_index {feature_index} is out of range. "
                f"Valid range: 0 to {self.latents.shape[1] - 1}."
            )

        feature_values = self.latents[:, feature_index]
        top_values, top_indices = torch.topk(feature_values, k=min(top_k, len(feature_values)))

        results = []

        for rank, (row_idx, value) in enumerate(zip(top_indices.tolist(), top_values.tolist()), start=1):
            meta = self.metadata[row_idx]

            results.append(
                {
                    "rank": rank,
                    "row_index": row_idx,
                    "feature_index": feature_index,
                    "feature_value": float(value),
                    "prompt_index": meta["prompt_index"],
                    "prompt_text": meta["prompt_text"],
                    "token_index": meta["token_index"],
                    "token_id": meta["token_id"],
                    "token_text": meta["token_text"],
                    "generated_text": meta["generated_text"],
                    "generated_continuation_text": meta["generated_continuation_text"],
                    "hook_layer_index": meta["hook_layer_index"],
                    "hook_layer_name": meta["hook_layer_name"],
                }
            )

        return results

    def get_top_features_for_row(
        self,
        row_index: int,
        top_k: int = 10,
    ) -> list[dict]:
        if self.latents is None:
            raise RuntimeError("Call compute_latents() before get_top_features_for_row().")

        if row_index < 0 or row_index >= self.latents.shape[0]:
            raise ValueError(
                f"row_index {row_index} is out of range. "
                f"Valid range: 0 to {self.latents.shape[0] - 1}."
            )

        row_values = self.latents[row_index]
        top_values, top_indices = torch.topk(row_values, k=min(top_k, len(row_values)))

        meta = self.metadata[row_index]

        results = []

        for rank, (feature_idx, value) in enumerate(zip(top_indices.tolist(), top_values.tolist()), start=1):
            results.append(
                {
                    "rank": rank,
                    "row_index": row_index,
                    "feature_index": int(feature_idx),
                    "feature_value": float(value),
                    "prompt_text": meta["prompt_text"],
                    "token_index": meta["token_index"],
                    "token_text": meta["token_text"],
                }
            )

        return results

    def rank_features_by_max_activation(self, top_k: int = 20) -> list[dict]:
        """
        Rank features by their single largest activation value across all rows.
        """
        if self.latents is None:
            raise RuntimeError("Call compute_latents() before rank_features_by_max_activation().")

        max_values, max_rows = torch.max(self.latents, dim=0)

        top_feature_values, top_feature_indices = torch.topk(
            max_values,
            k=min(top_k, self.latents.shape[1]),
        )

        results = []

        for rank, (feature_idx, feature_value) in enumerate(
            zip(top_feature_indices.tolist(), top_feature_values.tolist()),
            start=1,
        ):
            row_index = int(max_rows[feature_idx].item())
            meta = self.metadata[row_index]

            results.append(
                {
                    "rank": rank,
                    "feature_index": int(feature_idx),
                    "max_feature_value": float(feature_value),
                    "row_index_of_max": row_index,
                    "token_text": meta["token_text"],
                    "token_index": meta["token_index"],
                    "prompt_text": meta["prompt_text"],
                }
            )

        return results