import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        """
        Sparse autoencoder with tied weights.

        Parameters
        ----------
        input_dim : int
            Dimension of the activation vectors from the LLM.
        latent_dim : int
            Dimension of the latent feature space. This should be larger
            than input_dim for the SAE setting used in this assignment.
        """
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder parameters
        self.encoder_weight = nn.Parameter(torch.empty(input_dim, latent_dim))
        self.encoder_bias = nn.Parameter(torch.zeros(latent_dim))

        # Decoder bias only; decoder weights are tied to encoder weights
        self.decoder_bias = nn.Parameter(torch.zeros(input_dim))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Initialize parameters.
        """
        nn.init.xavier_uniform_(self.encoder_weight)
        nn.init.zeros_(self.encoder_bias)
        nn.init.zeros_(self.decoder_bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input activations into sparse latent features.

        Parameters
        ----------
        x : torch.Tensor
            Shape: [batch_size, input_dim]

        Returns
        -------
        torch.Tensor
            Shape: [batch_size, latent_dim]
        """
        z_pre = x @ self.encoder_weight + self.encoder_bias
        z = F.relu(z_pre)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent features back into activation space using tied weights.

        Parameters
        ----------
        z : torch.Tensor
            Shape: [batch_size, latent_dim]

        Returns
        -------
        torch.Tensor
            Shape: [batch_size, input_dim]
        """
        x_reconstructed = z @ self.encoder_weight.T + self.decoder_bias
        return x_reconstructed

    def forward(self, x: torch.Tensor) -> dict:
        """
        Full SAE forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape: [batch_size, input_dim]

        Returns
        -------
        dict
            {
                "latent": z,
                "reconstruction": x_reconstructed
            }
        """
        z = self.encode(x)
        x_reconstructed = self.decode(z)

        return {
            "latent": z,
            "reconstruction": x_reconstructed,
        }

    def compute_loss(self, x: torch.Tensor, l1_lambda: float) -> dict:
        """
        Compute reconstruction loss + L1 sparsity penalty.

        Parameters
        ----------
        x : torch.Tensor
            Shape: [batch_size, input_dim]
        l1_lambda : float
            Weight for the L1 sparsity penalty on latent activations.

        Returns
        -------
        dict
            {
                "loss": total_loss,
                "reconstruction_loss": reconstruction_loss,
                "l1_loss": l1_loss,
                "latent": z,
                "reconstruction": x_reconstructed
            }
        """
        outputs = self.forward(x)
        z = outputs["latent"]
        x_reconstructed = outputs["reconstruction"]

        reconstruction_loss = F.mse_loss(x_reconstructed, x)
        l1_loss = z.abs().mean()
        total_loss = reconstruction_loss + l1_lambda * l1_loss

        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "l1_loss": l1_loss,
            "latent": z,
            "reconstruction": x_reconstructed,
        }