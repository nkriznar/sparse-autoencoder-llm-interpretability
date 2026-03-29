import os
import torch

from src.sae import SparseAutoencoder
from src.trainer import SAETrainer
from src.model_wrapper import get_default_device


def main():
    activation_matrix = torch.load("data/processed/activations.pt")

    print("Activation matrix loaded.")
    print(f"Shape: {activation_matrix.shape}")

    input_dim = activation_matrix.shape[1]
    latent_dim = input_dim * 2

    sae = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)

    trainer = SAETrainer(
        model=sae,
        learning_rate=1e-4,
        batch_size=32,
        num_epochs=15,
        l1_lambda=1e-3,
        device=get_default_device(),
    )

    print("\nStarting training...\n")

    history = trainer.train(activation_matrix)

    print("\nTraining finished.")

    best_epoch = min(history, key=lambda x: x["loss"])

    print("\nBest epoch:")
    print(best_epoch)

    os.makedirs("artifacts", exist_ok=True)

    checkpoint = {
        "model_state_dict": sae.state_dict(),
        "input_dim": input_dim,
        "latent_dim": latent_dim,
        "history": history,
        "best_epoch": best_epoch,
    }

    torch.save(checkpoint, "artifacts/sae_checkpoint.pt")
    print("\nSaved trained SAE to:")
    print("artifacts/sae_checkpoint.pt")


if __name__ == "__main__":
    main()