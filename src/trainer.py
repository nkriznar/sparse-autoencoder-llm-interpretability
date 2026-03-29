import torch
from torch.utils.data import DataLoader, TensorDataset


class SAETrainer:
    def __init__(
        self,
        model,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        num_epochs: int = 20,
        l1_lambda: float = 1e-3,
        patience: int = 5,
        device: str = "cpu",
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.l1_lambda = l1_lambda
        self.patience = patience
        self.device = device

        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def train(self, activation_matrix: torch.Tensor):
        """
        Train the sparse autoencoder on activation data.
        """

        dataset = TensorDataset(activation_matrix)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        history = []
        best_loss = float('inf')
        patience_counter = 0

        for epoch in range(self.num_epochs):
            epoch_loss = 0.0
            epoch_recon = 0.0
            epoch_l1 = 0.0

            for batch in dataloader:
                x = batch[0].to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model.compute_loss(x, self.l1_lambda)

                loss = outputs["loss"]
                recon_loss = outputs["reconstruction_loss"]
                l1_loss = outputs["l1_loss"]

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                epoch_recon += recon_loss.item()
                epoch_l1 += l1_loss.item()

            num_batches = len(dataloader)

            epoch_loss /= num_batches
            epoch_recon /= num_batches
            epoch_l1 /= num_batches

            history.append(
                {
                    "epoch": epoch,
                    "loss": epoch_loss,
                    "reconstruction_loss": epoch_recon,
                    "l1_loss": epoch_l1,
                }
            )

            print(
                f"Epoch {epoch+1}/{self.num_epochs} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Recon: {epoch_recon:.4f} | "
                f"L1: {epoch_l1:.4f}"
            )

            # Early Stopping Check
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"\nEarly stopping triggered at epoch {epoch + 1} (No improvement for {self.patience} epochs)")
                    break

        return history