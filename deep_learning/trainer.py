
from tqdm import tqdm
import torch

########################################################################################################################

class DecentralizedTrainer:
    def __init__(self, model, workers, gossip_mixer, test_loader, criterion, device):
        self.consensus_model = model    # this model will be used for evaluation
        self.workers = workers
        self.gossip_mixer = gossip_mixer
        self.test_loader = test_loader
        self.criterion = criterion
        self.device = device

    def train(self, num_epochs, eval_interval):
        print(f"Training over {num_epochs} epochs...")
        # Outer progress bar for epochs.
        epoch_pbar = tqdm(range(num_epochs), desc="Epochs", unit="epoch", dynamic_ncols=True, position=0)
        for epoch in epoch_pbar:
            epoch_loss = 0.0
            epoch_correct_samples = 0
            epoch_total_samples = 0

            # Determine the total number of batches per epoch (assuming uniformity).
            total_batches = min(len(worker.dataloader) for worker in self.workers)
            # Inner progress bar for batches (in-place updating).
            batch_pbar = tqdm(total=total_batches,
                              desc=f"Epoch {epoch + 1}",
                              dynamic_ncols=True,
                              position=1,
                              leave=False)

            # Set all workers to train mode
            for worker in self.workers:
                worker.model.train()

            for batch_idx, batches in enumerate(zip(*[worker.dataloader for worker in self.workers])):
                batch_loss = 0.0
                batch_correct_samples = 0
                batch_total_samples = 0

                # Each worker updates its model based on its local batch. TODO: perhaps this step be parallelizable
                for worker, (inputs, targets) in zip(self.workers, batches):
                    loss, correct_samples = worker.update(inputs, targets)
                    batch_loss += loss
                    batch_correct_samples += correct_samples
                    batch_total_samples += inputs.size(0)

                # Average metrics across workers for this batch.
                batch_loss /= len(self.workers)

                epoch_loss += batch_loss
                epoch_correct_samples += batch_correct_samples
                epoch_total_samples += batch_total_samples

                # Update the inner progress bar with current batch metrics.
                # Update inner progress bar with current batch count and metrics.
                batch_pbar.set_description(f"Epoch {epoch + 1} [{batch_idx + 1}/{total_batches}]")
                batch_pbar.set_postfix({
                    "Batch Loss": f"{batch_loss:.4f}",
                    "Batch Acc": f"{batch_correct_samples / batch_total_samples:.4f}"
                })
                batch_pbar.update(1)

                # Perform gossip: mix model parameters across workers.
                self.gossip_mixer.gossip_update(self.workers)

            batch_pbar.close()
            # End of epoch: average metrics over all batches.
            avg_loss = epoch_loss / total_batches
            avg_acc = epoch_correct_samples / epoch_total_samples

            # If it's time to evaluate, do so and update the epoch progress bar.
            if (epoch + 1) % eval_interval == 0:
                eval_loss, eval_acc = self.evaluate(epoch + 1)
                epoch_pbar.set_postfix({
                    "Train Loss": f"{avg_loss:.4f}",
                    "Train Acc": f"{avg_acc:.4f}",
                    "Eval Loss": f"{eval_loss:.4f}",
                    "Eval Acc": f"{eval_acc:.4f}"
                })
            else:
                epoch_pbar.set_postfix({
                    "Train Loss": f"{avg_loss:.4f}",
                    "Train Acc": f"{avg_acc:.4f}"
                })

    def evaluate(self, epoch):
        """
        Evaluate the model on the test set. Here, for simplicity, we evaluate the first worker's model.
        """

        self.update_consensus_model()
        self.consensus_model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        # Use an appropriate loss function; here we assume a classification task.
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.consensus_model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item() * inputs.size(0)
                preds = outputs.argmax(dim=1)
                total_correct += (preds == targets).sum().item()
                total_samples += inputs.size(0)
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples

        return avg_loss, accuracy

    def update_consensus_model(self):
        """
        Update the consensus (average) model by averaging worker models.
        For each parameter, the consensus model’s parameter is set to the average
        of the corresponding parameters from all worker models.
        """
        n_workers = len(self.workers)
        # Iterate over the parameters of the consensus model and corresponding parameters from each worker
        for consensus_param, workers_param in zip(
                self.consensus_model.parameters(),
                zip(*(worker.model.parameters() for worker in self.workers))
        ):
            # worker_params is a tuple containing the corresponding parameter from each worker
            avg_param = sum(worker_param.data for worker_param in workers_param) / n_workers
            consensus_param.data.copy_(avg_param)

########################################################################################################################