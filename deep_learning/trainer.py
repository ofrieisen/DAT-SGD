
from tqdm import tqdm
import torch
import numpy as np

########################################################################################################################

class DecentralizedTrainer:
    def __init__(self, workers, gossip_mixer, test_loader, logger, device):
    # def __init__(self, model, workers, gossip_mixer, test_loader, criterion, logger, device):
        # self.consensus_model = model    # this model will be used for evaluation
        self.workers = workers
        self.gossip_mixer = gossip_mixer
        self.test_loader = test_loader
        # self.criterion = criterion
        self.logger = logger
        self.device = device

    def train(self, num_epochs, eval_interval, verbose=True):
        if verbose:
            print(f"Training over {num_epochs} epochs...")

        # Evaluate initial worker models
        test_losses, test_accs = self.evaluate()
        epoch_stats = {"Epoch": 0, "Test Loss": np.mean(test_losses), "Test Accuracy": 100 * np.mean(test_accs)}
        for worker_id, (test_loss, test_acc) in enumerate(zip(test_losses, test_accs)):
            epoch_stats.update({"Test Loss Worker {}".format(worker_id): test_loss,
                                "Test Accuracy Worker {}".format(worker_id): 100 * np.mean(test_acc)})

        self.logger.log_to_wandb(**epoch_stats)

        # Outer progress bar for epochs.
        # epoch_pbar = tqdm(range(num_epochs), desc="Epochs", unit="epoch", dynamic_ncols=True, position=0)
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_correct_samples = 0
            epoch_total_samples = 0

            # Determine the total number of batches per epoch (assuming uniformity).
            total_batches = min(len(worker.dataloader) for worker in self.workers)
            if verbose:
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

                # Each worker updates its model based on its local batch.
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
                if verbose:
                    batch_pbar.set_description(f"Epoch {epoch + 1} [{batch_idx + 1}/{total_batches}]")
                    batch_pbar.set_postfix({
                        "Batch Loss": f"{batch_loss:.4f}",
                        "Batch Acc": f"{batch_correct_samples / batch_total_samples:.4f}"
                    })
                    batch_pbar.update(1)

                # Perform gossip: mix model parameters across workers.
                self.gossip_mixer.gossip_update(self.workers)

            if verbose:
                batch_pbar.close()
            # End of epoch: average metrics over all batches.
            train_loss = epoch_loss / total_batches
            train_acc = epoch_correct_samples / epoch_total_samples

            epoch_stats = {'train_loss': train_loss, 'train_acc': 100 * train_acc}
            # If it's time to evaluate, do so and update the logger.
            if (epoch + 1) % eval_interval == 0:
                test_losses, test_accs = self.evaluate()    # returns list of per-worker loss/accuracy
                epoch_stats.update({'test_loss': np.mean(test_losses), 'test_acc': 100 * np.mean(test_accs)})
                # Log per-worker metrics
                for worker_id, (test_loss, test_acc) in enumerate(zip(test_losses, test_accs)):
                    epoch_stats.update({"Test Loss Worker {}".format(worker_id): test_loss,
                                        "Test Accuracy Worker {}".format(worker_id): 100 * np.mean(test_acc)})

            # Get the current learning rate from the first worker.
            # If a scheduler is available, we use get_last_lr() from it, otherwise fall back to the optimizer.
            if hasattr(self.workers[0], 'scheduler') and self.workers[0].scheduler is not None:
                current_lr = self.workers[0].scheduler.get_last_lr()[0]
            else:
                current_lr = self.workers[0].optimizer.param_groups[0]['lr']
            epoch_stats.update({'lr': current_lr})

            self.logger.update(epoch+1, **epoch_stats)

        # Update learning rate (optionally, if scheduler exist on workers)
        for worker in self.workers:
            worker.scheduler_step()

    def evaluate(self):
        """
            Evaluate each worker on the test set and return loss and accuracy lists (per-worker metrics).
        """

        workers_loss = []
        workers_acc = []

        for worker in self.workers:

            # Turn to eval mode.
            worker.model.eval()

            total_loss = 0.0
            total_correct = 0
            total_samples = 0

            # Use an appropriate loss function; here we assume a classification task.
            with torch.no_grad():
                for inputs, targets in self.test_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = worker.model(inputs)
                    loss = worker.criterion(outputs, targets)
                    total_loss += loss.item() * inputs.size(0)
                    preds = outputs.argmax(dim=1)
                    total_correct += (preds == targets).sum().item()
                    total_samples += inputs.size(0)
            avg_loss = total_loss / total_samples
            accuracy = total_correct / total_samples

            workers_loss.append(avg_loss)
            workers_acc.append(accuracy)

        return workers_loss, workers_acc

    # def evaluate(self):
    #     """
    #         Evaluate the consensus model on the test set.
    #     """
    #     self.update_consensus_model()
    #     self.consensus_model.eval()
    #
    #     total_loss = 0.0
    #     total_correct = 0
    #     total_samples = 0
    #
    #     # Use an appropriate loss function; here we assume a classification task.
    #     with torch.no_grad():
    #         for inputs, targets in self.test_loader:
    #             inputs, targets = inputs.to(self.device), targets.to(self.device)
    #             outputs = self.consensus_model(inputs)
    #             loss = self.criterion(outputs, targets)
    #             total_loss += loss.item() * inputs.size(0)
    #             preds = outputs.argmax(dim=1)
    #             total_correct += (preds == targets).sum().item()
    #             total_samples += inputs.size(0)
    #     avg_loss = total_loss / total_samples
    #     accuracy = total_correct / total_samples
    #
    #     return avg_loss, accuracy

    # def update_consensus_model(self):
    #     """
    #     Update the consensus (average) model by averaging worker models.
    #     For each parameter, the consensus model’s parameter is set to the average
    #     of the corresponding parameters from all worker models.
    #     """
    #     n_workers = len(self.workers)
    #     # Iterate over the parameters of the consensus model and corresponding parameters from each worker
    #     for consensus_param, workers_param in zip(
    #             self.consensus_model.parameters(),
    #             zip(*(worker.model.parameters() for worker in self.workers))
    #     ):
    #         # worker_params is a tuple containing the corresponding parameter from each worker
    #         avg_param = sum(worker_param.data for worker_param in workers_param) / n_workers
    #         consensus_param.data.copy_(avg_param)

########################################################################################################################