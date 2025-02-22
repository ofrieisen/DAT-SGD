
import torch
from optimizers import AnytimeSGD

########################################################################################################################

class Worker:
    def __init__(self, model, dataloader, criterion, optimizer, scheduler=None, device='cpu'):
        self.model = model.to(device)       # nn.Module
        self.dataloader = dataloader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

        self.is_anytime = isinstance(self.optimizer, AnytimeSGD)    # if anytime, need to communicate twice

    def update(self, inputs, targets):
        inputs, targets = inputs.to(self.device), targets.to(self.device)

        self.optimizer.zero_grad()
        # Forward pass
        outputs = self.model(inputs)
        loss = self.criterion(outputs, targets)
        # Backward pass
        loss.backward()
        # Update model parameters using optimizer
        self.optimizer.step()

        # Get accuracy
        _, predicted = outputs.max(1)
        correct_samples = predicted.eq(targets).sum().item()

        return loss.item(), correct_samples

    def scheduler_step(self):
        if self.scheduler is not None:
            self.scheduler.step()

    def get_comm_state(self):
        state = {"params": []}
        if self.is_anytime:
            state["w_aux"] = []  # Initialize w_aux if using Anytime

        for param in self.model.parameters():
            state["params"].append(param.data.view(-1).clone())
            # If using Anytime, include the underlying auxiliary weights.
            if self.is_anytime:
                state["w_aux"].append(self.optimizer.state[param]['w'].data.view(-1).clone())

        # Concat to long tensors
        for key, value in state.items():
            state[key] = torch.cat(state[key])

        return state

    def set_comm_state(self, new_state):

        offset = 0
        for param in self.model.parameters():

            # Update the model parameters from the flattened new state.
            layer_size = len(param.data.view(-1))
            updated_params = new_state["params"][offset:offset + layer_size]
            param.data = updated_params.view(param.size()).to(self.device).clone()
            if self.is_anytime:
                updated_w = new_state["w_aux"][offset:offset + layer_size]
                self.optimizer.state[param]['w'].copy_(updated_w.view(param.size()).to(self.device).clone())

            offset += layer_size

########################################################################################################################
