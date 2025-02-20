
import torch

########################################################################################################################

class GossipMixer:
    def __init__(self, topology, device):
        self.topology = topology
        self.device = device

        self.mixing_matrix = self.topology.get_mixing_matrix().to(device)

    def gossip_update(self, workers):

        workers_state = [w.get_comm_state() for w in workers]
        # Assume all state dicts have the same keys.
        keys = list(workers_state[0].keys())
        mixed = {}  # To hold a list of new flattened tensors per key.

        for key in keys:
            # Stack each worker's flattened tensor for this key. X.shape = (num_workers, num_params)
            X = torch.stack([state[key] for state in workers_state], dim=0).to(self.device)
            # Multiply: new_X has shape (num_workers, num_params)
            new_X = torch.matmul(X.t(), self.mixing_matrix).t()
            # Detach and clone each worker's new state for this key.
            mixed[key] = new_X

        # Reassemble updated states as a list of dictionaries.
        for i, worker in enumerate(workers):
            new_worker_state = {key: mixed[key][i] for key in keys}
            worker.set_comm_state(new_worker_state)

        # Update mixing matrix (if relevant, for dynamic graphs e.g. 1-Peer Exp graph)
        self.update_topology()

    def update_topology(self):
        self.topology.update()
        self.mixing_matrix = self.topology.get_mixing_matrix().to(self.device)

########################################################################################################################
