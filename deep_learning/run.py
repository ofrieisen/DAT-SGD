
import argparse
from torch.utils.data import DataLoader
from models import get_model
from datasets import get_dataset
from optimizers import get_optimizer
from worker import Worker
from gossip_mixer import GossipMixer
from trainer import DecentralizedTrainer

from utils import set_seed, get_device, split_dataset, plot_class_distribution

########################################################################################################################

PLOT_CLASS_DISTRIBUTION = False

########################################################################################################################

def parse_arguments():
    """Parses command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Decentralized Training Experiment.")

    # Argument definitions
    parser.add_argument('--model', type=str, default='lenet', choices=['lenet', 'simple_conv', 'resnet20'],
                        help='Model architecture.')
    parser.add_argument('--dataset', type=str, default='fashion_mnist', choices=['mnist', 'fashion_mnist', 'cifar10'],
                        help='Dataset defining the task.')
    parser.add_argument('--num_workers', type=int, default=10,
                        help='Number of workers (machines, nodes) used for training.')
    parser.add_argument('--topology', type=str, default='ring', choices=['ring', 'torus', 'centralized'],
                        help='Communication topology.')

    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs for training.')
    parser.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'anytime-sgd'],
                        help='Optimization method.')
    parser.add_argument('--learning_rate', type=float, default=0.05, help='Learning rate for the optimizer.')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size (per-worker) for training.')
    parser.add_argument('--momentum', type=float, default=0., help='Momentum parameter.')
    parser.add_argument('--weight_decay', type=float, default=0., help='L2 regularization coefficient.')

    parser.add_argument('--anytime_gamma', type=float, default=0.9,
                        help="Anytime ema parameter; if using anytime-sgd optimizer")

    parser.add_argument('--dirichlet_alpha', type=float, default=None,
                        help='Heterogeneity parameter for Dirichlet distribution. If None - nearly homogeneous data')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')

    parser.add_argument('--experiment_name', type=str,
                        help='Name of the experiment for logging and identification.')

    parser.add_argument('--eval_batch_size', type=int, default=128,
                        help='Batch size for testing.')
    parser.add_argument('--eval_interval', type=int, default=1,
                        help='Frequency (in epochs) of evaluating performance of test data.')

    # parser.add_argument('--config_folder_path', type=str, default='./config',
    #                     help='Path to the configuration folder.')

    return parser.parse_args()


########################################################################################################################

def main():

    args = parse_arguments()
    set_seed(args.seed)

    device = get_device()

    # Load dataset
    dataset = get_dataset(args.dataset)
    test_dataloader = DataLoader(dataset.testset, batch_size=args.eval_batch_size, shuffle=False)
    # Split dataset across workers
    train_subsets = split_dataset(dataset=dataset.trainset,
                                  num_splits=args.num_workers,
                                  seed=args.seed,
                                  dirichlet_alpha=args.dirichlet_alpha)
    if PLOT_CLASS_DISTRIBUTION:
        plot_class_distribution(train_subsets, dataset.num_classes)

    # Configure optimizer parameters
    optimizer_params = {
        'lr': args.learning_rate,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        # 'gamma': args.anytime_gamma,    # only relevant for anytime optimizer - TODO: modify to work with native SGD/Adam seamlessly
    }

    # Initialize workers
    workers = []
    print(f'Initializing {args.num_workers} workers...')
    for i in range(args.num_workers):
        model = get_model(args.model, num_channels=dataset.num_channels, num_classes=dataset.num_classes).to(device)
        optimizer = get_optimizer(args.optimizer, params=model.parameters(), **optimizer_params)
        train_dataloader = DataLoader(train_subsets[i], batch_size=args.batch_size, shuffle=True)
        worker = Worker(model, train_dataloader, dataset.criterion, optimizer, device)
        workers.append(worker)
    print('Done!')

    # Initialize mixer (i.e., decentralized communication strategy)
    gossip_mixer = GossipMixer(args.topology, args.num_workers, device)

    # Initialize trainer
    consensus_model = get_model(args.model, num_channels=dataset.num_channels, num_classes=dataset.num_classes).to(device)  # used for evaluation
    trainer = DecentralizedTrainer(consensus_model, workers, gossip_mixer, test_dataloader, dataset.criterion, device)

    # Train
    trainer.train(num_epochs=args.num_epochs, eval_interval=args.eval_interval)



########################################################################################################################
########################################################################################################################

if __name__ == '__main__':
    main()

########################################################################################################################