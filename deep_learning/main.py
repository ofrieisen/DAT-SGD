
import os
import argparse
import time, datetime
import json
import torch
from torch.utils.data import DataLoader
from models import get_model
from datasets import get_dataset
from optimizers import get_optimizer
from topologies import get_topology
from worker import Worker
from gossip_mixer import GossipMixer
from trainer import DecentralizedTrainer
from logger import Logger


from utils import set_seed, get_device, split_dirichlet, split_by_classes, plot_class_distribution

########################################################################################################################

PLOT_CLASS_DISTRIBUTION = False

########################################################################################################################

def parse_arguments():
    """Parses command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Decentralized Training Experiment.")

    # Argument definitions
    parser.add_argument('--dataset', type=str, default='fashion_mnist', choices=['mnist', 'fashion_mnist', 'cifar10'],
                        help='Dataset defining the task.')
    parser.add_argument('--model', type=str, default='lenet', choices=['lenet', 'simple_conv', 'resnet20', 'vgg11'],
                        help='Model architecture.')
    parser.add_argument('--num_workers', type=int, default=25,
                        help='Number of workers (machines, nodes) used for training.')
    parser.add_argument('--topology', type=str, default='ring', choices=['ring', 'torus', 'centralized', 'er', 'one-peer-exp'],
                        help='Communication topology.')
    parser.add_argument('--num_epochs', type=int, default=200,
                        help='Number of epochs for training.')
    parser.add_argument('--optimizer', type=str, default='anytime-sgd', choices=['sgd', 'anytime-sgd'],
                        help='Optimization method.')
    parser.add_argument('--learning_rate', type=float, default=0.05,
                        help='Learning rate for the optimizer.')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (per-worker) for training.')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='Momentum parameter.')
    parser.add_argument('--weight_decay', type=float, default=0.001,
                        help='L2 regularization coefficient.')

    parser.add_argument('--anytime_gamma', type=float, default=0.9,
                        help="Anytime ema parameter; if using anytime-sgd optimizer")

    # parser.add_argument('--dirichlet_alpha', type=float, default=None,
    #                     help='Heterogeneity parameter for Dirichlet distribution. If None - (nearly) homogeneous data')
    parser.add_argument('--classes_per_worker', type=int, default=None,
                        help='Number of classes each workers observe; should be <= num_classes (typically 10).'
                             'For classes_per_worker=num_classes(=10), statistically homogenous distribution.')

    parser.add_argument('--eval_batch_size', type=int, default=128,
                        help='Batch size for testing.')
    parser.add_argument('--eval_interval', type=int, default=5,
                        help='Evaluation frequency (in epochs).')
    parser.add_argument('--verbose', action='store_true',
                        help='Whether to print training progress (within epoch).')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility.')
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='Name of the experiment for logging and identification.')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help="GPU id to use (if CUDA is available)")
    parser.add_argument('--log_wandb', action='store_true',
                        help='Whether to log Weights & Biases.')
    parser.add_argument("--save_dir", type=str, default='outputs',
                        help="Name of dir to store results")
    parser.add_argument('--config_folder_path', type=str, default='config',
                        help='Path to the configuration folder (e.g., wandb config).')

    return parser.parse_args()


########################################################################################################################

def main():

    args = parse_arguments()
    set_seed(args.seed)
    device = get_device(args.gpu_id)

    # Load dataset
    dataset = get_dataset(args.dataset)
    test_dataloader = DataLoader(dataset.testset, batch_size=args.eval_batch_size, shuffle=False)
    # Split dataset across workers.
    # train_subsets = split_dirichlet(dataset=dataset.trainset,
    #                                 num_splits=args.num_workers,
    #                                 seed=args.seed,
    #                                 alpha=args.dirichlet_alpha)
    train_subsets = split_by_classes(dataset=dataset.trainset,
                                     num_workers=args.num_workers,
                                     classes_per_worker=args.classes_per_worker,
                                     seed=args.seed)
    if PLOT_CLASS_DISTRIBUTION:
        plot_class_distribution(train_subsets, dataset.num_classes)

    # Configure optimizer parameters
    optimizer_params = {
        "lr": args.learning_rate,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
    }
    if args.optimizer == 'anytime-sgd':
        optimizer_params["gamma"] = args.anytime_gamma

    # Initialize workers
    workers = []
    print(f'Initializing {args.num_workers} workers...')
    for i in range(args.num_workers):
        model = get_model(args.model, num_channels=dataset.num_channels, num_classes=dataset.num_classes).to(device)
        optimizer = get_optimizer(args.optimizer, params=model.parameters(), **optimizer_params)
        train_dataloader = DataLoader(train_subsets[i], batch_size=args.batch_size, shuffle=True)

        scheduler = None
        if args.model not in ['simple_conv', 'lenet']:      # LR scheduler for resnet, vgg, ...
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[int(args.num_epochs / 2), int(args.num_epochs * 3 / 4)], gamma=0.1
            )

        worker = Worker(model, train_dataloader, dataset.criterion, optimizer, scheduler, device)
        workers.append(worker)

    # Initialize mixer (i.e., decentralized communication topology)
    topology = get_topology(args.topology, n_nodes=args.num_workers)
    gossip_mixer = GossipMixer(topology, device)

    # Initialize logger
    logger = Logger(args)

    # Initialize trainer
    # consensus_model = get_model(args.model, num_channels=dataset.num_channels, num_classes=dataset.num_classes).to(device)  # used for evaluation
    # trainer = DecentralizedTrainer(consensus_model, workers, gossip_mixer, test_dataloader, dataset.criterion, logger, device)
    trainer = DecentralizedTrainer(workers, gossip_mixer, test_dataloader, logger, device)

    # Create dir to store results
    if args.save_dir:
        full_results_dir = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), args.save_dir,
            "{}_{}".format(logger.run_name, datetime.datetime.now().strftime('%d_%m_%H%M%S'))
        )
        if not os.path.exists(full_results_dir):
            os.makedirs(full_results_dir)

        # Dump to config file
        with open(os.path.join(full_results_dir, "config.json"), 'w') as config_file:
            json.dump(vars(args), config_file, indent=4)

    # Train
    start_time = time.time()
    trainer.train(num_epochs=args.num_epochs, eval_interval=args.eval_interval, verbose=args.verbose)
    elapsed_time = str(datetime.timedelta(seconds=time.time() - start_time))

    # Print end of training message
    logger.print_final(elapsed_time)

    # Save results
    if args.save_dir:
        torch.save(logger.get_results(), os.path.join(full_results_dir, 'train_stats.pt'))

########################################################################################################################
########################################################################################################################

if __name__ == '__main__':
    main()

########################################################################################################################