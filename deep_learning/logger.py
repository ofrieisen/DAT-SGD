
import os
import yaml
import numpy as np
import wandb
import pkbar
from tabulate import tabulate


class Logger:
    def __init__(self, args):

        self.run_name = self.get_run_name(args)
        self.num_epochs = args.num_epochs
        self.log_wandb = args.log_wandb
        self.eval_interval = args.eval_interval
        self.experiment_name = args.experiment_name

        # collect stats to lists
        self.results = {
            'epochs': [],
            'trainLoss': [],
            'trainAcc': [],
            'testLoss': [],
            'testAcc': [],
        }

        self.init_log(args)
        self.best_loss = np.inf
        self.best_acc = 0

        self.last_loss = 0
        self.last_acc = 0

    def init_log(self, args):
        self.kbar = pkbar.Kbar(target=self.num_epochs, width=50, always_stateful=True)
        # Print initial statement
        print('Running experiment with {}'.format(self.run_name.replace("_", ": ").replace("-", ", ")))

        if self.log_wandb:

            with open(os.path.join(args.config_folder_path, "wandb.yaml"), 'r') as file:
                self.wandb_config = yaml.safe_load(file)

            project = self.wandb_config["project"] if self.experiment_name is None else self.experiment_name
            wandb.init(
                project=project,
                entity=self.wandb_config["entity"],
                name=self.run_name,
                config=self.get_wandb_config(args)
            )

    def print_final(self, elapsed_time):
        metrics_table = [('Num. Epochs', self.num_epochs),
                         ('Elapsed time', elapsed_time),
                         ('Best accuracy', self.best_acc),
                         ('Best loss', self.best_loss)]
        print(tabulate(metrics_table, headers=["Metric", "Value"], tablefmt="pretty"))
        self.finish()

    def update(self, epoch, train_loss=None, train_acc=None, test_loss=None, test_acc=None, rolling=True, **kwargs):
        self.update_results(epoch, train_loss, train_acc, test_loss, test_acc)

        if rolling:
            rolling_train_loss = np.mean(self.results['trainLoss'][-10:])
            rolling_train_acc = np.mean(self.results['trainAcc'][-10:])
            self.kbar.update(epoch,
                             values=[("(rolling) train loss", rolling_train_loss),
                                     ("(rolling) train accuracy", rolling_train_acc),
                                     ("test loss", test_loss if test_loss else self.last_loss),
                                     ("test acc", test_acc if test_acc else self.last_acc)]
                             )
        else:
            self.kbar.update(epoch,
                             values=[("train loss", train_loss),
                                     ("train accuracy", train_acc),
                                     ("test loss", test_loss if test_loss else self.last_loss),
                                     ("test acc", test_acc if test_acc else self.last_acc)]
                             )

        # Update best metrics
        if test_loss:
            self.last_loss = test_loss
            if test_loss < self.best_loss:
                self.best_loss = test_loss
        if test_acc:
            self.last_acc = test_acc
            if test_acc > self.best_acc:
                self.best_acc = test_acc

        # Log evaluation metrics to wandb
        if test_loss and test_acc:
            self.log_to_wandb(**{"Epoch": epoch, "Test Loss": test_loss, "Test Accuracy": test_acc,
                       'Train Loss': train_loss, 'Train Accuracy': train_acc}, **kwargs)

    def update_results(self, epoch, train_loss, train_acc, test_loss, test_acc):
        self.results['epochs'].append(epoch)
        self.results['trainLoss'].append(train_loss)
        self.results['trainAcc'].append(train_acc)
        self.results['testLoss'].append(test_loss)
        self.results['testAcc'].append(test_acc)

    def get_run_name(self, args):
        name_parts = [
            f"Task_{args.dataset}",
            f"Model_{args.model}",
            f"Workers_{args.num_workers}",
            f"Topology_{args.topology}",
            f"Optimizer_{args.optimizer}",
            f"LR_{args.learning_rate}",
            f"Batch_{args.batch_size}",
            f"Momentum_{args.momentum}",
        ]
        if hasattr(args, 'dirichlet_alpha'):
            name_parts.append(f"DirAlpha_{args.dirichlet_alpha}")
        if hasattr(args, 'classes_per_worker'):
            name_parts.append(f"kPerWorker_{args.classes_per_worker}")
        name_parts.append(f"Seed_{args.seed}")
        return "-".join(name_parts)

    def get_wandb_config(self, args):
        config = {
            "task": args.dataset,
            "model": args.model,
            "num_workers": args.num_workers,
            "topology": args.topology,
            "optimizer": args.optimizer,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay
        }
        if hasattr(args, 'anytime_gamma') and args.optimizer == 'anytime-sgd':
            config["anytime_gamma"] = args.anytime_gamma
        if hasattr(args, 'classes_per_worker'):
            config["classes_per_worker"] = args.classes_per_worker
        return config

    def log_to_wandb(self, **kwargs):
        if self.log_wandb:
            # Construct a dictionary from the keyword arguments
            log_data = dict(kwargs)
            wandb.log(log_data)

    def get_results(self):
        return self.results

    def finish(self):
        if self.log_wandb:
            wandb.finish()