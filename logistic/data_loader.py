
import os
import numpy as np
from sklearn.datasets import load_svmlight_files

from pathlib import Path

import requests

########################################################################################################################

DATASETS = ['w8a', 'a9a']       # Relevant datasets should be listed here!

########################################################################################################################

def url_retrieve(url: str, outfile: Path):
    R = requests.get(url, allow_redirects=True)
    if R.status_code != 200:
        raise ConnectionError('could not download {}\nerror code: {}'.format(url, R.status_code))

    outfile.write_bytes(R.content)

########################################################################################################################

class LibSVMDataset:
    def __init__(self, name='a9a', normalize=False, root='./data/LibSVM/'):

        assert name in DATASETS, f"{name} is not in {DATASETS} list."

        self.name = name
        self.normalize = normalize
        self.root = Path(root)
        self.data_paths = {'train': self.root / self.name, 'test': self.root / f"{self.name}.t"}

        self.load()

    def load(self):
        # if not exist, download...
        if not (self.data_paths['train'].exists() and self.data_paths['test'].exists()):
            self.root.mkdir(parents=True, exist_ok=True)
            self.download_UCI_dataset()

        X_train, y_train, X_test, y_test = load_svmlight_files([str(self.data_paths['train']), str(self.data_paths['test'])])

        # Handle raw LibSVM data
        X_train, X_test = X_train.toarray(), X_test.toarray()
        y_train[y_train<0], y_test[y_test<0] = 0, 0

        if self.normalize:
            mean = X_train.mean()
            std = X_train.std()
            X_train = (X_train - mean) / std
            X_test = (X_test - mean) / std

        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.n_features = X_train.shape[1]

    def split_data(self, num_workers):
        pass    # TODO: should be implemented here?
        # """
        # Randomly split the data across num_workers.
        # Returns two lists: one of data arrays and one of label arrays.
        # """
        # n = self.X.shape[0]
        # indices = np.arange(n)
        # np.random.shuffle(indices)
        # splits = np.array_split(indices, num_workers)
        # X_list = [self.X[s] for s in splits]
        # y_list = [self.y[s] for s in splits]
        #
        # return X_list, y_list

    def download_UCI_dataset(self):
        print(f'Downloading libsvm {self.name}-train (derived from UCI Adult dataset)...')
        url_retrieve(f'https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/{self.name}', self.data_paths['train'])
        print(f'Downloading libsvm {self.name}-test  (derived from UCI Adult dataset)...')
        url_retrieve(f'https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/{self.name}.t', self.data_paths['test'])

########################################################################################################################
########################################################################################################################

if __name__ == '__main__':
    # Set the path to a LibSVM dataset.

    name = "a9a"    # or "w8a", etc.

    dataset = LibSVMDataset(name)
    num_workers = 25  # you can change this easily
    # X_list, y_list = loader.split_data(num_workers)

