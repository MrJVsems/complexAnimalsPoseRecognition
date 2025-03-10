import numpy as np
import torch.optim as optim
import torchmetrics
import pytorch_lightning as pl

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight


WINDOW_SIZE = 24  # 32 continuous frames


class PoseDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.y = Y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


openpose_to_detectron_mapping = [i for i in range(0, 48)]

class PoseDataModule(pl.LightningDataModule):
    def __init__(self, data_root, batch_size):
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size
        self.X_train_path = self.data_root + "X_dog_train.txt"
        self.X_test_path = self.data_root + "X_dog_test.txt"
        self.y_train_path = self.data_root + "Y_dog_train.txt"
        self.y_test_path = self.data_root + "Y_dog_test.txt"
        self.class_weight_train = []

    # Detectron2 produces only 17 key points while OpenPose produces 18 (or more) key points.
    def convert_to_detectron_format(self, row):
        row = row.split(',')
        if len(row) != 48:
            row = [0.000 for _ in range(1, 49)]
        # filtering out coordinate of neck joint from the training/validation set originally generated using OpenPose.
        # temp = row[:2] + row[4:]
        # # change to Detectron2 order of key points
        temp = [row[i] for i in openpose_to_detectron_mapping]
        return temp

    def load_X(self, X_path):
        file = open(X_path, 'r')
        X = np.array(
            [elem for elem in [self.convert_to_detectron_format(row) for row in file]],
            dtype=np.float32
        )
        file.close()

        blocks = int(len(X) / WINDOW_SIZE)
        print(blocks)
        print(len(X))
        X_ = np.array(np.split(X, blocks))
        return X_

    # Load the networks outputs
    def load_y(self, y_path):
        file = open(y_path, 'r')
        y = np.array(
            [elem for elem in [
                row.replace('  ', ' ').strip().split(' ') for row in file
            ]],
            dtype=np.int32
        )
        file.close()
        # for 0-based indexing
        return y[::24]

    def create_class(self, y):
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y),
                                             y=[elem[0] for elem in y])
        class_weights = torch.tensor(class_weights, dtype=torch.float32)

        return class_weights

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        X_train = self.load_X(self.X_train_path)
        X_test = self.load_X(self.X_test_path)
        y_train = self.load_y(self.y_train_path)
        y_test = self.load_y(self.y_test_path)
        self.train_dataset = PoseDataset(X_train, y_train)
        self.val_dataset = PoseDataset(X_test, y_test)
        self.class_weight_train = self.create_class(self.train_dataset.y)

    def train_dataloader(self):
        # train loader
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        return train_loader

    def val_dataloader(self):
        # validation loader
        val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        return val_loader

# We have 6 output action classes.
TOT_ACTION_CLASSES = 4

#lstm classifier definition
class ActionClassificationLSTM(pl.LightningModule):
    # initialise method
    def __init__(self, input_features, hidden_dim, class_weight_train, learning_rate=0.001):
        super().__init__()
        # save hyperparameters
        self.save_hyperparameters()
        # The LSTM takes word embeddings as inputs, and outputs hidden states
        # with dimensionality hidden_dim.
        self.lstm = nn.LSTM(input_features, hidden_dim, batch_first=True)
        # The linear layer that maps from hidden state space to classes
        self.linear = nn.Linear(hidden_dim, TOT_ACTION_CLASSES)
        self.val_outputs = []
        self.train_outputs = []
        self.class_weight_train = class_weight_train

    def forward(self, x):
        # invoke lstm layer
        lstm_out, (ht, ct) = self.lstm(x)
        # invoke linear layer
        return self.linear(ht[-1])

    def training_step(self, batch, batch_idx):
        # get data and labels from batch
        x, y = batch
        # reduce dimension
        y = torch.squeeze(y)
        # convert to long
        y = y.long()
        # get prediction
        y_pred = self(x)
        # calculate loss
        criterion = nn.CrossEntropyLoss(weight=self.class_weight_train)
        loss = criterion(y_pred, y)
        # get probability score using softmax
        prob = F.softmax(y_pred, dim=1)
        # get the index of the max probability
        pred = prob.data.max(dim=1)[1]
        # calculate accuracy
        acc = torchmetrics.functional.accuracy(pred, y, task="multiclass", num_classes=5)
        dic = {
            'batch_train_loss': loss,
            'batch_train_acc': acc
        }
        # log the metrics for pytorch lightning progress bar or any other operations
        self.log('batch_train_loss', loss, prog_bar=True)
        self.log('batch_train_acc', acc, prog_bar=True)
        self.log("train_loss", loss, on_step=False, on_epoch=True)

        #return loss and dict
        return {'loss': loss, 'result': dic}

    def on_train_epoch_end(self):
        if not self.train_outputs:
            return  # Чтобы избежать ошибки при пустом списке

        avg_loss = torch.stack(self.train_outputs).mean()
        self.log("train_loss", avg_loss)
        self.train_outputs.clear()  # Очищаем список для следующей эпохи

    def validation_step(self, batch, batch_idx):
        # get data and labels from batch
        x, y = batch
        # reduce dimension
        y = torch.squeeze(y)
        # convert to long
        y = y.long()
        # get prediction
        y_pred = self(x)
        # calculate loss
        criterion = nn.CrossEntropyLoss()
        loss = criterion(y_pred, y)
        # get probability score using softmax
        prob = F.softmax(y_pred, dim=1)
        # get the index of the max probability
        pred = prob.data.max(dim=1)[1]
        # calculate accuracy
        acc = torchmetrics.functional.accuracy(pred, y, task="multiclass", num_classes=5)
        dic = {
            'batch_val_loss': loss,
            'batch_val_acc': acc
        }
        self.val_outputs.append(dic)
        # log the metrics for pytorch lightning progress bar and any further processing
        self.log('batch_val_loss', loss, prog_bar=True)
        self.log('batch_val_acc', acc, prog_bar=True)
        #return dict
        return dic

    def on_validation_epoch_end(self):
        if not self.val_outputs:  # Проверка, есть ли данные
            return

        avg_val_loss = torch.stack([x['batch_val_loss'] for x in self.val_outputs]).mean()
        avg_val_acc = torch.stack([x['batch_val_acc'] for x in self.val_outputs]).mean()

        self.log("val_loss", avg_val_loss)
        self.val_outputs.clear()  # Очищаем список для следующей эпохи

    def configure_optimizers(self):
        # adam optimiser
        optimizer = optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        # learning rate reducer scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-15, verbose=True)
        # scheduler reduces learning rate based on the value of val_loss metric
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1, "monitor": "val_loss"}}
