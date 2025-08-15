import getopt
import sys
from argparse import ArgumentParser
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import csv
from itertools import product
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import LearningRateMonitor

from lstm import ActionClassificationLSTM, PoseDataModule, WINDOW_SIZE


def configuration_parser(parent_parser):
    parser = ArgumentParser(parents=[parent_parser], add_help=False)
    # training batch size
    parser.add_argument('--batch_size', type=int, default=128)
    # max training epochs = 400
    parser.add_argument('--epochs', type=int, default=1000)
    # training initial learning rate
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    # number of classes = number of human actions in the data set= 6
    parser.add_argument('--num_class', type=int, default=4)
    return parser


def do_training_validation(argv):
    # opts, args = getopt.getopt(argv, "hd:", ["data_root="])
    # try:
    #     opts, args = getopt.getopt(argv, "hd:", ["data_root="])
    # except getopt.GetoptError:
    #     print ('train.py -d <data_root>')
    #     sys.exit(2)
    #
    # for opt, arg in opts:
    #     if opt == '-h':
    #         print ('train.py -d <data_root>')
    #         sys.exit()
    #     elif opt in ("-d", "--data_root"):
    #         data_root = arg
    # print ('data_root is "', data_root)
    data_root = "C:/Users/semen/PycharmProjects/ComplexAnimalsPoseRecognition/content/"
    pl.seed_everything(21)
    parser = ArgumentParser()
    # parser = pl.Trainer.add_argparse_args(parser)
    parser = configuration_parser(parser)
    # args = parser.parse_args()
    args, unknown = parser.parse_known_args()

    data_module = PoseDataModule(data_root=data_root,
                                 batch_size=args.batch_size)
    data_module.setup()
    # init model
    model = ActionClassificationLSTM(48, 512, data_module.class_weight_train,
                                     learning_rate=args.learning_rate)


    # save only the top 1 model based on val_loss
    checkpoint_callback = ModelCheckpoint(save_top_k=1, monitor='val_loss')
    lr_monitor = LearningRateMonitor(logging_interval='step')
    early_stopping = EarlyStopping(monitor='train_loss', patience=15)
    # trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        deterministic=True,
        devices=1,
        accelerator="cpu",  # PyTorch Lightning теперь использует accelerator вместо gpus
        callbacks=[early_stopping, checkpoint_callback, lr_monitor]
    )
    trainer.fit(model, data_module)
    return model


def calculate_statistics():
    lstm_classifier = ActionClassificationLSTM.load_from_checkpoint(
        "C:/Users/semen/PycharmProjects/ComplexAnimalsPoseRecognition/src/lightning_logs/version_84/checkpoints/epoch=31-step=416.ckpt")
    lstm_classifier.eval()
    data_root = "C:/Users/semen/PycharmProjects/ComplexAnimalsPoseRecognition/content/"
    data_module = PoseDataModule(data_root=data_root,
                                 batch_size=128)
    data_module.setup()
    val_dataset = data_module.val_dataset
    y_true = [y[0] for y in val_dataset.y]
    y_pred_list = list()
    for test_x in val_dataset.X:
        model_input = torch.Tensor(np.array(test_x, dtype=np.float32))
        # add extra dimension
        model_input = torch.unsqueeze(model_input, dim=0)
        # predict the action class using lstm
        y_pred = lstm_classifier(model_input)
        prob = F.softmax(y_pred, dim=1)
        # get the index of the max probability
        pred_index = prob.data.max(dim=1)[1]
        # pop the first value from buffer_window and add the new entry in FIFO fashion, to have a sliding window of size 32.
        predicted = pred_index.numpy()[0]
        y_pred_list.append(predicted)

    labels = ["Стоит", "Идёт", "Сидит", "Лежит"]
    cm = confusion_matrix(y_true, y_pred_list)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.title("Матрица ошибок")
    plt.savefig("Матрица ошибок.png", dpi=300)

    print("Accuracy:", accuracy_score(y_true, y_pred_list))
    print("Precision (macro):", precision_score(y_true, y_pred_list, average='macro'))
    print("Recall (macro):", recall_score(y_true, y_pred_list, average='macro'))
    print("F1-score (macro):", f1_score(y_true, y_pred_list, average='macro'))

    # Или подробный отчёт:
    print(classification_report(y_true, y_pred_list, target_names=labels))

def plot():
    df = pd.read_csv("hyperparameter_results.csv")
    print(df.columns)

    # Пример фильтрации по batch_size
    subset = df[df["batch_size"] == 512]

    # Преобразуем таблицу в "матрицу" для heatmap
    pivot_table = subset.pivot(index="hidden_size", columns="lr", values="val_acc")

    # Построим heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title("Validation Accuracy по hidden_size и learning_rate (batch_size=512)")
    plt.ylabel("Hidden Size")
    plt.xlabel("Learning Rate")
    plt.tight_layout()
    plt.savefig("heatmap_batch_512.png", dpi=300)


if __name__ == '__main__':
    # do_training_validation(sys.argv[1:])
    # plot()
    calculate_statistics()
    """data_root = "C:/Users/semen/PycharmProjects/ComplexAnimalsPoseRecognition/content/"
    learning_rates = [0.001, 0.0005, 0.0001]
    batch_sizes = [128, 256, 512]
    hidden_sizes = [256, 512, 1024]

    results_file = 'hyperparameter_results.csv'
    with open(results_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['lr', 'batch_size', 'hidden_size', 'val_loss', 'val_acc'])

        for lr, bs, hs in product(learning_rates, batch_sizes, hidden_sizes):
            print(f"Training with LR={lr}, Batch={bs}, Hidden={hs}")

            data_module = PoseDataModule(data_root=data_root,
                                         batch_size=bs)
            data_module.setup()
            # init model
            model = ActionClassificationLSTM(48, hs, data_module.class_weight_train,
                                             learning_rate=lr)

            # save only the top 1 model based on val_loss
            checkpoint_callback = ModelCheckpoint(save_top_k=1, monitor='val_loss')
            lr_monitor = LearningRateMonitor(logging_interval='step')
            early_stopping = EarlyStopping(monitor='train_loss', patience=15)
            # trainer
            trainer = pl.Trainer(
                max_epochs=1000,
                deterministic=True,
                devices=1,
                accelerator="cpu",
                callbacks=[early_stopping, checkpoint_callback, lr_monitor]
            )
            trainer.fit(model, data_module)

            val_metrics = trainer.callback_metrics
            val_loss = float(val_metrics['val_loss'])
            val_acc = float(val_metrics.get('batch_val_acc', 0)) 

            writer.writerow([lr, bs, hs, val_loss, val_acc])"""

