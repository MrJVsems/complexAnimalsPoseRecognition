import getopt
import sys
from argparse import ArgumentParser
import torch
import torch.nn as nn
import torch.optim as optim

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import LearningRateMonitor

from lstm import ActionClassificationLSTM, PoseDataModule, WINDOW_SIZE


def configuration_parser(parent_parser):
    parser = ArgumentParser(parents=[parent_parser], add_help=False)
    # training batch size
    parser.add_argument('--batch_size', type=int, default=512)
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

if __name__ == '__main__':
    do_training_validation(sys.argv[1:])
