import numpy as np
import keras
from keras.utils import to_categorical


class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'

    def __init__(self, data_count, val, batch_size=1, x_dim=(1001, 32, 1), y_dim=(153, 153, 1), shuffle=True):
        'Initialization'
        if val:
            self.list_IDs = np.arange(data_count, 20000)
        else:
            self.list_IDs = np.arange(data_count)
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        'Denotes the number of batches per epoch'
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        # Generate indexes of the batch
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        list_IDs_temp = [self.list_IDs[k] for k in indexes]
        # Generate data
        x, y = self.__data_generation(list_IDs_temp)

        return x, y

    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __data_generation(self, list_IDs_temp):
        'Generates data containing batch_size samples'
        # X : (n_samples, *dim, n_channels)
        # Initialization
        x_set = [np.empty((self.batch_size, 1001, 32, 1)) for _ in range(32)]
        y_set = np.empty((self.batch_size, *self.y_dim), dtype=float)
        direct = '/scratch/qxg7/ground/data/aug_ori'
        # Generate data
        for i, ID in enumerate(list_IDs_temp):
            x = np.load(direct + str(ID) + 'x.npy')
            for j in range(32):
                tmp = x[:, j]
                tmp = tmp[..., np.newaxis]
                x_set[j][i] = tmp

            y = np.load(direct + str(ID) + 'y.npy')
            y = to_categorical(y, num_classes=8)
            y_set[i, ] = y
        return x_set, y_set
