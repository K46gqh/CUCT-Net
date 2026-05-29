import numpy as np
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint
import gen_ori
import cuct
import MnL
import matplotlib.pyplot as plt
import tensorflow as tf


def train_and_predict(l_r, epochs, folder):
    print('-' * 30)
    print('Creating and compiling model...')
    print('-' * 30)

    # Create a MirroredStrategy for multi-GPU training
    strategy = tf.distribute.MirroredStrategy()

    with strategy.scope():
        # Create and compile the model within the strategy's scope
        model = cuct.combined_model()
        # model.load_weights('/scratch/qxg7/ground_re/weights.h5')

        X_SHAPE = (32, 1001, 32)
        Y_SHAPE = (153, 153, 8)
        params = {'data_count': 18000,
                  'val': False,
                  'batch_size': 10,
                  'x_dim': X_SHAPE,
                  'y_dim': Y_SHAPE,
                  'shuffle': True}
        val_params = {'data_count': 18000,
                      'val': True,
                      'batch_size': 10,
                      'x_dim': X_SHAPE,
                      'y_dim': Y_SHAPE,
                      'shuffle': True}
        train = gen_ori.DataGenerator(**params)
        val = gen_ori.DataGenerator(**val_params)
        miou = tf.keras.metrics.OneHotMeanIoU(num_classes=8)

        optimizer = tf.keras.optimizers.Adam(learning_rate=l_r)
        model.compile(optimizer=optimizer, loss=MnL.dc_l,
                      metrics=['categorical_accuracy', miou, MnL.dice_coef, MnL.focal])
        model_checkpoint = ModelCheckpoint('/scratch/qxg7/ground_re/' + folder + '/weights.h5', monitor='val_loss',
                                           save_best_only=True)

    print('-' * 30)
    print('Fitting model...')
    print('-' * 30)

    # Train the model
    history = model.fit(train, epochs=epochs, verbose=1, validation_data=val, callbacks=[model_checkpoint])
    np.save('/scratch/qxg7/ground_re/' + folder + '/history.npy', history.history)

    # Plot and save the learning curve
    plt.plot(history.history['categorical_accuracy'])
    plt.plot(history.history['val_categorical_accuracy'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.legend(['train', 'test'], loc='upper left')
    plt.grid(True)
    plt.savefig('/scratch/qxg7/ground_re/' + folder + '/learning_curve.png')


if __name__ == '__main__':
    lr = 1e-4
    epoch = 100
    path = 'ori_weights'
    train_and_predict(lr, epoch, path)
