from keras.layers import Input, Conv2D, Add, Conv2DTranspose, Concatenate
from keras.models import Model
import tensorflow as tf
from utils import D_block, ConvNextBlock, SEBlock

def input_net():
    inputs = Input((1001, 32, 1))
    conv1, conv1_s1, conv1_s2 = D_block(32, (9, 1), (2, 1), inputs)
    conv1_s1 = Conv2D(32, (9, 1), strides=(2, 1), kernel_initializer='he_normal')(conv1_s1)
    conv1_s2 = Conv2D(32, (1, 1), padding='same', kernel_initializer='he_normal')(conv1_s2)
    conv1 = ConvNextBlock(32, conv1)
    conv1 = Concatenate(axis=-1)([conv1, conv1_s1, conv1_s2])
    conv1 = SEBlock(conv1, 32 * 3, 8, 1)

    conv2, conv2_s1, conv2_s2 = D_block(64, (5, 1), (2, 1), conv1)
    conv2_s1 = Conv2D(64, (5, 1), strides=(2, 1), kernel_initializer='he_normal')(conv2_s1)
    conv2_s2 = Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal')(conv2_s2)
    conv2 = ConvNextBlock(64, conv2)
    conv2 = Concatenate(axis=-1)([conv2, conv2_s1, conv2_s2])
    conv2 = SEBlock(conv2, 64 * 3, 8, 1)

    conv3, conv3_s1, conv3_s2 = D_block(64, (5, 1), (1, 1), conv2)
    conv3_s1 = Conv2D(64, (5, 1), strides=(1, 1), kernel_initializer='he_normal')(conv3_s1)
    conv3_s2 = Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal')(conv3_s2)
    conv3 = ConvNextBlock(64, conv3)
    conv3 = Concatenate(axis=-1)([conv3, conv3_s1, conv3_s2])
    conv3 = SEBlock(conv3, 64 * 3, 8, 1)

    conv4 = Conv2D(128, (1, 9), padding='valid', kernel_initializer='he_normal')(conv3)
    conv4 = ConvNextBlock(128, conv4)
    conv4 = ConvNextBlock(128, conv4)
    conv4 = SEBlock(conv4, 128 * 1, 8, 1)

    conv5 = Conv2D(64, (1, 8), padding='valid', kernel_initializer='he_normal')(conv4)
    conv5 = ConvNextBlock(64, conv5)
    conv5 = ConvNextBlock(64, conv5)
    conv5 = SEBlock(conv5, 64 * 1, 8, 1)

    conv6 = Conv2DTranspose(64, (1, 1), strides=(1, 3), padding='valid', kernel_initializer='he_normal')(conv5)
    conv6 = ConvNextBlock(64, conv6)
    conv6 = ConvNextBlock(64, conv6)
    conv6 = SEBlock(conv6, 64 * 1, 8, 1)

    conv7 = Conv2DTranspose(32, (1, 1), strides=(3, 3), padding='valid', kernel_initializer='he_normal')(conv6)
    conv7 = ConvNextBlock(32, conv7)
    conv7 = ConvNextBlock(32, conv7)
    conv7 = SEBlock(conv7, 32 * 1, 8, 1)

    #conv8 = Conv2D(8, (1, 1), kernel_initializer='he_normal', activation='softmax')(conv7)
    model = Model(inputs=[inputs], outputs=[conv7])

    # model.summary()
    return model


def u_net(inputs):
    conv1_s = Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal')(inputs)
    conv1 = ConvNextBlock(64, conv1_s)
    conv1 = ConvNextBlock(64, conv1)
    conv1 = Add()([conv1, conv1_s])
    conv1 = SEBlock(conv1, 64, 8, 1)
    pool1 = Conv2D(64, (1, 1), padding='same', strides=(3, 3), kernel_initializer='he_normal')(conv1)

    conv2_s = Conv2D(192, (1, 1), padding='same', kernel_initializer='he_normal')(pool1)
    conv2 = ConvNextBlock(192, conv2_s)
    conv2 = ConvNextBlock(192, conv2)
    conv2 = Add()([conv2, conv2_s])
    conv2 = SEBlock(conv2, 192, 8, 1)
    pool2 = Conv2D(192, (1, 1), padding='same', strides=(3, 3), kernel_initializer='he_normal')(conv2)

    conv11up = Conv2DTranspose(64, (1, 1), strides=(3, 3), padding='same', kernel_initializer='he_normal')(pool1)
    conv11 = Concatenate(axis=-1)([conv1, conv11up])
    conv11_s = Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal')(conv11)
    conv11 = ConvNextBlock(64, conv11_s)
    conv11 = ConvNextBlock(64, conv11)
    conv11 = Add()([conv11, conv11_s])
    conv11 = SEBlock(conv11, 64, 8, 1)

    conv3_s = Conv2D(576, (1, 1), padding='same', kernel_initializer='he_normal')(pool2)
    conv3 = ConvNextBlock(576, conv3_s)
    conv3 = ConvNextBlock(576, conv3)
    conv3 = Add()([conv3, conv3_s])
    conv3 = SEBlock(conv3, 576, 8, 1)

    conv3up = Conv2DTranspose(192, (1, 1), strides=(3, 3), padding='same', kernel_initializer='he_normal')(conv3)
    conv4 = Concatenate(axis=-1)([conv2, conv3up])
    conv4_s = Conv2D(192, (1, 1), padding='same', kernel_initializer='he_normal')(conv4)
    conv4 = ConvNextBlock(192, conv4_s)
    conv4 = ConvNextBlock(192, conv4)
    conv4 = Add()([conv4, conv4_s])
    conv4 = SEBlock(conv4, 192, 8, 1)

    conv4up = Conv2DTranspose(64, (1, 1), strides=(3, 3), padding='same', kernel_initializer='he_normal')(conv4)
    conv5 = Concatenate(axis=-1)([conv1, conv4up, conv11])
    conv5_s = Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal')(conv5)
    conv5 = ConvNextBlock(64, conv5_s)
    conv5 = ConvNextBlock(64, conv5)
    conv5 = Add()([conv5, conv5_s])
    conv5 = SEBlock(conv5, 64, 8, 1)

    result = Conv2D(8, (1, 1), kernel_initializer='he_normal', activation='softmax')(conv5)

    return result


def combined_model():
    inputs = [Input(shape=(1001, 32, 1)) for _ in range(32)]
    base_nets_outputs = []

    # Reuse the same model for all inputs
    shared_model = input_net()

    for input_tensor in inputs:
        # Apply the shared model to each input
        output = shared_model(input_tensor)
        base_nets_outputs.append(output)

    # Merge outputs for final segmentation map
    merged = Concatenate()(base_nets_outputs)
    out = u_net(merged)

    model = tf.keras.models.Model(inputs=[inputs], outputs=[out])
    model.summary()
    return model
