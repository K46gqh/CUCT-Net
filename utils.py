import numpy as np
from keras import layers
from keras.layers import Conv2D, LayerNormalization, Add, Lambda, Layer, Dense, \
    Activation, Concatenate, Multiply, DepthwiseConv2D
from keras import backend as K
from keras import initializers
import tensorflow as tf


class EfficientNetConvInitializer(initializers.Initializer):
    """Initialization for convolutional kernels.
    The main difference with tf.variance_scaling_initializer is that
    tf.variance_scaling_initializer uses a truncated normal with an uncorrected
    standard deviation, whereas base_path we use a normal distribution. Similarly,
    tf.contrib.layers.variance_scaling_initializer uses a truncated normal with
    a corrected standard deviation.
    # Arguments:
      shape: shape of variable
      dtype: dtype of variable
      partition_info: unused
    # Returns:
      an initialization for the variable
    """

    def __init__(self):
        super(EfficientNetConvInitializer, self).__init__()

    def __call__(self, shape, dtype=None):
        dtype = dtype or K.floatx()

        kernel_height, kernel_width, _, out_filters = shape
        fan_out = int(kernel_height * kernel_width * out_filters)
        return K.random_normal(
            shape, mean=0.0, stddev=np.sqrt(2.0 / fan_out), dtype=dtype)


class Swish(layers.Layer):

    def __init__(self, **kwargs):
        super(Swish, self).__init__(**kwargs)
        self.supports_masking = True

    def call(self, inputs, training=None):
        return tf.nn.swish(inputs)


class LayerScale(Layer):
    def __init__(self, init_values, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.init_values = init_values
        self.projection_dim = projection_dim

    def build(self, input_shape):
        self.gamma = self.add_weight(
            shape=(self.projection_dim,),
            initializer=initializers.Constant(self.init_values),
            trainable=True,
        )

    def call(self, x):
        return x * self.gamma

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "init_values": self.init_values,
                "projection_dim": self.projection_dim,
            }
        )
        return config


def ConvNextBlock(dim, x):
    conv = DepthwiseConv2D((7, 7), padding='same', depthwise_initializer='he_normal')(x)
    conv = LayerNormalization(scale=False, axis=3)(conv)
    conv = Conv2D(4 * dim, (1, 1), padding='same', kernel_initializer='he_normal')(conv)
    conv = Activation('selu')(conv)
    conv = Conv2D(dim, (1, 1), padding='same', kernel_initializer='he_normal')(conv)
    conv = LayerScale(1e-6, dim)(conv)
    conv = Add()([x, conv])
    return conv


def SEBlock(inputs, input_filters, se_ratio, expand_ratio):
    num_reduced_filters = max(1, int(input_filters * se_ratio))
    filters = input_filters * expand_ratio
    x = Lambda(lambda a: K.mean(a, axis=[1, 2], keepdims=True))(inputs)
    x = Conv2D(
        num_reduced_filters,
        kernel_size=[1, 1],
        strides=[1, 1],
        kernel_initializer=EfficientNetConvInitializer(),
        padding='same',
        use_bias=True)(x)
    x = Swish()(x)
    # Excite
    x = Conv2D(
        filters,
        kernel_size=[1, 1],
        strides=[1, 1],
        kernel_initializer=EfficientNetConvInitializer(),
        padding='same',
        use_bias=True)(x)
    x = Activation('sigmoid')(x)
    out = Multiply()([x, inputs])
    return out


def D_component(inputs, filters, kernel):
    outputs = Conv2D(filters, kernel, padding='same', dilation_rate=(1, 2), kernel_initializer='he_normal')(inputs)
    outputs = LayerNormalization(scale=False, axis=3)(outputs)
    outputs = Conv2D(filters * 2, (1, 1), padding='same', kernel_initializer='he_normal', activation='selu')(outputs)
    outputs = Conv2D(filters, (1, 1), padding='same', kernel_initializer='he_normal')(outputs)
    return outputs


def attention_block(inputs, attention_size):
    # Attention mechanism - can be a simple Dense layer
    attention_score = Dense(attention_size, activation='selu')(inputs)
    attention_score = Dense(1, activation='softmax')(attention_score)

    # Apply the attention scores
    attended_output = inputs * attention_score
    return attended_output


def D_block(num, size, d, inputs):
    skip_1 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(inputs)
    conv_11 = D_component(inputs, num, (3, 11))
    shift_11 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv_11)  # shift 1

    conv_12 = D_component(inputs, num, (3, 7))
    shift_12 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv_12)  # shift 1

    conv_13 = D_component(inputs, num, (3, 3))
    shift_13 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv_13)  # shift 1

    conv1 = Concatenate(axis=-1)([shift_11, shift_12, shift_13, skip_1])  # 2 conv 1 shift

    skip_2 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv1)
    conv21 = D_component(conv1, num, (3, 11))
    shift_21 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv21)  # shift 2

    conv22 = D_component(conv1, num, (3, 7))
    shift_22 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv22)  # shift 2

    conv21 = D_component(conv1, num, (3, 3))
    shift_23 = Conv2D(num, size, strides=d, kernel_initializer='he_normal')(conv21)  # shift 2
    conv2 = Concatenate(axis=-1)([shift_21, shift_22, shift_23, skip_2])

    conv = Conv2D(num, (1, 5), padding='same', kernel_initializer='he_normal')(conv2)
    conv = LayerNormalization(scale=False, axis=3)(conv)
    conv = Conv2D(num * 2, (1, 1), padding='same', kernel_initializer='he_normal', activation='selu')(conv)
    conv = Conv2D(num, (1, 1), padding='same', kernel_initializer='he_normal')(conv)
    return conv, conv1, conv2
