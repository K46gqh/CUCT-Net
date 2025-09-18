from keras import backend as K


def mse(y_true, y_pred):
    return K.sum(K.square(y_pred - y_true))

def focal(y_true, y_pred):
    alpha = 0.25
    gamma = 2
    epsilon = K.epsilon()
    y_pred = K.clip(y_pred, epsilon, 1. - epsilon)
    cross_entropy = -K.cast(y_true, 'float32') * K.log(y_pred)
    fl = alpha * K.pow(1 - y_pred, gamma) * cross_entropy
    return K.mean(K.sum(fl, axis=-1))


def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(y_pred)
    intersect = K.sum(y_true_f * y_pred_f, axis=-1)
    denom = K.sum(y_true_f + y_pred_f, axis=-1)
    return K.mean((2. * intersect / (denom + smooth)))


def iou_loss(y_true, y_pred, smooth=1e-6):
    intersection = K.sum(K.abs(y_true * y_pred), axis=[1, 2, 3])
    sum_ = K.sum(K.abs(y_true) + K.abs(y_pred), axis=[1, 2, 3])
    iou = (intersection + smooth) / (sum_ - intersection + smooth)
    return 1 - iou


def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def dc_l(y_true, y_pred):
    d = dice_loss(y_true, y_pred)
    c = focal(y_true, y_pred)
    return d + 1 * c
