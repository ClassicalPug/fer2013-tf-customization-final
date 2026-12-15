import tensorflow as tf
from .components import activation_layer, ResidualConv, SqueezeExcite2D

L = tf.keras.layers


def conv_block(filters, activation):
    return [L.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal"),
            L.BatchNormalization(), activation_layer(activation)]


def build_baseline(activation="relu"):
    layers = [L.Input(shape=(48, 48, 1))]
    for filters in [32, 64, 128]:
        layers += conv_block(filters, activation) + [L.MaxPooling2D(2)]
    return tf.keras.Sequential(layers + [L.GlobalAveragePooling2D(), L.Dense(7)], name="baseline")


def build_custom(activation="swish", use_custom=True, head_activation=None):
    layers = [L.Input(shape=(48, 48, 1))]
    for filters in [32, 64, 128]:
        layers += conv_block(filters, activation)
        if use_custom:
            layers += [ResidualConv(activation=activation), SqueezeExcite2D(filters, activation=activation)]
        else:
            # Same convolution depth, with no residual connection or channel gate.
            layers += [L.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal"),
                       activation_layer(activation), L.BatchNormalization(), L.Dropout(0.1)]
        layers += [L.MaxPooling2D(2)]
    layers += [L.GlobalAveragePooling2D(), L.Dense(128), activation_layer(head_activation or activation),
               L.Dropout(0.3), L.Dense(7)]
    return tf.keras.Sequential(layers, name="customnet")


def build_transfer(weights="imagenet"):
    backbone = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=weights)
    backbone.trainable = False
    inputs = L.Input(shape=(224, 224, 3))
    x = backbone(inputs, training=False)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    return tf.keras.Model(inputs, L.Dense(7)(x), name="transfer"), backbone
