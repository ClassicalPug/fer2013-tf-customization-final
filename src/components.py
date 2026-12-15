import tensorflow as tf

keras = tf.keras
register = keras.utils.register_keras_serializable


@register(package="FER")
class Swish(keras.layers.Layer):
    def __init__(self, learnable_beta=False, **kwargs):
        super().__init__(**kwargs)
        self.learnable_beta = learnable_beta

    def build(self, input_shape):
        if self.learnable_beta:
            self.log_beta = self.add_weight(name="log_beta", shape=(), initializer="zeros")
        super().build(input_shape)

    def call(self, x):
        beta = tf.exp(self.log_beta) if self.learnable_beta else 1.0
        return x * tf.sigmoid(tf.cast(beta, x.dtype) * x)

    def get_config(self):
        return {**super().get_config(), "learnable_beta": self.learnable_beta}


@tf.custom_gradient
def hard_swish(x):
    y = x * tf.nn.relu6(x + 3) / 6

    def grad(dy):
        # The slope changes in the middle part of the function.
        slope = tf.where(x <= -3, tf.zeros_like(x),
                         tf.where(x >= 3, tf.ones_like(x), x / 3 + 0.5))
        return dy * slope

    return y, grad


@register(package="FER")
class HardSwish(keras.layers.Layer):
    def call(self, x):
        return hard_swish(x)


def activation_layer(name):
    if name == "swish":
        return Swish(learnable_beta=True)
    if name == "hard_swish":
        return HardSwish()
    if name == "relu":
        return keras.layers.ReLU()
    raise ValueError(f"Unknown activation: {name}")


@register(package="FER")
class ResidualConv(keras.layers.Layer):
    def __init__(self, dropout=0.1, activation="swish", **kwargs):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.activation = activation
        self.act = activation_layer(activation)
        self.bn = keras.layers.BatchNormalization()
        self.drop = keras.layers.Dropout(dropout)

    def build(self, input_shape):
        # Match the input channels so we can add the shortcut directly.
        self.conv = keras.layers.Conv2D(int(input_shape[-1]), 3, padding="same",
                                        kernel_initializer="he_normal")
        self.log_alpha = self.add_weight(name="log_alpha", shape=(), initializer="zeros")
        super().build(input_shape)

    def call(self, x, training=None):
        y = self.conv(x)
        y = self.act(y)
        y = self.bn(y, training=training)
        y = self.drop(y, training=training)
        return x + tf.cast(tf.exp(self.log_alpha), y.dtype) * y

    def get_config(self):
        return {**super().get_config(), "dropout": self.dropout, "activation": self.activation}


@register(package="FER")
class SqueezeExcite2D(keras.layers.Layer):
    def __init__(self, C, r=16, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.C, self.r, self.activation = C, r, activation
        self.pool = keras.layers.GlobalAveragePooling2D(keepdims=True)
        self.dense1 = keras.layers.Dense(max(1, C // r))
        self.act = activation_layer(activation)
        self.dense2 = keras.layers.Dense(C, activation="sigmoid")

    def call(self, x):
        gate = self.dense2(self.act(self.dense1(self.pool(x))))
        return x * gate

    def get_config(self):
        return {**super().get_config(), "C": self.C, "r": self.r, "activation": self.activation}


@register(package="FER")
class LabelSmoothingCrossEntropy(keras.losses.Loss):
    def __init__(self, eps=0.1, name="label_smoothing", **kwargs):
        super().__init__(name=name, **kwargs)
        if not 0 <= eps <= 0.2:
            raise ValueError("eps must be between 0 and 0.2")
        self.eps = eps

    def call(self, y_true, logits):
        logits = tf.cast(logits, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        labels = y_true * (1 - self.eps) + self.eps / tf.cast(tf.shape(logits)[-1], tf.float32)
        return tf.nn.softmax_cross_entropy_with_logits(labels=labels, logits=logits)

    def get_config(self):
        return {**super().get_config(), "eps": self.eps}


@register(package="FER")
class FocalLossMulticlass(keras.losses.Loss):
    def __init__(self, alpha=None, gamma=2, name="focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha, self.gamma = alpha, gamma

    def call(self, y_true, logits):
        # Log softmax avoids taking the log of a probability of zero.
        log_p = tf.nn.log_softmax(tf.cast(logits, tf.float32), axis=-1)
        y_true = tf.cast(y_true, tf.float32)
        weight = tf.pow(1 - tf.exp(log_p), self.gamma)
        if self.alpha is not None:
            weight *= tf.cast(self.alpha, tf.float32)
        return -tf.reduce_sum(y_true * weight * log_p, axis=-1)

    def get_config(self):
        return {**super().get_config(), "alpha": self.alpha, "gamma": self.gamma}


@register(package="FER")
class MacroF1(keras.metrics.Metric):
    def __init__(self, num_classes=7, name="macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.matrix = self.add_weight(name="matrix", shape=(num_classes, num_classes), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        actual = tf.argmax(y_true, axis=-1)
        predicted = tf.argmax(y_pred, axis=-1)
        if sample_weight is not None:
            sample_weight = tf.broadcast_to(tf.reshape(tf.cast(sample_weight, self.dtype), [-1]), tf.shape(actual))
        matrix = tf.math.confusion_matrix(actual, predicted, num_classes=self.num_classes,
                                          weights=sample_weight, dtype=self.dtype)
        self.matrix.assign_add(matrix)

    def result(self):
        tp = tf.linalg.diag_part(self.matrix)
        total = tf.reduce_sum(self.matrix, axis=0) + tf.reduce_sum(self.matrix, axis=1)
        return tf.reduce_mean(tf.math.divide_no_nan(2 * tp, total))

    def reset_state(self):
        self.matrix.assign(tf.zeros_like(self.matrix))

    def get_config(self):
        return {**super().get_config(), "num_classes": self.num_classes}


@register(package="FER")
class TopKAccuracy(keras.metrics.TopKCategoricalAccuracy):
    def __init__(self, k=1, name=None, **kwargs):
        super().__init__(k=k, name=name or f"top{k}_accuracy", **kwargs)
