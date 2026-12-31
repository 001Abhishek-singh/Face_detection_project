""" embedding CNN + L1 distance + sigmoid classifier."""
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Conv2D, Dense, MaxPooling2D, Input, Flatten
import config


@tf.keras.utils.register_keras_serializable(package="siamese")
class L1Dist(Layer):
    """|embedding_1 - embedding_2|.
    Fix: original me __init__ kwargs ignore karta tha (model reload par error aata tha).
    Ab list [a, b] leta hai, jo Keras 2 aur Keras 3 dono me chalta hai."""

    def call(self, inputs):
        a, b = inputs
        return tf.math.abs(a - b)

    def compute_output_shape(self, input_shape):
        return input_shape[0]


def make_embedding():
    inp = Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3), name="input_image")

    # Fix: original me MaxPooling2D(64, (2,2)) tha => pool_size=64 (galti). Sahi: pool 2x2, stride 2.
    c1 = Conv2D(64, (10, 10), activation="relu")(inp)
    m1 = MaxPooling2D(pool_size=(2, 2), padding="same")(c1)

    c2 = Conv2D(128, (7, 7), activation="relu")(m1)
    m2 = MaxPooling2D(pool_size=(2, 2), padding="same")(c2)

    c3 = Conv2D(128, (4, 4), activation="relu")(m2)
    m3 = MaxPooling2D(pool_size=(2, 2), padding="same")(c3)

    c4 = Conv2D(256, (4, 4), activation="relu")(m3)
    f1 = Flatten()(c4)
    d1 = Dense(4096, activation="sigmoid")(f1)

    return Model(inputs=[inp], outputs=[d1], name="embedding")


def make_siamese_model():
    embedding = make_embedding()
    input_image = Input(name="input_img", shape=(config.IMG_SIZE, config.IMG_SIZE, 3))
    validation_image = Input(name="validation_img", shape=(config.IMG_SIZE, config.IMG_SIZE, 3))

    distances = L1Dist(name="distance")([embedding(input_image), embedding(validation_image)])
    classifier = Dense(1, activation="sigmoid")(distances)

    return Model(inputs=[input_image, validation_image], outputs=classifier, name="SiameseNetwork")


def load_trained_model(path=config.MODEL_PATH):
    return tf.keras.models.load_model(str(path), custom_objects={"L1Dist": L1Dist}, compile=False)
