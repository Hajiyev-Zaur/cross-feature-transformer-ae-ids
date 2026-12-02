import tensorflow as tf
from tensorflow.keras import layers, models, losses

import config


@tf.keras.utils.register_keras_serializable(package="IDS")
class CrossFeatureTransformerBlock(layers.Layer):
    """
    It takes a latent vector (batch, latent_dim), splits it into T feature tokens (batch, T, token_dim), 
    and applies a true T x T cross-feature self-attention mechanism—even during single-sample inference (n=1). 
    With an explicit sublayer `build()` method compatible with Keras 3, all parameters are correctly accounted for and serialized.
    """

    def __init__(
        self,
        num_tokens=config.NUM_TOKENS,
        d_model=config.TOKEN_MODEL_DIM,
        num_heads=config.NUM_HEADS,
        ff_dim=config.FF_DIM,
        dropout_rate=config.ATTN_DROPOUT,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.ff_dim = int(ff_dim)
        self.dropout_rate = float(dropout_rate)

        self.in_proj = layers.Dense(self.d_model, kernel_initializer="he_normal", name="tok_in_proj")
        self.mha = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=max(1, self.d_model // self.num_heads),
            dropout=self.dropout_rate,
            name="tok_mha",
        )
        self.drop1 = layers.Dropout(self.dropout_rate, name="tok_drop1")
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, name="tok_norm1")

        self.ffn_dense1 = layers.Dense(
            self.ff_dim, activation="gelu", kernel_initializer="he_normal", name="tok_ffn1"
        )
        self.ffn_drop = layers.Dropout(self.dropout_rate, name="tok_ffn_drop")
        self.ffn_dense2 = layers.Dense(
            self.d_model, kernel_initializer="glorot_uniform", name="tok_ffn2"
        )
        self.drop2 = layers.Dropout(self.dropout_rate, name="tok_drop2")
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, name="tok_norm2")

    def build(self, input_shape):
        self.latent_dim = int(input_shape[-1])
        if self.latent_dim % self.num_tokens != 0:
            raise ValueError(
                f"latent_dim ({self.latent_dim}) must be divisible by num_tokens ({self.num_tokens})."
            )
        self.token_dim = self.latent_dim // self.num_tokens

        self.feature_pos_emb = self.add_weight(
            name="feature_token_pos_emb",
            shape=(1, self.num_tokens, self.d_model),
            initializer="random_normal",
            trainable=True,
        )
        self.out_proj = layers.Dense(
            self.token_dim, kernel_initializer="glorot_uniform", name="tok_out_proj"
        )

        #
        tok_shape = (None, self.num_tokens, self.token_dim)
        seq_shape = (None, self.num_tokens, self.d_model)
        ffn_shape = (None, self.num_tokens, self.ff_dim)

        self.in_proj.build(tok_shape)
        try:
            self.mha.build(seq_shape, seq_shape)
        except TypeError:
            dummy = tf.zeros((1, self.num_tokens, self.d_model), dtype=tf.float32)
            self.mha(query=dummy, value=dummy, key=dummy)
        self.norm1.build(seq_shape)
        self.ffn_dense1.build(seq_shape)
        self.ffn_dense2.build(ffn_shape)
        self.norm2.build(seq_shape)
        self.out_proj.build(seq_shape)

        super().build(input_shape)

    def call(self, inputs, training=False):
        x = tf.reshape(inputs, (-1, self.num_tokens, self.token_dim))
        x = self.in_proj(x) + self.feature_pos_emb

        attn_out = self.mha(query=x, value=x, key=x, training=training)
        attn_out = self.drop1(attn_out, training=training)
        out1 = self.norm1(x + attn_out)

        ffn_out = self.ffn_dense1(out1)
        ffn_out = self.ffn_drop(ffn_out, training=training)
        ffn_out = self.ffn_dense2(ffn_out)
        ffn_out = self.drop2(ffn_out, training=training)
        out2 = self.norm2(out1 + ffn_out)

        out = self.out_proj(out2)
        return tf.reshape(out, (-1, self.latent_dim))

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "num_tokens": self.num_tokens,
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "ff_dim": self.ff_dim,
                "dropout_rate": self.dropout_rate,
            }
        )
        return cfg


@tf.keras.utils.register_keras_serializable(package="IDS")
class SamplingAndKLLayer(layers.Layer):

    def __init__(self, beta=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.beta = float(beta)

    def call(self, inputs, training=None):
        z_mean, z_log_var = inputs
        z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)
        kl = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=-1)
        )
        self.add_loss(self.beta * kl)

        if training is None:
            training = False
        if isinstance(training, bool):
            if training:
                eps = tf.random.normal(shape=tf.shape(z_mean))
                return z_mean + tf.exp(0.5 * z_log_var) * eps
            return z_mean

        eps = tf.random.normal(shape=tf.shape(z_mean))
        return tf.cond(
            tf.cast(training, tf.bool),
            lambda: z_mean + tf.exp(0.5 * z_log_var) * eps,
            lambda: z_mean,
        )

    def compute_output_shape(self, input_shape):
        return input_shape[0]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"beta": self.beta})
        return cfg


@tf.keras.utils.register_keras_serializable(package="IDS")
class HybridLoss(losses.Loss):
    """
    L_hybrid = lambda_mse * MSE + lambda_mae * MAE + lambda_cosine * CosineDistance
    Ensures numerical stability for zero-valued vectors via +eps stabilization in the denominator.
    """

    def __init__(
        self,
        lambda_mse=config.LAMBDA_MSE,
        lambda_mae=config.LAMBDA_MAE,
        lambda_cosine=config.LAMBDA_COSINE,
        eps=config.COSINE_EPS,
        name="hybrid_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.lambda_mse = float(lambda_mse)
        self.lambda_mae = float(lambda_mae)
        self.lambda_cosine = float(lambda_cosine)
        self.eps = float(eps)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        total = tf.zeros_like(tf.reduce_mean(y_true, axis=-1))
        if self.lambda_mse > 0.0:
            mse = tf.reduce_mean(tf.square(y_true - y_pred), axis=-1)
            total = total + self.lambda_mse * mse

        if self.lambda_mae > 0.0:
            mae = tf.reduce_mean(tf.abs(y_true - y_pred), axis=-1)
            total = total + self.lambda_mae * mae

        if self.lambda_cosine > 0.0:
            dot = tf.reduce_sum(y_true * y_pred, axis=-1)
            norm_true = tf.sqrt(tf.reduce_sum(tf.square(y_true), axis=-1) + self.eps)
            norm_pred = tf.sqrt(tf.reduce_sum(tf.square(y_pred), axis=-1) + self.eps)
            cos_dist = 1.0 - (dot / (norm_true * norm_pred))
            total = total + self.lambda_cosine * cos_dist

        return total

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "lambda_mse": self.lambda_mse,
                "lambda_mae": self.lambda_mae,
                "lambda_cosine": self.lambda_cosine,
                "eps": self.eps,
            }
        )
        return cfg


def build_autoencoder(
    input_dim: int,
    use_transformer: bool = True,
    dropout_rate: float = config.DROPOUT_RATE,
    name: str = "transformer_ae",
):
    inp = layers.Input(shape=(input_dim,), name="input_features")

    # Encoder
    x = layers.Dense(
        config.ENCODER_DIMS[0], activation="relu", kernel_initializer="he_normal", name="enc_dense_1"
    )(inp)
    x = layers.BatchNormalization(name="enc_bn_1")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="enc_drop_1")(x)

    x = layers.Dense(
        config.ENCODER_DIMS[1], activation="relu", kernel_initializer="he_normal", name="enc_dense_2"
    )(x)
    x = layers.BatchNormalization(name="enc_bn_2")(x)

    # Bottleneck
    z = layers.Dense(
        config.LATENT_DIM, activation="swish", kernel_initializer="he_normal", name="bottleneck"
    )(x)

    # Cross-Feature Transformer Block
    if use_transformer:
        z = CrossFeatureTransformerBlock(
            num_tokens=config.NUM_TOKENS,
            d_model=config.TOKEN_MODEL_DIM,
            num_heads=config.NUM_HEADS,
            ff_dim=config.FF_DIM,
            dropout_rate=config.ATTN_DROPOUT,
            name="cross_feature_transformer",
        )(z)

    # Decoder
    x = layers.Dense(
        config.DECODER_DIMS[0], activation="relu", kernel_initializer="he_normal", name="dec_dense_1"
    )(z)
    x = layers.BatchNormalization(name="dec_bn_1")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="dec_drop_1")(x)

    x = layers.Dense(
        config.DECODER_DIMS[1], activation="relu", kernel_initializer="he_normal", name="dec_dense_2"
    )(x)
    x = layers.BatchNormalization(name="dec_bn_2")(x)

    # Sigmoid output + Glorot/Xavier
    out = layers.Dense(
        input_dim, activation="sigmoid", kernel_initializer="glorot_uniform", name="output_recon"
    )(x)

    return models.Model(inputs=inp, outputs=out, name=name)


def build_vae(input_dim: int, dropout_rate: float = config.DROPOUT_RATE, beta: float = 1e-4):
    inp = layers.Input(shape=(input_dim,), name="input_features")

    x = layers.Dense(
        config.ENCODER_DIMS[0], activation="relu", kernel_initializer="he_normal", name="vae_enc_1"
    )(inp)
    x = layers.BatchNormalization(name="vae_bn_1")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="vae_drop_1")(x)

    x = layers.Dense(
        config.ENCODER_DIMS[1], activation="relu", kernel_initializer="he_normal", name="vae_enc_2"
    )(x)
    x = layers.BatchNormalization(name="vae_bn_2")(x)

    z_mean = layers.Dense(config.LATENT_DIM, kernel_initializer="glorot_uniform", name="z_mean")(x)
    z_log_var = layers.Dense(
        config.LATENT_DIM, kernel_initializer="glorot_uniform", name="z_log_var"
    )(x)
    z = SamplingAndKLLayer(beta=beta, name="sampling_kl")([z_mean, z_log_var])

    x = layers.Dense(
        config.DECODER_DIMS[0], activation="relu", kernel_initializer="he_normal", name="vae_dec_1"
    )(z)
    x = layers.BatchNormalization(name="vae_dec_bn_1")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="vae_dec_drop_1")(x)

    x = layers.Dense(
        config.DECODER_DIMS[1], activation="relu", kernel_initializer="he_normal", name="vae_dec_2"
    )(x)
    x = layers.BatchNormalization(name="vae_dec_bn_2")(x)

    out = layers.Dense(
        input_dim, activation="sigmoid", kernel_initializer="glorot_uniform", name="vae_out"
    )(x)

    return models.Model(inputs=inp, outputs=out, name="vae_baseline")
