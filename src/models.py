"""Model architectures (Keras 3). Every builder takes a hyper-parameter dict
`hp` and the pretrained embedding matrix, and returns an *uncompiled* model.

All four share the same front end:
    token ids -> Embedding (initialised from Word2Vec, frozen at first)
              -> SpatialDropout1D
and the same head:
    -> Dense(ReLU) -> Dropout -> Dense(1, sigmoid)
"""
from __future__ import annotations

import keras
from keras import layers, ops, regularizers


# --------------------------------------------------------------------------- #
# shared building blocks
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable()
class MaskedPooling(layers.Layer):
    """Concatenate masked mean- and max-pooling over time.
    Padding positions (token id 0) are excluded from both."""

    def call(self, seq, ids, mask=None):  # Keras mask unused: padding derived from ids
        mask = ops.cast(ops.not_equal(ids, 0), seq.dtype)[..., None]  # (B,T,1)
        mean = ops.sum(seq * mask, axis=1) / ops.maximum(ops.sum(mask, axis=1), 1.0)
        mx = ops.max(seq + (mask - 1.0) * 1e9, axis=1)
        return ops.concatenate([mean, mx], axis=-1)


@keras.saving.register_keras_serializable()
class PositionalEmbedding(layers.Layer):
    """Learned absolute position embeddings added to the token vectors."""

    def __init__(self, max_len, dim, **kw):
        super().__init__(**kw)
        self.max_len, self.dim = max_len, dim
        self.pos = layers.Embedding(max_len, dim)

    def call(self, x):
        positions = ops.arange(0, ops.shape(x)[1])
        return x + self.pos(positions)[None, ...]

    def get_config(self):
        return {**super().get_config(), "max_len": self.max_len, "dim": self.dim}


def embedding_layer(emb_matrix, mask_zero=False):
    vocab, dim = emb_matrix.shape
    return layers.Embedding(
        vocab, dim,
        embeddings_initializer=keras.initializers.Constant(emb_matrix),
        trainable=False,          # phase 1: frozen; unfrozen in phase 2 (fine-tuning)
        mask_zero=mask_zero,
        name="w2v_embedding",
    )


def head(x, hp):
    reg = regularizers.l2(hp["l2"]) if hp.get("l2") else None
    x = layers.Dense(hp["dense_units"], activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(hp["dropout"])(x)
    return layers.Dense(1, activation="sigmoid", dtype="float32", name="prob_positive")(x)


# --------------------------------------------------------------------------- #
# 1) & 2) recurrent models: stacked bidirectional LSTM / GRU
# --------------------------------------------------------------------------- #
def build_rnn(hp, emb_matrix, max_len, cell="lstm"):
    Cell = {"lstm": layers.LSTM, "gru": layers.GRU}[cell]
    ids = keras.Input((max_len,), dtype="int32", name="token_ids")
    # Sequences are LEFT-padded, so the forward pass reads the real tokens last
    # and the backward pass reads them first; padding positions are then
    # excluded explicitly in MaskedPooling (Keras' implicit mask is not
    # propagated through Bidirectional in Keras 3.16, so we don't rely on it).
    x = embedding_layer(emb_matrix)(ids)
    x = layers.SpatialDropout1D(hp["spatial_dropout"])(x)
    for i in range(hp["rnn_layers"]):
        x = layers.Bidirectional(
            Cell(hp["rnn_units"], return_sequences=True,
                 kernel_regularizer=regularizers.l2(hp["l2"]) if hp.get("l2") else None),
            name=f"bi{cell}_{i + 1}",
        )(x)
        if i < hp["rnn_layers"] - 1:
            x = layers.Dropout(hp["dropout"])(x)
    x = MaskedPooling(name="masked_mean_max_pool")(x, ids)
    return keras.Model(ids, head(x, hp), name=f"bi{cell}")


def build_lstm(hp, emb, max_len):
    return build_rnn(hp, emb, max_len, "lstm")


def build_gru(hp, emb, max_len):
    return build_rnn(hp, emb, max_len, "gru")


# --------------------------------------------------------------------------- #
# 3) 1D CNN: multi-kernel (n-gram) convolutions, Kim (2014) style
# --------------------------------------------------------------------------- #
def build_cnn(hp, emb_matrix, max_len):
    ids = keras.Input((max_len,), dtype="int32", name="token_ids")
    x = embedding_layer(emb_matrix)(ids)
    x = layers.SpatialDropout1D(hp["spatial_dropout"])(x)
    reg = regularizers.l2(hp["l2"]) if hp.get("l2") else None
    branches = []
    for k in hp["kernel_sizes"]:
        b = layers.Conv1D(hp["filters"], k, padding="same", use_bias=False,
                          kernel_regularizer=reg, name=f"conv_k{k}")(x)
        b = layers.BatchNormalization(name=f"bn_k{k}")(b)
        b = layers.Activation("relu")(b)
        if hp.get("conv_layers", 1) == 2:   # optional second conv on top
            b = layers.MaxPooling1D(2)(b)
            b = layers.Conv1D(hp["filters"], k, padding="same", use_bias=False,
                              kernel_regularizer=reg, name=f"conv2_k{k}")(b)
            b = layers.BatchNormalization()(b)
            b = layers.Activation("relu")(b)
        branches.append(layers.GlobalMaxPooling1D(name=f"maxpool_k{k}")(b))
    x = layers.Concatenate()(branches) if len(branches) > 1 else branches[0]
    x = layers.Dropout(hp["dropout"])(x)
    return keras.Model(ids, head(x, hp), name="cnn1d")


# --------------------------------------------------------------------------- #
# 4) Transformer encoder
# --------------------------------------------------------------------------- #
def transformer_block(x, attn_mask, hp, i):
    d = hp["d_model"]
    # pre-LayerNorm variant: more stable to train than post-LN
    h = layers.LayerNormalization(epsilon=1e-6, name=f"ln1_{i}")(x)
    h = layers.MultiHeadAttention(hp["num_heads"], key_dim=d // hp["num_heads"],
                                  dropout=hp["attn_dropout"], name=f"mha_{i}")(
        h, h, attention_mask=attn_mask)
    x = layers.Add()([x, layers.Dropout(hp["dropout"])(h)])
    h = layers.LayerNormalization(epsilon=1e-6, name=f"ln2_{i}")(x)
    h = layers.Dense(hp["ff_dim"], activation="gelu", name=f"ffn1_{i}")(h)
    h = layers.Dropout(hp["dropout"])(h)
    h = layers.Dense(d, name=f"ffn2_{i}")(h)
    return layers.Add()([x, h])


def build_transformer(hp, emb_matrix, max_len):
    ids = keras.Input((max_len,), dtype="int32", name="token_ids")
    x = embedding_layer(emb_matrix)(ids)
    x = layers.SpatialDropout1D(hp["spatial_dropout"])(x)
    x = layers.Dense(hp["d_model"], name="proj_to_d_model")(x)   # 300 -> d_model
    x = PositionalEmbedding(max_len, hp["d_model"], name="pos_embedding")(x)
    # (B, 1, T) mask -> padding keys are ignored by every query
    attn_mask = layers.Lambda(lambda t: ops.expand_dims(ops.not_equal(t, 0), 1),
                              name="padding_mask")(ids)
    for i in range(hp["num_blocks"]):
        x = transformer_block(x, attn_mask, hp, i)
    x = layers.LayerNormalization(epsilon=1e-6, name="ln_final")(x)
    x = MaskedPooling(name="masked_mean_max_pool")(x, ids)
    return keras.Model(ids, head(x, hp), name="transformer")


BUILDERS = {"lstm": build_lstm, "gru": build_gru, "cnn": build_cnn, "transformer": build_transformer}
