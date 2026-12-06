"""dfkv peer transfer engine for SGLang prefill/decode disaggregation.

`DfkvTransferEngine` implements SGLang's `KVTransferEngine` contract on top of
libdfkv's peer transfer engine (src/xfer). Select it with
`SGLANG_MOONCAKE_TRANSFER_ENGINE=dfkv` and `boot/` on PYTHONPATH; SGLang's
Mooncake PD protocol (`--disaggregation-transfer-backend mooncake`) then runs
unchanged on the dfkv data path. See README.md.
"""

__all__ = ["DfkvTransferEngine", "load_library"]


def __getattr__(name):
    # Lazy: the import hook runs at interpreter start-up and must not pull in
    # numpy or libdfkv before SGLang asks for an engine.
    if name in __all__:
        from dfkv_pd import engine

        return getattr(engine, name)
    raise AttributeError(name)
