import os, cProfile, pstats, io
if __name__ == "__main__":
    os.environ.setdefault("MLFRAME_SKIP_NUMBA_PREWARM", "1")
    import scipy.stats  # noqa: F401  (ABI-order: import before mlframe to avoid native segfault on py3.14)
    import numba  # noqa: F401
    from mlframe.preprocessing.cleaning import is_variable_truly_continuous

    from mlframe.preprocessing._benchmarks._nunique_bench_shared import make_nunique_columns

    cols = make_nunique_columns(200000, seed=0)
    for v in cols.values():
        is_variable_truly_continuous(values=v, use_quantile=0.1)

    pr = cProfile.Profile()
    pr.enable()
    for _ in range(20):
        for v in cols.values():
            is_variable_truly_continuous(values=v, use_quantile=0.1)
    pr.disable()
    st = pstats.Stats(pr, stream=(s := io.StringIO()))
    st.sort_stats("tottime").print_stats(25)
    print(s.getvalue())
