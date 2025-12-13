import numpy as np
from openvino import Core, Model
from openvino import opset8 as ov


rng = np.random.default_rng(0)

def build_t1():
    v12 = ov.parameter((1, 1, 58), np.int16, name="v12_0")
    v4 = ov.parameter((1, 1, 58), np.int16, name="v4_0")
    v2 = ov.parameter((1, 2, 58), np.int16, name="v2_0")
    v0 = ov.parameter((18, 1, 58), np.int16, name="v0_0")
    v3 = ov.parameter((18, 1, 58), np.int16, name="v3_0")

    c10 = ov.constant(np.ones((16, 2, 58), dtype=np.int16), name="v10_0")
    c5 = ov.constant(np.ones((18, 38, 58), dtype=np.int16), name="v5_0")
    c6 = ov.constant(np.ones((18, 1, 58), dtype=np.int16), name="v6_0")

    v13 = ov.concat([v4, v12], axis=1)
    slice_v0 = ov.slice(
        v0,
        ov.constant(np.array([0], dtype=np.int64)),
        ov.constant(np.array([1], dtype=np.int64)),
        ov.constant(np.array([1], dtype=np.int64)),
        ov.constant(np.array([1], dtype=np.int64)),
    )
    v11 = ov.concat([v2, v13, c10], axis=0)
    v7 = ov.concat([slice_v0, v3, v11, c5, c6], axis=1)
    out = ov.reshape(v7, ov.constant(np.array([18, 43 * 58], dtype=np.int64)), special_zero=False)
    return Model([out], [v12, v4, v2, v0, v3])


def build_t2():
    v0 = ov.parameter((1, 1, 58), np.int16, name="v0_0")
    v1 = ov.parameter((1, 1, 58), np.int16, name="v1_0")
    v10 = ov.parameter((1, 2, 58), np.int16, name="v10_0")
    v12 = ov.parameter((18, 1, 58), np.int16, name="v12_0")
    v13 = ov.parameter((18, 1, 58), np.int16, name="v13_0")

    c4 = ov.constant(np.ones((18, 1, 58), dtype=np.int16), name="v4_0")
    c5 = ov.constant(np.ones((18, 38, 58), dtype=np.int16), name="v5_0")
    c6 = ov.constant(np.ones((16, 2, 58), dtype=np.int16), name="v6_0")

    v2 = ov.concat([v1, v0], axis=1)
    v3 = ov.concat([v2, v2], axis=1)
    v7 = ov.concat([v3, v3], axis=1)
    split1 = ov.split(v7, num_splits=2, axis=1)
    v8_0 = split1.output(0)
    split2 = ov.split(v8_0, num_splits=2, axis=1)
    v9_0 = split2.output(0)
    v11 = ov.concat([v10, v9_0, c6], axis=0)
    v14 = ov.slice(
        v13,
        ov.constant(np.array([0], dtype=np.int64)),
        ov.constant(np.array([1], dtype=np.int64)),
        ov.constant(np.array([1], dtype=np.int64)),
        ov.constant(np.array([1], dtype=np.int64)),
    )
    v15 = ov.concat([v14, v12, v11, c5, c4], axis=1)
    out = ov.reshape(v15, ov.constant(np.array([18, 43 * 58], dtype=np.int64)), special_zero=False)
    return Model([out], [v0, v1, v10, v12, v13])


def run_once(model_builder, feeds):
    core = Core()
    model = model_builder()
    compiled = core.compile_model(model, device_name="CPU")
    res = compiled(feeds)[compiled.outputs[0]]
    return np.array(res)


def main():
    feeds_t1 = {
        "v12_0": rng.integers(-5, 5, size=(1, 1, 58), dtype=np.int16),
        "v4_0": rng.integers(-5, 5, size=(1, 1, 58), dtype=np.int16),
        "v2_0": rng.integers(-5, 5, size=(1, 2, 58), dtype=np.int16),
        "v0_0": rng.integers(-5, 5, size=(18, 1, 58), dtype=np.int16),
        "v3_0": rng.integers(-5, 5, size=(18, 1, 58), dtype=np.int16),
    }
    feeds_t2 = {
        "v0_0": rng.integers(-5, 5, size=(1, 1, 58), dtype=np.int16),
        "v1_0": rng.integers(-5, 5, size=(1, 1, 58), dtype=np.int16),
        "v10_0": rng.integers(-5, 5, size=(1, 2, 58), dtype=np.int16),
        "v12_0": rng.integers(-5, 5, size=(18, 1, 58), dtype=np.int16),
        "v13_0": rng.integers(-5, 5, size=(18, 1, 58), dtype=np.int16),
    }

    out1 = run_once(build_t1, feeds_t1)
    out2 = run_once(build_t2, feeds_t2)



    same_shape = out1.shape == out2.shape
    same_values = np.array_equal(out1, out2)
    if same_shape:
        try:
            np.testing.assert_allclose(out1, out2, rtol=0.01, atol=0)
            print("allclose: True")
        except AssertionError:
            flat1 = out1.flatten()
            flat2 = out2.flatten()
            is_close = np.isclose(flat1, flat2, rtol=0.01, atol=0)
            mismatched = ~is_close
            mismatched_count = int(np.count_nonzero(mismatched))
            total = flat1.size
            max_abs_diff = int(np.max(np.abs(flat1 - flat2)))
            # 避免除零/无效：使用 where 版除法
            diff = np.abs(flat1.astype(np.float64) - flat2.astype(np.float64))
            rel = np.full_like(diff, np.inf, dtype=np.float64)
            np.divide(diff, flat2, out=rel, where=flat2 != 0)
            finite_rel = rel[np.isfinite(rel)]
            max_rel_diff = float(np.max(finite_rel)) if finite_rel.size > 0 else np.inf

            arr1_str = np.array2string(flat1, max_line_width=200, threshold=6, edgeitems=3)
            arr2_str = np.array2string(flat2, max_line_width=200, threshold=6, edgeitems=3)

            print("Not equal to tolerance rtol=0.01, atol=0")
            print(f"{arr1_str} != {arr2_str} at v1_0, v16_0")
            print(
                f"Mismatched elements: {mismatched_count} / {total} ({mismatched_count/total*100:.3f}%)"
            )
            print(f"Max absolute difference: {max_abs_diff}")
            print(f"Max relative difference: {max_rel_diff}")
            print(f" x: array({arr1_str}, dtype={flat1.dtype})")
            print(f" y: array({arr2_str}, dtype={flat2.dtype})")


if __name__ == "__main__":
    main()
