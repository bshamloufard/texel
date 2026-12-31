uint thread_id = thread_position_in_grid.x;
uint lane = thread_id % 32;
uint group = thread_id / 32;
float sums[4] = {};

for (uint column = lane; column < Columns / 4; column += 32) {
    uint index = group * (Columns / 4) + column;
    Panel panel = decode_panel(payload, literals, index, Rows * Columns / 4, Base);
    ushort4 bits = ((const device ushort4*)vector)[column];
    float4 values = as_type<float4>(uint4(bits) << 16);

    #pragma clang loop unroll(full)
    for (uint row = 0; row < 4; ++row) {
        float4 weights = as_type<float4>(uint4(panel.rows[row]) << 16);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            sums[row] += weights[i] * values[i];
        }
    }
}

#pragma clang loop unroll(full)
for (uint row = 0; row < 4; ++row) {
    #pragma clang loop unroll(full)
    for (ushort shift = 16; shift > 0; shift >>= 1) {
        sums[row] += simd_shuffle_down(sums[row], shift);
    }
    if (lane == 0) {
        uint index = 4 * group + row;
        #ifdef HAS_BIAS
        sums[row] += float(bias[index]);
        #endif
        out[index] = bfloat(sums[row]);
    }
}
