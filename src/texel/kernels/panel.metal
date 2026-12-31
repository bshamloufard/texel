struct Panel {
    ushort4 rows[4];
};

inline Panel decode_panel(const device uint* payload, const device ushort* literals,
                          uint index, uint tag_offset, ushort base) {
    uint4 low = ((const device uint4*)payload)[index];
    uint2 tags = ((const device uint2*)(payload + tag_offset))[index];
    Panel panel;
    #pragma clang loop unroll(full)
    for (uint pair = 0; pair < 2; ++pair) {
        uint first = 2 * pair;
        if (tags[pair] == 0) {
            const device ushort4* words = (const device ushort4*)literals + 2 * low[first];
            panel.rows[first] = words[0];
            panel.rows[first + 1] = words[1];
            continue;
        }

        ushort4 codes = ushort4(as_type<uchar4>(tags[pair]));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            ushort4 code = codes >> (4 * i);
            ushort4 sign = (code & 8) << 12;
            ushort4 exponent = ((code & 7) + base) << 8;
            ushort4 bytes = ushort4(as_type<uchar4>(low[first + i]));
            panel.rows[first + i] = sign | exponent | bytes;
        }
    }
    return panel;
}
