uint index = thread_position_in_grid.x;
uint column = index % (Columns / 4);
auto id = ids[index / (Columns / 4)];
uint row = id < 0 ? id + Rows : id;
device ushort4* output = (device ushort4*)out;
if (row >= Rows) {
    output[index] = ushort4(0);
    return;
}

uint tile = (row / 4) * (Columns / 4) + column;
Panel panel = decode_panel(payload, literals, tile, Rows * Columns / 4, Base);
output[index] = panel.rows[row % 4];
