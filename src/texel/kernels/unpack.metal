uint index = thread_position_in_grid.x;
uint row = 4 * (index / (Columns / 4));
uint column = index % (Columns / 4);
Panel panel = decode_panel(payload, literals, index, Rows * Columns / 4, Base);
for (uint i = 0; i < 4; ++i) {
    ((device ushort4*)out)[(row + i) * (Columns / 4) + column] = panel.rows[i];
}
