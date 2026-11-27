#[compute]
#version 450

// Steam Deck RDNA 2 tuned: 64 threads = 1 full Wave64 / 2 Wave32s
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer CellHeadBuffer {
    int cell_head[];
};

layout(push_constant, std430) uniform Params {
    uint table_size;
    uint pad0;
    uint pad1;
    uint pad2;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= pc.table_size) return;
    cell_head[idx] = -1;
}
