//! Flash Next's --kv-cache fp8 launches: nvcc 13.3 resources for every SM target, launched as their bf16 siblings.
const registry = @import("registry.zig");
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "flashnext_attn fn_attn_prep_kv8", .symbol = "fn_attn_prep_kv8", .image = "flashnext_attn", .threads = 256 }, .usage = .{
        .{ .regs = 32, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 32, .static = 1152, .bound = 256 },
        .{ .regs = 32, .static = 1152, .bound = 256 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_prep_media_kv8", .symbol = "fn_attn_prep_media_kv8", .image = "flashnext_attn", .threads = 256 }, .usage = .{
        .{ .regs = 32, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 32, .static = 1152, .bound = 256 },
        .{ .regs = 32, .static = 1152, .bound = 256 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_chunks_kv8", .symbol = "fn_attn_chunks_kv8", .image = "flashnext_attn", .threads = 128, .dynamic = 26624, .opt_in = true }, .usage = .{
        .{ .regs = 93, .static = 640, .bound = 128 },
        .{ .regs = 93, .static = 640, .bound = 128 },
        .{ .regs = 80, .static = 640, .bound = 128 },
        .{ .regs = 80, .static = 1664, .bound = 128 },
        .{ .regs = 80, .static = 1664, .bound = 128 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_fused_kv8", .symbol = "fn_attn_fused_kv8", .image = "flashnext_attn", .threads = 128, .dynamic = 26624, .opt_in = true }, .usage = .{
        .{ .regs = 128, .static = 640, .bound = 128 },
        .{ .regs = 128, .static = 640, .bound = 128 },
        .{ .regs = 138, .static = 640, .bound = 128 },
        .{ .regs = 128, .static = 1664, .bound = 128 },
        .{ .regs = 128, .static = 1664, .bound = 128 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_prep_kv8_paged", .symbol = "fn_attn_prep_kv8_paged", .image = "flashnext_attn", .threads = 256 }, .usage = .{
        .{ .regs = 32, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 34, .static = 1152, .bound = 256 },
        .{ .regs = 34, .static = 1152, .bound = 256 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_prep_media_kv8_paged", .symbol = "fn_attn_prep_media_kv8_paged", .image = "flashnext_attn", .threads = 256 }, .usage = .{
        .{ .regs = 32, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 36, .static = 128, .bound = 256 },
        .{ .regs = 34, .static = 1152, .bound = 256 },
        .{ .regs = 34, .static = 1152, .bound = 256 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_chunks_kv8_paged", .symbol = "fn_attn_chunks_kv8_paged", .image = "flashnext_attn", .threads = 128, .dynamic = 26624, .opt_in = true }, .usage = .{
        .{ .regs = 91, .static = 1024, .bound = 128 },
        .{ .regs = 91, .static = 1024, .bound = 128 },
        .{ .regs = 80, .static = 1024, .bound = 128 },
        .{ .regs = 96, .static = 2048, .bound = 128 },
        .{ .regs = 96, .static = 2048, .bound = 128 },
    } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_fused_kv8_paged", .symbol = "fn_attn_fused_kv8_paged", .image = "flashnext_attn", .threads = 128, .dynamic = 26624, .opt_in = true }, .usage = .{
        .{ .regs = 126, .static = 1024, .bound = 128 },
        .{ .regs = 126, .static = 1024, .bound = 128 },
        .{ .regs = 128, .static = 1024, .bound = 128 },
        .{ .regs = 128, .static = 2048, .bound = 128 },
        .{ .regs = 128, .static = 2048, .bound = 128 },
    } },
};
test "Flash Next kv8 launches: measured resources satisfy every SM launch limit" {
    const t = @import("std").testing;
    for (records) |r| {
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
        for (r.usage) |u| {
            try t.expect(u.regs > 0);
            try t.expectEqual(r.launch.threads, u.bound);
        }
    }
}
