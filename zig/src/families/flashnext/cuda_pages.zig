//! Flash Next's attention caches as pages: per attention layer, keys, values, indexer keys, then pooled rows.

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Pg = @import("cuda_glue.zig").Pg;
const kvf = @import("cuda_kv.zig");
const Kv = kvf.Kv;

const index_row = wt.index_dim * 2;
const ratio = wt.index_ratio;

pub const Part = enum { key, value, index, pooled };

/// The format of attention layer `layer`'s rows in pages of format `kv`: the model's layers in it, the head's bf16.
pub fn layerKv(kv: Kv, layer: usize) Kv {
    return if (layer < wt.attn_n) kv else .bf16;
}

/// Bytes one row of `part` takes in format `kv`: a position's (a block's for pooled).
pub fn rowBytes(kv: Kv, part: Part) usize {
    return switch (part) {
        .key => kv.keyRow(.full),
        .value => kv.valueRow(.full),
        .index, .pooled => index_row,
    };
}

/// Rows of `part` a page of `tokens` positions holds.
pub fn rows(part: Part, tokens: usize) usize {
    return if (part == .pooled) tokens / ratio else tokens;
}

/// Bytes one attention layer's share of a page takes in format `kv`.
pub fn layerBytes(kv: Kv, tokens: usize) usize {
    return tokens * kv.position(.full) + tokens / ratio * index_row;
}

/// Bytes a page of the model's attention layers takes.
pub fn pageBytes(kv: Kv, tokens: usize) usize {
    return pageBytesOf(kv, tokens, wt.attn_n);
}

/// Bytes a page of `layers` attention layers takes (the model's, and the MTP head's cache when it drafts).
pub fn pageBytesOf(kv: Kv, tokens: usize, layers: usize) usize {
    const model = @min(layers, wt.attn_n);
    return model * layerBytes(kv, tokens) + (layers - model) * layerBytes(.bf16, tokens);
}

/// Where `part` of attention layer `layer` starts inside a page of format `kv`.
pub fn offset(kv: Kv, tokens: usize, layer: usize, part: Part) usize {
    const f = layerKv(kv, layer);
    return pageBytesOf(kv, tokens, layer) + switch (part) {
        .key => 0,
        .value => tokens * f.keyRow(.full),
        .index => tokens * f.kvRow(.full),
        .pooled => tokens * f.position(.full),
    };
}

/// A page size the kernels take: whole blocks of the indexer's ratio.
pub fn valid(tokens: usize) bool {
    return tokens > 0 and tokens <= wt.window and tokens <= std.math.maxInt(c_int) and tokens % ratio == 0;
}

/// TF_FLASHNEXT_KV_PAGE_TEST=n: each stream's caches read through reversed n-position pages; 0 when unset or blank.
pub fn pageTest() !usize {
    const n = (try @import("sys").environment.read(?usize, "TF_FLASHNEXT_KV_PAGE_TEST", null)) orelse return 0;
    if (!valid(n)) return error.BadFlashNextPageTest;
    return n;
}

/// A bounded diagnostic allocation: the padded arena, table, and their combined device charge.
pub const Layout = struct { pages: usize, arena: usize, table: usize, total: usize };

pub fn checkedLayout(kv: Kv, cap: usize, tokens: usize) !Layout {
    if (cap == 0 or cap > wt.window or !valid(tokens)) return error.BadFlashNextPageTest;
    const n = cap / tokens + @intFromBool(cap % tokens != 0);
    if (n > std.math.maxInt(c_int)) return error.BadFlashNextPageTest;
    const stride = std.math.mul(usize, tokens, wt.attn_n * (kv.position(.full) + index_row / ratio)) catch return error.BadFlashNextPageTest;
    const arena = std.math.mul(usize, n, stride) catch return error.BadFlashNextPageTest;
    const table = std.math.mul(usize, n, @sizeOf(u32)) catch return error.BadFlashNextPageTest;
    if (arena / 2 > std.math.maxInt(i64)) return error.BadFlashNextPageTest;
    const total = std.math.add(usize, arena, table) catch return error.BadFlashNextPageTest;
    return .{ .pages = n, .arena = arena, .table = table, .total = total };
}

/// One stream's pages: page i of its positions at `base` + ids[i] pages.
pub const Paged = struct {
    /// Where page 0 of the arena starts.
    base: u64,
    /// The stream's table on the device, an int a page (`ids` uploaded).
    table: cuda.DeviceBuffer,
    ids: []u32,
    /// Positions a page holds.
    tokens: usize,
    /// The paged state owns `ids` (the page test's); a pool's lane maps its lease's.
    own_ids: bool = true,
    /// The page test's own arena.
    arena: ?cuda.DeviceBuffer = null,
    /// Attention layers a page holds: the model's, and the MTP head's after them in a pool's pages.
    layers: usize = wt.attn_n,
    /// The format of the model's layers' rows (the engine's --kv-cache).
    kv: Kv = .bf16,
    stream: ?cuda.Stream = null,

    pub fn pg(p: *const Paged) Pg {
        return .{ .pt = p.table.ptr, .ps = @intCast(pageBytesOf(p.kv, p.tokens, p.layers) / 2), .ptok = @intCast(p.tokens) };
    }

    /// `part` of attention layer `layer` in page 0: the cache pointer a kernel takes beside pg().
    pub fn at(p: *const Paged, layer: usize, part: Part) u64 {
        return p.base + offset(p.kv, p.tokens, layer, part);
    }

    /// Bytes a row of `part` of attention layer `layer` takes in these pages.
    pub fn rowBytesAt(p: *const Paged, layer: usize, part: Part) usize {
        return rowBytes(layerKv(p.kv, layer), part);
    }

    /// Byte address of row `row` of `part` of `layer` (a position, or a block for pooled).
    pub fn rowAt(p: *const Paged, layer: usize, part: Part, row: usize) u64 {
        const per = rows(part, p.tokens);
        return p.base + @as(u64, p.ids[row / per]) * pageBytesOf(p.kv, p.tokens, p.layers) + offset(p.kv, p.tokens, layer, part) + (row % per) * p.rowBytesAt(layer, part);
    }

    /// Borrowed views of each attention layer's `part` in page 0 (what kc, vc, ikc and pooled hold when paged).
    pub fn views(p: *const Paged, gpa: std.mem.Allocator, d: *const cuda.Driver, part: Part) ![]cuda.DeviceBuffer {
        const out = try gpa.alloc(cuda.DeviceBuffer, wt.attn_n);
        for (out, 0..) |*b, layer| b.* = .{ .d = d, .ptr = p.at(layer, part), .len = 0, .borrowed = true };
        return out;
    }

    pub fn deinit(p: *Paged, gpa: std.mem.Allocator) void {
        if (p.stream) |stream| cuda.completion.drain(p.table.d, stream, "diagnostic pages did not drain");
        p.table.free();
        if (p.own_ids) gpa.free(p.ids);
        if (p.arena) |*a| a.free();
    }
};

/// The page test's zeroed pages of format `kv` for `cap` positions in one buffer, in reverse order.
pub fn testPages(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, kv: Kv, cap: usize, tokens: usize) !Paged {
    const layout = try checkedLayout(kv, cap, tokens);
    const n = layout.pages;
    var arena = try cuda.DeviceBuffer.alloc(d, layout.arena);
    errdefer arena.free();
    const ids = try gpa.alloc(u32, n);
    errdefer gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(n - 1 - i);
    var table = try cuda.DeviceBuffer.alloc(d, layout.table);
    errdefer table.free();
    errdefer cuda.completion.drain(d, stream, "diagnostic page construction did not drain");
    try arena.fill8(0, stream.handle);
    try d.check(d.api.cuMemcpyHtoDAsync_v2(table.ptr, ids.ptr, layout.table, stream.handle), "cuMemcpyHtoDAsync");
    try stream.synchronize();
    return .{ .base = arena.ptr, .table = table, .ids = ids, .tokens = tokens, .arena = arena, .kv = kv, .stream = stream };
}

test "a page's parts tile it in order and pooled rows follow their positions' page" {
    const t = 16;
    const kv_row = rowBytes(.bf16, .key);
    try std.testing.expectEqual(@as(usize, 0), offset(.bf16, t, 0, .key));
    try std.testing.expectEqual(t * kv_row, offset(.bf16, t, 0, .value));
    try std.testing.expectEqual(offset(.bf16, t, 0, .pooled) + t / ratio * index_row, offset(.bf16, t, 1, .key));
    try std.testing.expectEqual(pageBytes(.bf16, t), offset(.bf16, t, wt.attn_n - 1, .pooled) + t / ratio * index_row);
    try std.testing.expect(!valid(6) and valid(8) and !valid(0));
    var ids = [_]u32{ 2, 0, 1 };
    const p: Paged = .{ .base = 1 << 20, .table = .{ .d = undefined, .ptr = 0, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t };
    // position 17 is page 1 (id 0) row 1; block 5 (positions 20..23) is page 1 row 1 of the pooled rows
    try std.testing.expectEqual(p.base + offset(.bf16, t, 3, .value) + kv_row, p.rowAt(3, .value, 17));
    try std.testing.expectEqual(p.base + offset(.bf16, t, 3, .pooled) + index_row, p.rowAt(3, .pooled, 5));
    try std.testing.expectEqual(p.base + 2 * pageBytes(.bf16, t) + offset(.bf16, t, 0, .index), p.rowAt(0, .index, 0));
}

test "fp8 pages: 544-byte key and 512-byte value rows in the model's layers, the head's layer bf16 after them" {
    const t = 16;
    try std.testing.expectEqual(@as(usize, 2 * kvf.key_stride), rowBytes(.fp8, .key));
    try std.testing.expectEqual(t * (544 + 512 + 256) + t / ratio * index_row, layerBytes(.fp8, t));
    try std.testing.expectEqual(t * 544, offset(.fp8, t, 0, .value));
    try std.testing.expectEqual(t * 1056, offset(.fp8, t, 0, .index));
    try std.testing.expectEqual(t * 1312, offset(.fp8, t, 0, .pooled));
    try std.testing.expectEqual(layerBytes(.fp8, t), offset(.fp8, t, 1, .key));
    // the head's layer starts after the model's twelve and keeps 1,024-byte bf16 rows
    const head = offset(.fp8, t, wt.attn_n, .key);
    try std.testing.expectEqual(wt.attn_n * layerBytes(.fp8, t), head);
    try std.testing.expectEqual(head + t * 1024, offset(.fp8, t, wt.attn_n, .value));
    try std.testing.expectEqual(pageBytesOf(.fp8, t, wt.attn_n + 1), offset(.fp8, t, wt.attn_n, .pooled) + t / ratio * index_row);
    // a token's share of a pool page: 18,880 bytes with the head against 30,784 bf16 (cuda_kv.zig's figures)
    try std.testing.expectEqual(@as(usize, 18880), pageBytesOf(.fp8, 4096, wt.attn_n + 1) / 4096);
    try std.testing.expectEqual(@as(usize, 30784), pageBytesOf(.bf16, 4096, wt.attn_n + 1) / 4096);
    // every part of every layer starts 16-byte aligned: the kernels read a row in 16-byte words
    for (0..wt.attn_n + 1) |layer| for (std.enums.values(Part)) |part| {
        try std.testing.expectEqual(@as(usize, 0), offset(.fp8, t, layer, part) % 16);
    };
    var ids = [_]u32{ 2, 0, 1 };
    const p: Paged = .{ .base = 1 << 20, .table = .{ .d = undefined, .ptr = 0, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t, .layers = wt.attn_n + 1, .kv = .fp8 };
    const page = pageBytesOf(.fp8, t, wt.attn_n + 1);
    try std.testing.expectEqual(p.base + offset(.fp8, t, 3, .key) + 544, p.rowAt(3, .key, 17)); // page 1 is id 0
    try std.testing.expectEqual(p.base + 2 * page + offset(.fp8, t, 5, .value) + 3 * 512, p.rowAt(5, .value, 3));
    try std.testing.expectEqual(p.base + page + offset(.fp8, t, wt.attn_n, .value) + 2 * 1024, p.rowAt(wt.attn_n, .value, 34));
    const g = p.pg();
    try std.testing.expectEqual(page / 2, @as(usize, @intCast(g.ps)));
    // the kernels' address of position `pos`, KV head `hk`: page 0's part, the page's start, then the slot in the page
    for ([_]usize{ 0, 5, 15, 16, 17, 33, 47 }) |pos| for (0..wt.kv_heads) |hk| {
        const page_at = @as(u64, ids[pos / t]) * 2 * @as(u64, @intCast(g.ps));
        const slot = (pos % @as(usize, @intCast(g.ptok))) * wt.kv_heads + hk;
        try std.testing.expectEqual(p.rowAt(4, .key, pos) + hk * kvf.key_stride, p.at(4, .key) + page_at + slot * kvf.key_stride);
        try std.testing.expectEqual(p.rowAt(4, .value, pos) + hk * wt.head_dim, p.at(4, .value) + page_at + slot * wt.head_dim);
        // the scales sit after the key row's codes, in the same page
        try std.testing.expectEqual(p.rowAt(4, .key, pos) + hk * kvf.key_stride + kvf.value_scale_at, p.at(4, .key) + page_at + slot * kvf.key_stride + wt.head_dim + 4);
    };
    try std.testing.expectEqual(p.rowAt(4, .key, 32) + page, p.rowAt(4, .key, 0)); // ids 2 then 1: one page apart
}

test "blank TF_FLASHNEXT_KV_PAGE_TEST: unset, empty or whitespace-only text reads 0 pages, a size keeps its meaning" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_FLASHNEXT_KV_PAGE_TEST";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try t.expectEqual(@as(usize, 0), try pageTest());
    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(@as(usize, 0), try pageTest());
    }
    try t.expectEqual(@as(c_int, 0), env.setenv(name, "8", 1));
    try t.expectEqual(@as(usize, 8), try pageTest());
}

test {
    _ = @import("cuda_page_test_safety.zig");
}
