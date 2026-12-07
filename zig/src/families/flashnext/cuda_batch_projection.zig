//! Projection lanes, including a block-FP8 projection's exact BF16 tail copy.
const tiles = @import("cuda_tiles.zig");
const ops = @import("cuda_batch_ops.zig");
const hc = @import("cuda_batch_hc.zig");
const Q4 = @import("cuda_projection.zig").Projection;

pub fn lane(self: anytype, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
    // INT4-AutoRound's GPTQ int4 head: fn_int4.cu's dense rows
    if (w.int4) |m4| {
        if (sk != 1) return error.UnexpectedTensor;
        try @import("cuda").int4.dense(&self.k.int4, self.stream, x, w.k, m4, out, false, m);
        return 1;
    }
    if (w.tail) |t| {
        // the FP8G rows over the whole output, its zero rows where the tail goes, then the tail copied in
        if (sk != 1 or self.s.tail == 0) return error.UnexpectedTensor;
        const used = try tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk, tiles.reducedOk(self.tri));
        if (used != 1) return error.UnexpectedTensor;
        try self.k.nativeMatmul(self.stream, x, w.k, m, t.native, self.s.tail, self.s.native_part, .bf16);
        try ops.copyCols(self.k, self.stream, self.s.tail, t.n, out + t.at * 2, w.n, t.n, m);
        return 1;
    }
    if (w.isSplitParts()) return hc.laneParts(self, x, w, out, m, sk);
    return tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk, tiles.reducedOk(self.tri));
}
