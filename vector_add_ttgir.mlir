// ============================================================
// Vector Add TTGIR（Triton GPU IR）
// 由以下 TTIR 转换而来（BLOCK_SIZE = 256）：
//
//   tt.func @add_kernel(%A, %B, %C: !tt.ptr<f32>, %N: i32) {
//     %pid  = tt.get_program_id x
//     %off  = pid * 256
//     %idx  = [off, off+1, ..., off+255]
//     %mask = idx < N
//     %a    = tt.load  A[idx], mask
//     %b    = tt.load  B[idx], mask
//     %c    = a + b
//            tt.store C[idx], c, mask
//   }
//
// 目标架构：sm_80（Ampere），BLOCK_SIZE=256
// 线程配置：4 warps × 32 threads = 128 threads/CTA
//            每线程负责 256/128 = 2 个 f32 元素
//
// 转换说明（TTIR → TTGIR 的核心变化）：
//   1. 补全 TTIR 中简写的 load/store 语义：
//      tt.load ptr+idx,mask → tt.splat(ptr) + tt.addptr + tt.load
//   2. 所有 tensor 类型附加 #blocked Layout 标注
//   3. 增加 module 级 GPU 资源属性
//   4. tt.load/store 参数改为"指针 tensor"而非"基指针+偏移"
// ============================================================

// ----- Layout 定义 -----------------------------------------
// #blocked：描述 256 个 f32 元素如何分配到 128 个线程
//   sizePerThread = [2]  → 每线程负责 2 个连续 f32（64-bit 向量加载）
//   threadsPerWarp = [32] → 标准 warp 大小
//   warpsPerCTA = [4]    → 4 个 warp/block
//   order = [0]          → 沿 dim-0 连续分布
// 验证：2 × 32 × 4 = 256 ✓（恰好覆盖 BLOCK_SIZE=256）
#blocked = #triton_gpu.blocked<{
    sizePerThread = [2],
    threadsPerWarp = [32],
    warpsPerCTA = [4],
    order = [0]
}>

// ----- 模块级 GPU 资源声明 ----------------------------------
module attributes {
    "triton_gpu.num-ctas"         = 1  : i32,  // 单 CTA 模式（非 Hopper 集群）
    "triton_gpu.num-warps"        = 4  : i32,  // 每 block 4 个 warp = 128 线程
    triton_gpu.target             = "cuda:80", // Ampere (sm_80)
    "triton_gpu.threads-per-warp" = 32 : i32
} {

  // ===========================================================
  // Kernel 函数：add_kernel
  // 参数对齐属性 tt.divisibility=16 表示指针 16 字节对齐
  //   → 允许编译器生成 ld.global.v2.f32（64-bit 向量加载）
  // ===========================================================
  tt.func public @add_kernel(
      %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},  // A 基指针
      %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},  // B 基指针
      %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},  // C 基指针
      %arg3: i32          {tt.divisibility = 16 : i32}   // N（元素总数）
  ) attributes {noinline = false} {

    // ----------------------------------------------------------
    // 步骤 1：计算当前 CTA 负责的起始偏移量（标量计算）
    // 与 TTIR 完全相同，标量部分无 Layout 标注
    // ----------------------------------------------------------

    // BLOCK_SIZE 常量：256
    %c256_i32 = arith.constant 256 : i32

    // tt.get_program_id x：获取当前 CTA 在 x 维度的块 ID（pid）
    // 对应 Python: pid = tl.program_id(axis=0)
    // 范围：[0, ceil(N/256))，每个 CTA 处理 256 个元素
    %0 = tt.get_program_id x : i32

    // 计算块起始偏移：off = pid × 256
    // 对应 Python: block_start = pid * BLOCK_SIZE
    %1 = arith.muli %0, %c256_i32 : i32

    // ----------------------------------------------------------
    // 步骤 2：构造偏移索引 tensor（携带 #blocked Layout）
    // ----------------------------------------------------------

    // tt.make_range：构造 [0, 256) 范围，结果携带 #blocked Layout
    // 每个线程持有 2 个连续整数（sizePerThread=2）：
    //   thread 0 of warp 0 → [0, 1]
    //   thread 1 of warp 0 → [2, 3]
    //   ...
    //   thread 31 of warp 3 → [254, 255]
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32}
        : tensor<256xi32, #blocked>

    // tt.splat：将标量 off 广播为 256 长度的 tensor
    // 结果：[off, off, ..., off]（256 个相同值），携带 #blocked Layout
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked>

    // 元素级加法：idx[i] = off + i，即全局偏移索引
    // 对应 Python: offsets = block_start + tl.arange(0, BLOCK_SIZE)
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked>

    // ----------------------------------------------------------
    // 步骤 3：构造边界掩码（#blocked Layout）
    // ----------------------------------------------------------

    // 将 N 广播为 256 长度 tensor，用于逐元素比较
    %5 = tt.splat %arg3 : i32 -> tensor<256xi32, #blocked>

    // 逐元素比较：mask[i] = (idx[i] < N)
    // 结果：tensor<256xi1, #blocked>，每线程持有 2 个 bool 值
    // 对应 Python: mask = offsets < n_elements
    %6 = arith.cmpi slt, %4, %5 : tensor<256xi32, #blocked>

    // ----------------------------------------------------------
    // 步骤 4：构造 A 的指针 tensor 并加载（关键：TTIR 简写展开）
    //
    // TTIR 原始写法（简化/不规范）：
    //   %a = tt.load %A, %idx, %mask
    //
    // TTGIR 正确展开（tt.load 接受"指针 tensor"而非"基指针+偏移"）：
    //   Step 4a: tt.splat 将基指针广播为指针 tensor
    //   Step 4b: tt.addptr 指针 + 偏移 → 最终地址指针 tensor
    //   Step 4c: tt.load 从指针 tensor 批量加载
    // ----------------------------------------------------------

    // 4a. tt.splat：将 A 基指针广播为 256 个指针的 tensor
    //     结果：每个元素均指向 A[0]，#blocked Layout
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>

    // 4b. tt.addptr：指针算术，ptr_A[i] = A + idx[i]（字节偏移自动按 sizeof(f32)=4 计算）
    //     结果：tensor 中第 i 个指针指向 A[idx[i]] = A[off+i]
    %8 = tt.addptr %7, %4
        : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>

    // 4c. tt.load：带掩码的批量全局内存加载
    //     每线程执行 1 条 ld.global.v2.f32（加载 2 个 f32 = 64-bit）
    //     mask=%6 控制边界：mask[i]=false 时加载 0.0（或保持 undef）
    //     对应 Python: a = tl.load(a_ptr + offsets, mask=mask)
    //
    //     PTX 展开（每线程）：
    //       @%p0 ld.global.v2.b32 {%r1, %r2}, [%rd_a + thread_byte_off]
    //       (@!%p0 mov.b32 %r1, 0)  // mask=false 时填 0
    %9 = tt.load %8, %6 : tensor<256x!tt.ptr<f32>, #blocked>

    // ----------------------------------------------------------
    // 步骤 5：构造 B 的指针 tensor 并加载（与 A 完全对称）
    // ----------------------------------------------------------

    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %11 = tt.addptr %10, %4
        : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    // 加载 B[off : off+256]，带掩码，每线程加载 2 个 f32
    %12 = tt.load %11, %6 : tensor<256x!tt.ptr<f32>, #blocked>

    // ----------------------------------------------------------
    // 步骤 6：元素级浮点加法（#blocked Layout）
    // ----------------------------------------------------------

    // arith.addf：逐元素 f32 加法，每线程对其持有的 2 个 f32 做加法
    // 展开为 2 条独立的 fadd.f32 寄存器指令（per thread）：
    //   %f3 = add.f32 %f1, %f2   ; 第 1 个元素
    //   %f4 = add.f32 %f1, %f2   ; 第 2 个元素
    // 对应 Python: c = a + b
    %13 = arith.addf %9, %12 : tensor<256xf32, #blocked>

    // ----------------------------------------------------------
    // 步骤 7：构造 C 的指针 tensor 并写回（关键：TTIR 简写展开）
    //
    // TTIR 原始写法（简化/不规范）：
    //   tt.store %C, %idx, %c, %mask
    //
    // TTGIR 正确展开：同 load，先构造指针 tensor，再 tt.store
    // ----------------------------------------------------------

    // 7a. 广播 C 基指针
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>

    // 7b. 指针算术：ptr_C[i] = C + idx[i]
    %15 = tt.addptr %14, %4
        : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>

    // 7c. tt.store：带掩码的批量全局内存写回
    //     每线程执行 1 条 st.global.v2.f32（写 2 个 f32 = 64-bit）
    //     mask=%6 控制边界：mask[i]=false 时跳过写入
    //     对应 Python: tl.store(output_ptr + offsets, output, mask=mask)
    //
    //     PTX 展开（每线程）：
    //       @%p0 st.global.v2.b32 [%rd_c + thread_byte_off], {%r3, %r4}
    tt.store %15, %13, %6 : tensor<256x!tt.ptr<f32>, #blocked>

    tt.return
  } // end tt.func

} // end module

// ============================================================
// TTIR → TTGIR 转换总结（以本 add_kernel 为例）
//
// 变化 1：模块级声明
//   TTIR：无
//   TTGIR：module attributes { num-warps=4, num-ctas=1, target="cuda:80", ... }
//
// 变化 2：所有 tensor 类型附加 #blocked Layout
//   TTIR：tensor<256xi32>
//   TTGIR：tensor<256xi32, #blocked>
//   作用：编译器知道如何将 256 个元素分配到 128 个线程（每线程 2 个）
//
// 变化 3：load/store 展开为规范的三步形式
//   TTIR（不规范简写）：tt.load %A, %idx, %mask
//   TTGIR（规范形式）：
//     %ptrs = tt.splat(A) + tt.addptr(ptrs, idx) → tt.load(ptrs, mask)
//   作用：明确每个线程访问的具体地址，便于后续 LLVM 展开
//
// 变化 4：向量化粒度由 sizePerThread 决定
//   sizePerThread=[2] + 线程按#blocked分布
//   → 每线程 ld.global.v2.f32（64-bit）而非 ld.global.f32（32-bit）
//   → 带宽利用率提升 2×
//
// 后续（TTGIR → LLVM IR → PTX）：
//   tt.load  → ld.global.v2.b32（内联汇编）
//   arith.addf → fadd.f32 × 2（每线程 2 条）
//   tt.store → st.global.v2.b32（内联汇编）
// ============================================================
