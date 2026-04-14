# GPU IR 深度对比分析报告 V2

## Triton NVGPU IR · CUDA Tile IR · AscendNPU IR（HFusion + HIVM）

> **调研范围**：triton-lang/triton · NVIDIA/cuda-tile · Ascend/AscendNPU-IR · triton-lang/triton-ascend  
> **日期**：2026 年 4 月  
> **版本**：V2（修正 V1 中 AscendNPU IR 前端描述，改正为 Triton-Ascend；新增 HFusion/HIVM 双层 IR 详细对比）

---

## 目录

1. [Triton 编译流程深度解析](#1-triton-编译流程深度解析)
2. [CUDA Tile IR 技术架构](#2-cuda-tile-ir-技术架构)
3. [昇腾 NPU 达芬奇架构与 AscendNPU IR 体系](#3-昇腾-npu-达芬奇架构与-ascendnpu-ir-体系)
4. [Vector Add 四种 IR 完整注释对比](#4-vector-add-四种-ir-完整注释对比)
5. [Matmul 四种 IR 完整注释对比](#5-matmul-四种-ir-完整注释对比)
6. [Triton 后端插件机制](#6-triton-后端插件机制)
7. [三种 IR 核心差异横向对比](#7-三种-ir-核心差异横向对比)
8. [竞争优势总结](#8-竞争优势总结)

---

## 1. Triton 编译流程深度解析

### 1.1 整体编译链路（NVIDIA 路径）

Triton 的完整编译管线是一个多级降低（Lowering）过程：

```
Python AST
    │  @triton.jit 装饰器触发 AST 遍历
    ▼
TTIR (Triton IR)           ← 机器无关的 MLIR 方言，Tile 级编程模型
    │  tt.* 算子
    ▼
TTGIR (Triton GPU IR)      ← GPU 专用 MLIR 方言，显式硬件资源与 Layout
    │  ttg.* 算子 + Layout Encoding
    ▼
LLVM IR                    ← 标准 LLVM 中间表示，线程级展开
    │  LLVM NVPTX 后端
    ▼
PTX (Parallel Thread Execution)   ← NVIDIA 虚拟 GPU 汇编
    │  ptxas 汇编器
    ▼
SASS / cubin               ← 最终硬件机器码
```

### 1.2 TTIR（Triton IR）核心特征

TTIR 是第一个中间表示层，基于 MLIR 框架，完全机器无关。

**核心算子**：

| TTIR 算子 | 对应 Triton Python | 语义 |
|-----------|-------------------|------|
| `tt.get_program_id` | `tl.program_id(axis=0)` | 获取块索引 |
| `tt.make_range` | `tl.arange(0, N)` | 构造范围张量 |
| `tt.splat` | 标量广播到张量 | 标量扩展为 tensor |
| `tt.addptr` | `ptr + offset` | 指针加法 |
| `tt.load` | `tl.load(ptr, mask)` | 带掩码的全局内存加载 |
| `tt.store` | `tl.store(ptr, val, mask)` | 带掩码的全局内存写回 |
| `tt.dot` | `tl.dot(a, b)` | 块矩阵乘法（GEMM 原语）|
| `arith.addf` | `x + y` | 浮点加法（来自 MLIR arith 方言）|

### 1.3 TTGIR（Triton GPU IR）核心创新

TTGIR 在每个 tensor 类型上附加了 **Layout Encoding**，精确描述数据如何分布到 GPU 的 CTA/Warp/Thread 三级层次：

```mlir
// #blocked: 最基础的分布式布局
#blocked = #triton_gpu.blocked<{
    sizePerThread = [4],         // 每个线程负责 4 个元素
    threadsPerWarp = [32],       // 每个 warp 有 32 个线程
    warpsPerCTA = [4],           // 每个 CTA 有 4 个 warp
    order = [0]                  // 维度遍历顺序
}>

// #mma: Tensor Core 输出布局（Ampere WMMA 格式）
#mma = #triton_gpu.nvidia_mma<{
    versionMajor = 2,    // Ampere: m16n8k16
    versionMinor = 0,
    warpsPerCTA = [2, 2]
}>

// #dot_op: 专为 tt.dot 优化的操作数布局
#dot_op = #triton_gpu.dot_op<{
    opIdx = 0,           // 0 = A 矩阵, 1 = B 矩阵
    parent = #mma
}>
```

**关键 Pass（TTIR → TTGIR）**：

| Pass 名称 | 职责 |
|-----------|------|
| `ConvertTritonToTritonGPU` | 将 `tt.*` 算子转换为 `ttg.*` 算子，附加 Layout |
| `AddLayoutConversions` | 自动插入 `ttg.convert_layout`（布局不兼容时）|
| `AccelerateMatmul` | 将 `tt.dot` 替换为对应架构的 MMA 指令 |
| `PipelinePass` | 实现 software pipelining（计算与加载重叠）|
| `Prefetch` | 预取：提前发起下一轮迭代的数据加载 |
| `RemoveLayoutConversions` | 删除冗余的 layout 转换 |

---

## 2. CUDA Tile IR 技术架构

### 2.1 设计定位

CUDA Tile IR 是 NVIDIA 随 CUDA 13.1 发布的新一代 GPU 编程基础设施（2025 年末开源，Apache 2.0）。其定位是：

> "PTX 之于 SIMT，CUDA Tile IR 之于 Tile 编程。"

它提供了一条**与现有 SIMT 路径并行、互补**的 GPU 编程路径，专为 Tensor Core、TMA 等新型硬件特性设计。

### 2.2 编译流水线（Python → SASS）

```
cuTile Python (@ct.kernel)
    │  Python → .cutile 字节码序列化
    ▼
cuda_tile Dialect (MLIR)    ← 高层 Tile 操作，完全架构无关
    │  convert-cudatile-to-tileaa Pass
    ▼
nv_tileaa Dialect (MLIR)    ← Tile 级抽象汇编，显式内存引用
    │  convert-tileaa-to-tileas Pass
    ▼
nv_tileas Dialect (MLIR)    ← 调度级汇编，显式异步流水线
    │  convert-nv-tileas-to-llvm Pass
    ▼
LLVM IR + NVVM intrinsics
    │  LLVM NVPTX 后端
    ▼
PTX → SASS (sm_100/sm_120)
```

### 2.3 三层方言概要

| 方言 | 抽象层次 | 关键类型 | 典型算子 |
|------|---------|---------|---------|
| `cuda_tile` | 架构无关的高层 Tile 操作 | `ct.view`、`ct.token` | `load_ptr_tko`、`mmaf`、`store_ptr_tko` |
| `nv_tileaa` | 显式内存引用的中层 | `aa.memref`、`aa.btile` | `make_memref`、`tiled_load`、`dot` |
| `nv_tileas` | 调度级，含异步 Pipeline | `!pipeline`、`!tma.desc` | `producer_acquire`、`consumer_wait`、`tcgen05.mma` |

### 2.4 内存层次映射

| Tile IR 抽象 | 物理映射 | 访问方式 |
|-------------|---------|---------|
| `aa.memref`（全局指针）| HBM（全局内存，GB 级）| TMA / cp.async 异步搬运 |
| `alloc_tensor` 分配的 buffer | SRAM（共享内存，数百 KB/SM）| 同步/异步加载到寄存器 |
| Tile 数据 | 寄存器堆 | 直接 Tensor Core 计算 |
| `tcgen05.alloc` | Tensor Memory（sm_100 专用）| TCGEN05.LD/ST 专用指令 |

---

## 3. 昇腾 NPU 达芬奇架构与 AscendNPU IR 体系

### 3.1 Triton-Ascend 作为前端

**关键修正**：AscendNPU IR 的主要前端是 **Triton-Ascend**（`triton-lang/triton-ascend`），而非 AscendC。算子代码使用与 NVIDIA Triton 完全相同的 Python 语法（`@triton.jit`），在昇腾 NPU 上无缝运行。

完整编译链路如下：

```
Triton Python (@triton.jit)          ← 与 NVIDIA 路径相同的前端代码
    │  Python AST 遍历
    ▼
TTIR (Triton IR, tt.* dialect)       ← 统一前端，机器无关
    │  Triton-Ascend 后端 Adapter Pass
    ▼
Linalg IR (MLIR 公共方言)            ← 与硬件无关的通用中间表示
    │  TorchToHFusion / LinalgToHFusion 转换
    ▼
HFusion IR (HFusion dialect)         ← 昇腾高层语义方言（Linalg 扩展）
    │  HFusionToHIVM 转换 + 优化 Pass
    ▼
HIVM IR (HIVM dialect)               ← 昇腾硬件 Tile 级抽象（达芬奇指令映射）
    │  bishengir-compile 工具链
    ▼
LLVM IR / 机器码                     ← 通过 CANN 生成设备二进制
    │
    ▼
NPU 设备二进制 (.o / .json)          ← 最终在昇腾 AI Core 上执行
```

### 3.2 达芬奇架构核心组件

每个 AI Core 包含三大计算单元和独立的内存系统：

```
┌─────────────────────────────────────────────────────┐
│                    AI Core (达芬奇)                  │
│                                                     │
│  ┌────────────┐  ┌────────────┐  ┌──────────────┐  │
│  │ 3D Cube    │  │  Vector    │  │   Scalar     │  │
│  │  Unit      │  │   Unit     │  │   Unit       │  │
│  │ 16×16×16   │  │ 2048-bit   │  │ 流程控制     │  │
│  │ FP16 MAC   │  │ SIMD       │  │ 参数计算     │  │
│  └─────┬──────┘  └─────┬──────┘  └──────────────┘  │
│        │               │                            │
│  ┌─────┴───────────────┴──────────────────────┐     │
│  │           片上内存层次（显式管理）            │     │
│  │  L0A(64KB) L0B(64KB)  ← Cube A/B 矩阵输入   │     │
│  │  L0C(256KB)           ← Cube 输出（累加器）  │     │
│  │  UB (256KB)           ← Vector 工作区        │     │
│  │  L1 Buffer (1MB)      ← HBM↔L0/UB 中转站    │     │
│  └─────────────────────────────────────────────┘     │
│                       │                             │
│  ┌────────────────────┴──────────────┐              │
│  │   MTE (Memory Transfer Engine)    │              │
│  │   负责 HBM ↔ L1 ↔ L0/UB 搬运     │              │
│  └───────────────────────────────────┘              │
└─────────────────────────────────────────────────────┘
```

### 3.3 AscendNPU IR 双层方言体系

#### HFusion 方言（高层，基于 Linalg 扩展）

**设计原理**：
- 继承 MLIR 社区 **Linalg 方言**的全部算子，并扩展昇腾所需的命名算子
- 所有算子保留**高层语义**（Named Ops），便于编译器进行高层分析和优化
- 操作在 **Tensor 层面**，不涉及硬件地址空间和片上存储细节

**职责**：
1. **Conversion Layer**：支持与 Arith、Math、Torch、Linalg 方言的双向转换
2. **Preprocessing**：类型合法化（BF16/Bool）、张量简化、复合 OP 分解
3. **Fusion**：自动融合和生成 Device Kernel 以及 Host Tiling 函数

**典型算子（基于 Linalg 命名算子语法）**：

```mlir
// HFusion 中的向量加法（继承自 linalg.add）
linalg.add
    ins(%x : tensor<1024xf32>, %y : tensor<1024xf32>)
    outs(%output : tensor<1024xf32>)

// HFusion 中的矩阵乘法（继承自 linalg.matmul）
linalg.matmul
    ins(%A : tensor<128x128xf16>, %B : tensor<128x128xf16>)
    outs(%C : tensor<128x128xf32>)

// HFusion 通用算子（继承自 linalg.generic，可表达任意逐元素运算）
linalg.generic {
    indexing_maps = [...],
    iterator_types = ["parallel"]
} ins(%x, %y : tensor<1024xf32>, tensor<1024xf32>)
  outs(%out : tensor<1024xf32>) {
  ^bb0(%xi: f32, %yi: f32, %oi: f32):
    %r = arith.addf %xi, %yi : f32
    linalg.yield %r : f32
}
```

#### HIVM 方言（底层，硬件 Tile 级抽象）

**设计原理**：
- HIVM = **Hybrid ISA Virtual Machine**，面向昇腾硬件 Tile 级操作进行轻量化抽象
- 每个 OP 对应一个硬件单元操作（计算、搬运、同步）
- 通过 **`#hivm.address_space<...>`** 显式标注片上存储层次（`gm`/`l1`/`l0a`/`l0b`/`l0c`/`ub`）
- 编译器自动完成：流水线同步插入、片上内存地址分配、指令映射

**地址空间类型系统**：

```mlir
// gm  = Global Memory（HBM，全局内存）
// l1  = L1 Buffer（中转站）
// l0a = L0A Buffer（Cube 单元 A 矩阵输入）
// l0b = L0B Buffer（Cube 单元 B 矩阵输入）
// l0c = L0C Buffer（Cube 单元输出/累加器）
// ub  = Unified Buffer（Vector 单元工作区）

memref<16xi16, #hivm.address_space<gm>>   // 全局内存的 memref
memref<16xi16, #hivm.address_space<ub>>   // UB 中的 memref（片上 Vector 工作区）
```

**核心算子**：

| 算子 | 方向 | 语义 |
|------|------|------|
| `hivm.hir.load` | GM/L1 → UB/L0 | 数据搬入片上存储（对应 MTE 指令）|
| `hivm.hir.store` | UB → GM | 结果写回全局内存（对应 MTE 指令）|
| `hivm.hir.vadd` | UB × UB → UB | 向量加法（Vector Unit，2048-bit SIMD）|
| `hivm.hir.vmul` | UB × UB → UB | 向量乘法（Vector Unit）|
| `hivm.hir.matmul` | L0A × L0B → L0C | 矩阵乘法（Cube Unit，16×16×16）|
| `hivm.hir.move` | L0C → UB | L0C 结果搬出到 UB |

**HIVM 的关键设计特点**：
- 编译器自动插入流水线同步（无需程序员手写 SetFlag/WaitFlag）
- 自动完成片上内存的地址规划（PlanMemory Pass）
- 自动实现 CV 融合：将含 Cube 和 Vector 的混合 Kernel 拆分为独立的 AIC 和 AIV 核函数

### 3.4 HFusion vs HIVM 层次对比

| 维度 | HFusion | HIVM |
|------|---------|------|
| **数据类型** | `tensor<...>` SSA 值 | `memref<..., #hivm.address_space<...>>` |
| **地址空间** | 无（编译器推断）| 显式：gm / l1 / l0a/b/c / ub |
| **内存管理** | 隐式（tensor SSA 语义）| 显式 memref.alloc + load/store |
| **同步** | 不涉及 | 编译器自动插入（AutoSync Pass）|
| **算子粒度** | 整张量级（Linalg 命名算子）| 单次硬件单元操作（Tile 级）|
| **对接对象** | Triton → Linalg → HFusion | HFusion → HIVM → binary |

---

## 4. Vector Add 四种 IR 完整注释对比

### Triton Python 源码（两种平台通用）

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr,           # 输入向量 x 的基地址指针
    y_ptr,           # 输入向量 y 的基地址指针
    output_ptr,      # 输出向量的基地址指针
    n_elements,      # 向量元素总数
    BLOCK_SIZE: tl.constexpr,  # 编译期常量：每个块处理的元素数量
):
    # 获取当前块的 ID（对应 GPU/NPU 上某个 AI Core 或 CTA）
    pid = tl.program_id(axis=0)

    # 计算当前块负责的起始偏移
    block_start = pid * BLOCK_SIZE

    # 构造当前块内每个线程负责的全局偏移索引
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 边界掩码：防止越界访问（当 n_elements 不是 BLOCK_SIZE 整数倍时）
    mask = offsets < n_elements

    # 从全局内存加载 x/y 的对应块数据（带掩码保护）
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # 执行元素级加法（在 Tile 抽象层面）
    output = x + y

    # 将结果写回全局内存（带掩码保护）
    tl.store(output_ptr + offsets, output, mask=mask)
```

---

### 4.1 IR-1：Triton TTGIR（NVIDIA GPU 路径）

```mlir
// ===========================================================
// TTGIR：Triton GPU IR（NVIDIA GPU 专用，携带 Layout 信息）
// 执行平台：NVIDIA GPU（sm_80, Ampere）
// 核心特征：#blocked Layout 描述数据在线程层次的分布
// ===========================================================

// 布局定义：描述 1024 个 f32 元素如何分配到线程
// 4 个 warp × 32 线程/warp × 4 元素/线程 = 512 线程 × 4 = 2048 覆盖
// 对于 BLOCK_SIZE=1024：实际使用前 1024 个元素的分布
#blocked = #triton_gpu.blocked<{
    sizePerThread = [4],       // 每线程负责 4 个连续 f32（128-bit 向量加载）
    threadsPerWarp = [32],     // 标准 warp 大小（32 线程/warp）
    warpsPerCTA = [4],         // 每 CTA（block）使用 4 个 warp
    order = [0]                // 按 dim-0 连续分布（行主序）
}>

// 模块级属性：GPU 资源声明
module attributes {
    "triton_gpu.num-ctas"       = 1 : i32,  // 单 CTA 模式
    "triton_gpu.num-warps"      = 4 : i32,  // 4 个 warp/block
    triton_gpu.target           = "cuda:80", // 目标架构：Ampere (sm_80)
    "triton_gpu.threads-per-warp" = 32 : i32
} {

  tt.func public @add_kernel(
      %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},  // x_ptr（16B 对齐）
      %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},  // y_ptr
      %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},  // output_ptr
      %arg3: i32 {tt.divisibility = 16 : i32}            // n_elements
  ) {

    // ---- 计算当前块负责的全局偏移范围 ----

    %c1024_i32 = arith.constant 1024 : i32

    // tt.get_program_id：获取 CTA（block）在 x 维度的 ID
    // 对应 Python: pid = tl.program_id(axis=0)
    // 在 GPU 上：pid ∈ [0, grid_dim_x)，每个值对应一个线程块
    %0 = tt.get_program_id x : i32

    // 计算块起始偏移 = pid × BLOCK_SIZE
    %1 = arith.muli %0, %c1024_i32 : i32

    // tt.make_range：构造 [0, 1024) 整数范围，携带 #blocked 布局
    // 结果是分布到 128 个线程（4 warp × 32 threads）的 tensor<1024xi32>
    // 每个线程持有 4 个连续的整数（sizePerThread=4）
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32}
        : tensor<1024xi32, #blocked>

    // tt.splat：将标量 block_start 广播为 1024 个元素的 tensor
    %3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>

    // 逐元素加法：offsets[i] = block_start + i
    // 对应 Python: offsets = block_start + tl.arange(0, BLOCK_SIZE)
    %4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>

    // ---- 边界掩码 ----

    // 将 n_elements 广播为 tensor，逐元素比较生成 bool mask
    // 对应 Python: mask = offsets < n_elements
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32, #blocked>
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32, #blocked>
    // %6 : tensor<1024xi1, #blocked>
    // 每个线程持有 4 个 bool 值，控制该线程的 4 次加载是否执行

    // ---- 加载 x ----

    // 构造 x 的指针 tensor：x_ptr + offsets[i]
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %7, %4
        : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>

    // tt.load：带掩码的 blocked 加载
    // 每线程执行 1 条 ld.global.v4.f32（加载 4 个 f32 = 128-bit）
    // 掩码 %6 控制边界条件（越界位置加载 0.0）
    // 对应 Python: x = tl.load(x_ptr + offsets, mask=mask)
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    // 展开后 PTX: ld.global.v4.b32 {r1,r2,r3,r4}, [x_ptr + thread_offset]

    // ---- 加载 y（与 x 完全对称）----
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %11 = tt.addptr %10, %4
        : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>, #blocked>

    // ---- 元素级加法 ----

    // arith.addf：对每线程持有的 4 个 f32 元素对做加法
    // 展开为 4 条独立的 fadd 寄存器指令
    // 对应 Python: output = x + y
    %13 = arith.addf %9, %12 : tensor<1024xf32, #blocked>

    // ---- 写回全局内存 ----

    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %15 = tt.addptr %14, %4
        : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>

    // tt.store：带掩码的 blocked 写回
    // 每线程执行 1 条 st.global.v4.f32（写 4 个 f32 = 128-bit）
    // 对应 Python: tl.store(output_ptr + offsets, output, mask=mask)
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>, #blocked>

    tt.return
  }
} // end module

// ===========================================================
// TTGIR 关键特征总结：
// 1. 所有 tensor 类型携带 #blocked Layout 标注
//    → 编译器知道 1024 元素如何在 128 个线程间分配
// 2. sizePerThread=4 → 每线程向量化加载/写入 128-bit
//    → 对应 PTX ld.global.v4.f32 / st.global.v4.f32
// 3. GPU 资源参数（num-warps=4, target="cuda:80"）在模块级声明
// 4. 与 TTIR 的差异：tensor 类型从无布局变为有 #blocked 布局
//    → 告知后续 Pass 如何将 Tile 操作展开到单线程指令
// ===========================================================
```

---

### 4.2 IR-2：CUDA Tile IR（nv_tileas 调度层，Vector Add）

```mlir
// ===========================================================
// nv_tileas Dialect：CUDA Tile IR 中的 Vector Add
// 执行平台：NVIDIA GPU（sm_100/sm_120 Blackwell）
// 核心特征：TMA 异步加载 + alloc_tensor 显式 SRAM 分配
// 相比 TTGIR：程序员通过 Tile API 而非线程 API 表达计算
// ===========================================================

"nv_tileas.func"() {nv_tileas.kernel_spec} {
  ^bb0(%a_ptr: aa.memref,    // 输入数组 a 的全局内存引用
       %b_ptr: aa.memref,    // 输入数组 b 的全局内存引用
       %c_ptr: aa.memref,    // 输出数组 c 的全局内存引用
       %tile_size: iN):      // Tile 大小（编译期确定）

    // ---- 获取块 ID（tile_block 级别，不是线程级别）----

    // nv_tileas.get_program_id：获取 tile_block 的 ID
    // 对应 cuTile Python: ct.bid(0)
    // 语义与 TTGIR 的 tt.get_program_id 相同，但概念层次不同：
    //   TTGIR: 编程模型是"一个 CTA 中的所有线程执行同一 kernel"
    //   nv_tileas: 编程模型是"一个 tile_block 处理一个 tile"，线程透明
    %pid = "nv_tileas.get_program_id"() {dim=0} : () -> iN

    // ---- 创建块内存描述符和 TMA 描述符 ----

    // make_memref：将全局内存指针 + 形状信息 → 具体内存描述符 aa.btile
    // 类比 TTGIR 中的 tt.splat + tt.addptr（但更高层，不涉及单线程地址计算）
    %a_btile = "nv_tileas.make_memref"(%a_ptr, %tile_size)
        : (aa.memref, iN) -> (aa.btile)
    %b_btile = "nv_tileas.make_memref"(%b_ptr, %tile_size)
        : (aa.memref, iN) -> (aa.btile)
    %c_btile = "nv_tileas.make_memref"(%c_ptr, %tile_size)
        : (aa.memref, iN) -> (aa.btile)

    // make_tiled_tma_desc：为每个 btile 创建 TMA 描述符
    // TMA = Tensor Memory Accelerator（sm_90+ 硬件 DMA 引擎）
    // 描述符在编译时/启动时计算，运行时零开销
    // ← TTGIR 中无对应概念（Ampere 不支持 TMA，依赖 cp.async）
    %tma_a = "nv_tileas.make_tiled_tma_desc"(%a_btile) {tmaIdx=0}
        : (aa.btile) -> (!tma.desc)
    %tma_b = "nv_tileas.make_tiled_tma_desc"(%b_btile) {tmaIdx=1}
        : (aa.btile) -> (!tma.desc)

    // ---- 分配 SRAM Staging Buffer ----

    // alloc_tensor：在共享内存（SRAM）中分配 staging buffer
    // 用于承接 TMA 从 HBM 搬来的数据
    // ← TTGIR 中对应 ttg.alloc_tensor（共享内存分配），但此处由框架显式管理
    %smem_a = "nv_tileas.alloc_tensor"()
        : () -> (tensor<tile_size x f32>)   // SRAM 中的 staging buffer for a
    %smem_b = "nv_tileas.alloc_tensor"()
        : () -> (tensor<tile_size x f32>)   // SRAM 中的 staging buffer for b
    %smem_c = "nv_tileas.alloc_tensor"()
        : () -> (tensor<tile_size x f32>)   // SRAM 中的 output staging buffer

    // ---- TMA 异步加载：HBM → SRAM（不阻塞计算线程）----

    // async.tiled_tma_load：触发硬件 TMA 引擎执行 DMA 搬运
    //   - 加载 a[pid*tile_size : (pid+1)*tile_size] 到 smem_a
    //   - 此操作立即返回，DMA 在后台执行（不占用计算 warp）
    // ← 对比 TTGIR：tt.load 是同步加载（即时执行），不涉及 staging buffer
    %async_a = "nv_tileas.async.tiled_tma_load"(
        %a_btile, %smem_a, %tma_a, %pid, %c0, %tile_size
    ) : (aa.mtoken, tensor<...>, !tma.desc, iN, iN, iN) -> (!async)

    %async_b = "nv_tileas.async.tiled_tma_load"(
        %b_btile, %smem_b, %tma_b, %pid, %c0, %tile_size
    ) : (aa.mtoken, tensor<...>, !tma.desc, iN, iN, iN) -> (!async)

    // ---- 布局转换：SRAM 数据 → 寄存器（同时等待 TMA 完成）----

    // convert_layout：从共享内存加载到寄存器格式
    // 内部通过 mbarrier 等待 TMA 完成，然后发出向量加载指令
    // ← 对比 TTGIR：对应 ttg.convert_layout（blocked → 其他 layout），
    //   但此处等待是框架隐式完成的，程序员不需要显式调用 async_wait
    %reg_a = "nv_tileas.convert_layout"(%smem_a)
        : (tensor<tile_size x f32>) -> (tensor<tile_size x f32>)
    %reg_b = "nv_tileas.convert_layout"(%smem_b)
        : (tensor<tile_size x f32>) -> (tensor<tile_size x f32>)

    // ---- 元素级加法（寄存器层面）----

    // nv_tileas.addf：在 Tile 抽象层面执行浮点加法
    // 最终展开为多条 fadd.f32 寄存器指令（数量取决于 tile_size 和线程映射）
    // 对应 Python: result = a_tile + b_tile
    // ← 对比 TTGIR：语义完全相同，但此处不携带 #blocked Layout 信息
    //   （线程映射由 tileas-plan-cta Pass 自动决定，不暴露给用户）
    %result = "nv_tileas.addf"(%reg_a, %reg_b)
        : (tensor<tile_size x f32>, tensor<tile_size x f32>)
            -> (tensor<tile_size x f32>)

    // ---- 将结果写入 SRAM staging buffer ----

    // insert_slice：将寄存器结果填入 SRAM output buffer
    %smem_c_filled = "nv_tileas.insert_slice"(%result, %smem_c, %c0, %tile_size)
        : (tensor<...>, tensor<...>, iN, iN) -> (tensor<tile_size x f32>)

    // ---- TMA 异步写回：SRAM → HBM ----

    // 创建 output TMA 描述符
    %tma_c = "nv_tileas.make_tiled_tma_desc"(%c_btile) {tmaIdx=2}
        : (aa.btile) -> (!tma.desc)

    // async.tiled_tma_store：通过 TMA 将结果从 SRAM 写回 HBM
    // ← 对比 TTGIR：tt.store 是线程级直接写回全局内存
    //   此处通过 TMA 绕过线程，由硬件 DMA 引擎完成搬运
    "nv_tileas.async.tiled_tma_store"(
        %smem_c_filled, %c_btile, %tma_c, %pid, %c0, %tile_size
    ) : (tensor<...>, aa.mtoken, !tma.desc, iN, iN, iN) -> ()

    "nv_tileas.return"() : () -> ()
}

// ===========================================================
// CUDA Tile IR（nv_tileas）vs TTGIR 核心差异：
//
// 编程抽象：
//   TTGIR：程序员指定 BLOCK_SIZE，线程映射由 Layout（#blocked）描述
//   CUDA Tile IR：程序员指定 tile_size，线程映射由 tileas-plan-cta 自动决定
//
// 数据加载：
//   TTGIR：tt.load 同步加载，无 staging buffer，编译器插入 cp.async
//   CUDA Tile IR：async.tiled_tma_load → SRAM → convert_layout（三步流程）
//
// 内存管理：
//   TTGIR：ttg.alloc_tensor（共享内存由编译器管理大小）
//   CUDA Tile IR：alloc_tensor（程序员声明，但不管 bank conflict）
//
// 目标架构：
//   TTGIR：NVIDIA + AMD（TTGIR 是通用的）
//   CUDA Tile IR：NVIDIA 专属（sm_100/sm_120）
// ===========================================================
```

---

### 4.3 IR-3：AscendNPU HFusion IR（高层语义层）

```mlir
// ===========================================================
// HFusion Dialect：向量加法的高层表示
// 执行平台：昇腾 NPU（通过 Triton-Ascend 编译路径生成）
// 核心特征：Linalg 命名算子，tensor 类型，无地址空间概念
// 来源：Triton TTIR → Linalg IR → HFusion IR（由毕昇编译器完成转换）
// ===========================================================

// 函数签名：tensor 类型，无内存地址概念
// HFusion 工作在 SSA tensor 语义层面，编译器负责内存规划
// ← 对比 HIVM：HIVM 使用 memref，携带显式地址空间标注
func.func @add_kernel(
    %x:      tensor<1024xf32>,  // 输入 x（SSA tensor，无物理地址）
    %y:      tensor<1024xf32>,  // 输入 y
    %output: tensor<1024xf32>   // 输出 output（初始值由上层提供）
) -> tensor<1024xf32> {

    // ===========================================================
    // 核心计算：linalg.add（HFusion 继承自 Linalg 方言的命名算子）
    //
    // 语义：逐元素加法 output[i] = x[i] + y[i]，对所有 i ∈ [0, 1024)
    // 类比 Python: output = x + y（与 Triton 代码的 output = x + y 直接对应）
    //
    // 关键特点：
    // 1. 命名算子（Named Op）：linalg.add 保留高层语义，编译器可识别并优化
    // 2. ins/outs 分离：输入 ins 和输出 outs 显式分离，支持 SSA 语义
    // 3. 无硬件细节：不涉及 L0/L1/UB 等片上存储，不需要搬运指令
    // 4. 编译器职责：HFusionToHIVM Pass 负责将此算子降低到 HIVM 方言
    //
    // ← 对比 TTGIR: arith.addf（逐元素标量加法，带 #blocked 布局）
    // ← 对比 CUDA Tile IR: nv_tileas.addf（Tile 级加法，带线程映射）
    // ← 对比 HIVM: hivm.hir.vadd（硬件 Vector Unit 指令，带地址空间）
    // ===========================================================
    %result = linalg.add
        ins(%x, %y : tensor<1024xf32>, tensor<1024xf32>)
        outs(%output : tensor<1024xf32>)
    // 返回结果 tensor（编译器自动处理内存分配和搬运）
    // linalg.add 会自动生成 region，对每个元素执行 arith.addf

    return %result : tensor<1024xf32>
}

// ===========================================================
// 替代表示（使用 linalg.generic，更显式地展示逐元素语义）：
// 当 linalg.add 不直接支持时，编译器会使用 generic 形式表示
// ===========================================================
func.func @add_kernel_generic(
    %x:      tensor<1024xf32>,
    %y:      tensor<1024xf32>,
    %output: tensor<1024xf32>
) -> tensor<1024xf32> {

    %result = linalg.generic {
        // indexing_maps：定义每个操作数的访问模式
        // (d0) -> (d0)：每个索引 d0 直接对应各 tensor 的第 d0 个元素
        // 三个 map 分别对应 x、y、output
        indexing_maps = [
            affine_map<(d0) -> (d0)>,  // x：直接索引
            affine_map<(d0) -> (d0)>,  // y：直接索引
            affine_map<(d0) -> (d0)>   // output：直接索引
        ],
        // iterator_types：迭代维度的类型
        // "parallel"：可以并行化（每个 d0 互不依赖），昇腾编译器据此进行分块
        iterator_types = ["parallel"]
    } ins(%x, %y : tensor<1024xf32>, tensor<1024xf32>)
      outs(%output : tensor<1024xf32>) {

        // 对每个索引位置 d0，执行以下标量计算
        ^bb0(%xi: f32,  // x[d0]
             %yi: f32,  // y[d0]
             %oi: f32): // output[d0]（初始值）

            // arith.addf：单个 f32 加法
            // 对应 Triton 的 output = x + y（在每个元素上展开）
            %sum = arith.addf %xi, %yi : f32

            // linalg.yield：将结果写回 output tensor 的第 d0 个位置
            linalg.yield %sum : f32

    } -> tensor<1024xf32>

    return %result : tensor<1024xf32>
}

// ===========================================================
// HFusion IR 的关键特征与对比：
//
// 1. 数据类型：tensor（SSA 值，不含物理地址）
//    → TTGIR 使用 tensor + #blocked Layout
//    → HIVM 使用 memref + #hivm.address_space<...>
//
// 2. 无硬件映射信息：不知道 L0/L1/UB，不知道 Cube/Vector Unit
//    → 编译器（HFusionToHIVM Pass）负责决策
//    → TTGIR 通过 Layout 描述线程映射（硬件感知但非 Tile 级）
//
// 3. 命名算子语义：linalg.add 比 arith.addf 更高层
//    → 编译器可以对整个 linalg 算子进行融合优化（而非逐元素）
//    → 这是 HFusion 中"Fusion"的来源
//
// 4. 算子融合入口：HFusion 级别可以融合 linalg.add + linalg.relu
//    → 生成单个 HIVM 调用，避免中间 tensor 的 GM↔UB 往返搬运
// ===========================================================
```

---

### 4.4 IR-4：AscendNPU HIVM IR（硬件指令层）

```mlir
// ===========================================================
// HIVM Dialect：向量加法的硬件 Tile 级表示
// 执行平台：昇腾 NPU（达芬奇架构）
// 核心特征：显式地址空间、memref 类型、hivm.hir.* 硬件指令
// 由 HFusionToHIVM Pass 从 HFusion IR 自动生成
// ===========================================================

// 模块级属性：标记为昇腾设备端 kernel
module {
  func.func @add_kernel(
      // 参数类型：memref + 显式地址空间标注
      // #hivm.address_space<gm>：全局内存（HBM，所有 AI Core 共享）
      // ← HFusion 中是 tensor<1024xf32>（无地址空间概念）
      %x_gm:      memref<1024xf32, #hivm.address_space<gm>>,
      %y_gm:      memref<1024xf32, #hivm.address_space<gm>>,
      %output_gm: memref<1024xf32, #hivm.address_space<gm>>
  ) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {

      // ---- 步骤 1：在 UB（Unified Buffer）中分配片上工作区 ----

      // memref.alloc：在 Unified Buffer（Vector Unit 工作区）中分配 buffer
      // #hivm.address_space<ub>：UB 地址空间（片上，~256KB/AI Core）
      // ← HFusion 中没有这一步（编译器透明管理内存分配）
      // ← TTGIR 中对应 ttg.alloc_tensor（共享内存），但语义不同：
      //   TTGIR 的共享内存供 warp 内所有线程共享
      //   HIVM 的 UB 是单个 AI Core 的私有存储
      %x_ub = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
      %y_ub = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
      %out_ub = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>

      // ---- 步骤 2：从 GM 加载数据到 UB（MTE 搬运）----

      // hivm.hir.load：触发 MTE（Memory Transfer Engine）执行 DMA 搬运
      //   数据流向：HBM（GM）→ L1 Buffer → UB
      //   此指令是异步的（MTE 独立执行），HIVM 编译器自动插入同步屏障
      // ins：源地址（GM memref）
      // outs：目标地址（UB memref）
      // ← 对比 TTGIR：tt.load 是线程同步加载，直接读寄存器
      // ← 对比 HFusion：HFusion 中对用户透明，无此指令
      // ← 对比 CUDA Tile IR：async.tiled_tma_load 也是异步，但通过 TMA 引擎
      hivm.hir.load
          ins(%x_gm : memref<1024xf32, #hivm.address_space<gm>>)
          outs(%x_ub : memref<1024xf32, #hivm.address_space<ub>>)
      // 对应底层 MTE 指令：mte.gm2ub(dst=UB[0..1023], src=GM[x_base..x_base+4095])
      // 昇腾 DMA 单次传输粒度：与 burst_length 和对齐方式相关

      hivm.hir.load
          ins(%y_gm : memref<1024xf32, #hivm.address_space<gm>>)
          outs(%y_ub : memref<1024xf32, #hivm.address_space<ub>>)

      // ---- 步骤 3：执行向量加法（Vector Unit）----

      // hivm.hir.vadd：触发达芬奇 Vector Unit 执行向量加法
      //   Vector Unit 宽度：2048-bit，一次处理 64 个 f32 或 128 个 f16
      //   对于 1024 个 f32：需要 1024/64 = 16 次向量运算
      //   HIVM 编译器自动展开为正确的 repeat 次数
      // ins：两个操作数（均在 UB 中）
      // outs：结果（写入 UB 中）
      // ← 对比 TTGIR：arith.addf（展开为 4 条 fadd 指令/线程，共 128 线程）
      // ← 对比 HFusion：linalg.add（无硬件细节）
      // ← 对比 CUDA Tile IR：nv_tileas.addf（Tile 抽象，线程映射透明）
      hivm.hir.vadd
          ins(%x_ub, %y_ub : memref<1024xf32, #hivm.address_space<ub>>,
                              memref<1024xf32, #hivm.address_space<ub>>)
          outs(%out_ub : memref<1024xf32, #hivm.address_space<ub>>)
      // 对应底层 Vector 指令序列（伪代码）：
      //   vadd.f32 UB[0:63], UB[0:63], UB[1024:1087]      ; 第 1 次（64 个 f32）
      //   vadd.f32 UB[64:127], UB[64:127], UB[1088:1151]  ; 第 2 次
      //   ... 共 16 次 ...

      // ---- 步骤 4：将结果写回 GM（MTE 搬运）----

      // hivm.hir.store：触发 MTE 执行 UB → HBM 的 DMA 写回
      //   数据流向：UB → L1（可选，取决于写合并策略）→ HBM（GM）
      // ← 对比 TTGIR：tt.store 是线程同步写，直接 st.global
      // ← 对比 HFusion：对用户透明，无此指令
      // ← 对比 CUDA Tile IR：async.tiled_tma_store（TMA 写回，有 staging buffer）
      hivm.hir.store
          ins(%out_ub : memref<1024xf32, #hivm.address_space<ub>>)
          outs(%output_gm : memref<1024xf32, #hivm.address_space<gm>>)

      return
  }
} // end module

// ===========================================================
// HIVM IR 关键特征总结与四种 IR 对比：
//
// TTGIR（NVIDIA）：
//   - tensor + #blocked Layout → 线程级向量化（ld.global.v4.f32）
//   - 同步加载/存储（无 staging buffer）
//   - 128 线程共同完成 1024 个元素
//
// CUDA Tile IR（nv_tileas）：
//   - aa.memref + TMA 描述符 → 硬件 DMA 引擎异步搬运
//   - alloc_tensor 显式 SRAM + convert_layout 寄存器化
//   - 线程映射完全透明（由 tileas-plan-cta 决定）
//
// HFusion（昇腾高层）：
//   - tensor SSA → linalg.add 命名算子
//   - 无任何硬件映射信息，纯语义表达
//   - 编译器负责所有内存和执行单元决策
//
// HIVM（昇腾底层）：
//   - memref + #hivm.address_space<gm/ub> → 显式片上/片外分离
//   - hivm.hir.load/store 显式 DMA 搬运（MTE 引擎）
//   - hivm.hir.vadd 直接映射 Vector Unit（2048-bit SIMD）
//   - 流水线同步由 HIVM 编译器（AutoSync Pass）自动插入
// ===========================================================
```

---

## 5. Matmul 四种 IR 完整注释对比

### Triton Python 源码（两种平台通用）

```python
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,             # A/B/C 矩阵的全局内存指针
    M, N, K,                          # 矩阵维度：A(M×K), B(K×N), C(M×N)
    stride_am, stride_ak,             # A 矩阵的行/列步长（字节/元素单位）
    stride_bk, stride_bn,             # B 矩阵的行/列步长
    stride_cm, stride_cn,             # C 矩阵的行/列步长
    BLOCK_M: tl.constexpr,            # M 维度分块大小（编译期常量）
    BLOCK_N: tl.constexpr,            # N 维度分块大小
    BLOCK_K: tl.constexpr,            # K 维度分块大小（K 轴切分）
):
    """
    分块矩阵乘法：C[M,N] = A[M,K] × B[K,N]
    每个 program_id 负责计算 C 的一个 BLOCK_M × BLOCK_N 的子块
    通过 K 轴分块循环累加，每次处理 BLOCK_K 列/行
    """
    # 获取当前块负责的 C 矩阵分块坐标（二维 block ID）
    pid_m = tl.program_id(axis=0)  # 行方向块 ID
    pid_n = tl.program_id(axis=1)  # 列方向块 ID

    # 计算 A/B 矩阵对应分块的起始行/列指针
    a_block_ptr = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),  # 行主序
    )
    b_block_ptr = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(0, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    # 初始化 fp32 累加器（全零），BLOCK_M × BLOCK_N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K 轴分块循环：每次处理 BLOCK_K 列/行
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # 加载 A 的当前 K 分块：A[pid_m*BM : (pid_m+1)*BM, k*BK : (k+1)*BK]
        a_tile = tl.load(a_block_ptr)           # shape: (BLOCK_M, BLOCK_K), f16
        # 加载 B 的当前 K 分块：B[k*BK : (k+1)*BK, pid_n*BN : (pid_n+1)*BN]
        b_tile = tl.load(b_block_ptr)           # shape: (BLOCK_K, BLOCK_N), f16

        # 调用 Tensor Core 执行 BLOCK_M × BLOCK_N × BLOCK_K 的 GEMM
        # 结果累加到 accumulator（fp32 精度）
        accumulator = tl.dot(a_tile, b_tile, accumulator)

        # 移动 block_ptr 到下一个 K 分块
        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    # 将 fp32 累加结果写回 C 矩阵对应分块
    c_block_ptr = tl.make_block_ptr(
        base=c_ptr,
        shape=(M, N),
        strides=(stride_cm, stride_cn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    tl.store(c_block_ptr, accumulator)
```

---

### 5.1 IR-1：Triton TTGIR（矩阵乘法，含 Software Pipeline）

```mlir
// ===========================================================
// Matmul TTGIR：NVIDIA GPU 路径，Ampere (sm_80)
// 核心特征：
//   - #mma Layout 描述 Tensor Core 输出格式
//   - #dot_op Layout 描述 Tensor Core 输入格式
//   - #shared Layout 描述共享内存格式（含 swizzle 防 bank conflict）
//   - ttg.insert_slice_async：cp.async 异步预取
//   - Software Pipeline：双缓冲重叠计算与加载
// ===========================================================

// ---- 布局定义（Matmul 核心，比 Vector Add 复杂得多）----

// blocked: 用于从 Global Memory 加载 A/B 数据到 Shared Memory
#blocked = #triton_gpu.blocked<{
    sizePerThread = [1, 8],       // 每线程：1行 × 8列（128-bit 向量读）
    threadsPerWarp = [8, 4],      // 8行 × 4列的线程分布（共 32 线程）
    warpsPerCTA = [4, 1],         // 4 个 warp（按行方向）
    order = [1, 0]                // 列优先遍历（提升访存合并性）
}>

// shared: 共享内存布局，含 swizzle 避免 bank conflict
#shared = #triton_gpu.shared<{
    vec = 8,          // 向量化粒度：8 个 f16 = 128-bit
    perPhase = 1,
    maxPhase = 8,     // swizzle 相位数（8 相位 × 4B = 避免 bank conflict）
    order = [1, 0]    // 列优先存储（与 Tensor Core 访问模式匹配）
}>

// mma: Tensor Core 输出布局（Ampere WMMA m16n8k16 格式）
#mma = #triton_gpu.nvidia_mma<{
    versionMajor = 2,    // Ampere (sm_80) 的 mma.sync 版本
    versionMinor = 0,
    warpsPerCTA = [2, 2] // 2×2 warp 协同完成 WMMA（总 4 个 warp）
}>

// dot_op_a: A 矩阵 Tensor Core 输入布局
#dot_op_a = #triton_gpu.dot_op<{ opIdx = 0, parent = #mma }>
// dot_op_b: B 矩阵 Tensor Core 输入布局
#dot_op_b = #triton_gpu.dot_op<{ opIdx = 1, parent = #mma }>

module attributes {
    "triton_gpu.num-ctas"        = 1 : i32,
    "triton_gpu.num-warps"       = 4 : i32,
    triton_gpu.target            = "cuda:80",
    "triton_gpu.threads-per-warp" = 32 : i32
} {

  tt.func public @matmul_kernel(
      %a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %b_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %c_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %M: i32, %N: i32, %K: i32,
      %stride_am: i32, %stride_ak: i32,
      %stride_bk: i32, %stride_bn: i32,
      %stride_cm: i32, %stride_cn: i32
  ) {

    // ---- 初始化：确定当前 CTA 负责的 C 分块坐标 ----

    %pid_m = tt.get_program_id x : i32    // 行方向块 ID（pid_m）
    %pid_n = tt.get_program_id y : i32    // 列方向块 ID（pid_n）
    %c_bm  = arith.constant 128 : i32    // BLOCK_M = 128
    %c_bn  = arith.constant 128 : i32    // BLOCK_N = 128
    %c_bk  = arith.constant 32 : i32     // BLOCK_K = 32

    // ---- 初始化 fp32 累加器（全零，#mma 布局）----

    // 累加器 tensor 使用 #mma 布局（Tensor Core 输出格式）
    // 这意味着结果直接留在 Tensor Core 的输出寄存器中（效率最高）
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #mma>

    // ---- 分配 Shared Memory Stage Buffer（双缓冲 Software Pipeline）----

    // A 的共享内存双缓冲：stage 0 和 stage 1 交替使用
    // shape = [BLOCK_M, BLOCK_K] = [128, 32]，f16 类型，#shared 布局
    // #shared 布局含 swizzle，避免 Tensor Core 访问 shared mem 时的 bank conflict
    %a_sm0 = ttg.alloc_tensor() : tensor<128x32xf16, #shared>
    %a_sm1 = ttg.alloc_tensor() : tensor<128x32xf16, #shared>

    // B 的共享内存双缓冲
    // shape = [BLOCK_K, BLOCK_N] = [32, 128]，f16 类型
    %b_sm0 = ttg.alloc_tensor() : tensor<32x128xf16, #shared>
    %b_sm1 = ttg.alloc_tensor() : tensor<32x128xf16, #shared>

    // ---- Prologue：预取第 0 个 K 分块（软件流水线启动）----

    // ttg.insert_slice_async：触发 cp.async 指令（不阻塞当前 warp）
    //   Global Memory → Shared Memory 的异步拷贝
    //   axis=0：沿 BLOCK_M 维度将数据插入 shared mem
    //   对应 PTX: cp.async.cg.shared.global [smem_a0], [gmem_a], 128
    %a_sm0_v1 = ttg.insert_slice_async %a_ptrs_k0, %a_sm0, %a_mask_k0,
        axis=0 {cache = .cg, evict = .evictFirst}
        : tensor<128x32x!tt.ptr<f16>, #blocked> -> tensor<128x32xf16, #shared>

    %b_sm0_v1 = ttg.insert_slice_async %b_ptrs_k0, %b_sm0, %b_mask_k0,
        axis=0 {cache = .cg, evict = .evictFirst}
        : tensor<32x128x!tt.ptr<f16>, #blocked> -> tensor<32x128xf16, #shared>

    // ---- K 轴主循环（Software Pipeline 双缓冲）----

    %result = scf.for %k = %c0 to %K step %c_bk
        iter_args(%acc = %zero,         // fp32 累加器（#mma 布局）
                  %a_cur = %a_sm0_v1,   // 当前迭代的 A shared mem（stage 0）
                  %a_nxt = %a_sm1,      // 下一迭代的 A shared mem（stage 1，待填充）
                  %b_cur = %b_sm0_v1,
                  %b_nxt = %b_sm1)
        -> (tensor<128x128xf32, #mma>,
            tensor<128x32xf16, #shared>, tensor<128x32xf16, #shared>,
            tensor<32x128xf16, #shared>, tensor<32x128xf16, #shared>)
    {

        // ---- 等待上一次异步拷贝完成（至多 1 个 pending）----
        // {num=1}：等待直到 pending 的 cp.async 不超过 1 个
        //   → 保证 %a_cur/%b_cur 的数据已经到达 shared memory
        // 对应 PTX: cp.async.wait_group 1
        // ← 这是 TTGIR 对 Software Pipeline 同步的显式控制点
        //   HIVM（AutoSync）和 CUDA Tile IR（consumer_wait）各有不同机制
        ttg.async_wait {num = 1}

        // ---- 布局转换 A：Shared → Dot_Op_A ----
        // ttg.convert_layout：将 #shared 数据加载到 #dot_op_a 格式
        // 实际触发：ldmatrix.sync.aligned.m8n8.x4.shared.b16
        //   （一次加载 4 个 8×8 矩阵片段，共 4×8×8×2B = 512B）
        // 这是 Tensor Core 的"喂数"方式：要求 A 矩阵按特定 layout 排布
        %a_dot = ttg.convert_layout %a_cur
            : tensor<128x32xf16, #shared> -> tensor<128x32xf16, #dot_op_a>

        // ---- 布局转换 B：Shared → Dot_Op_B ----
        %b_dot = ttg.convert_layout %b_cur
            : tensor<32x128xf16, #shared> -> tensor<32x128xf16, #dot_op_b>

        // ---- 核心：tt.dot 触发 Tensor Core WMMA ----
        // 输入：A（f16, #dot_op_a）× B（f16, #dot_op_b）
        // 累加：acc（f32, #mma，Tensor Core 输出寄存器格式）
        // 展开为多条：mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        //   对于 128×128×32：需要 (128/16)×(128/8)×(32/16) = 8×16×2 = 256 条 MMA 指令
        //   每条 MMA 指令：16 个线程共同计算 m16n8k16 = 2048 次 FMA
        // ← 对比 HFusion：linalg.matmul（无硬件细节）
        // ← 对比 HIVM：hivm.hir.matmul（调用 Cube Unit，16×16×16 粒度）
        // ← 对比 CUDA Tile IR：nv_tileas.dot（tcgen05.mma，sm_100 新指令）
        %new_acc = tt.dot %a_dot, %b_dot, %acc
            {allowTF32 = true, maxNumImpreciseAcc = 0 : i32}
            : tensor<128x32xf16, #dot_op_a> * tensor<32x128xf16, #dot_op_b>
                -> tensor<128x128xf32, #mma>

        // ---- 预取：在计算当前 K 块时，异步加载下一个 K 块 ----
        // insert_slice_async：触发 cp.async，后台 DMA 填充 nxt stage
        // 实现计算与访存的时间重叠（Software Pipeline 核心）
        // ← HIVM 的 hivm.hir.load 也是异步（MTE），但同步由 AutoSync 管理
        // ← CUDA Tile IR 通过 producer_acquire/commit 显式管理 pipeline stage
        %a_sm_nxt_v1 = ttg.insert_slice_async %a_ptrs_next, %a_nxt, %a_mask_next,
            axis=0 {cache = .cg, evict = .evictFirst}
            : tensor<128x32x!tt.ptr<f16>, #blocked> -> tensor<128x32xf16, #shared>
        %b_sm_nxt_v1 = ttg.insert_slice_async %b_ptrs_next, %b_nxt, %b_mask_next,
            axis=0 {cache = .cg, evict = .evictFirst}
            : tensor<32x128x!tt.ptr<f16>, #blocked> -> tensor<32x128xf16, #shared>

        // 更新循环变量：累加器 + 双缓冲 stage 交换（ping-pong）
        scf.yield %new_acc,
                  %a_sm_nxt_v1, %a_cur,   // stage 交换：nxt 变 cur，cur 变 nxt
                  %b_sm_nxt_v1, %b_cur
            : tensor<128x128xf32, #mma>,
              tensor<128x32xf16, #shared>, tensor<128x32xf16, #shared>,
              tensor<32x128xf16, #shared>, tensor<32x128xf16, #shared>
    } // end scf.for

    // ---- 等待最后一次异步拷贝完成（可选，epilogue）----
    ttg.async_wait {num = 0}   // 等待所有 cp.async，对应 cp.async.wait_all

    // ---- 将累加结果（fp32, #mma）转换为 #blocked 布局，用于写回 ----
    // 从 Tensor Core 输出寄存器格式转为线性地址格式
    %result_blocked = ttg.convert_layout %result
        : tensor<128x128xf32, #mma> -> tensor<128x128xf32, #blocked>

    // 写回 Global Memory（每线程 st.global.v4.f32）
    tt.store %c_ptrs, %result_blocked, %c_mask
        : tensor<128x128x!tt.ptr<f32>, #blocked>

    tt.return
  }
}

// ===========================================================
// TTGIR Matmul 关键点：
// 1. 三种 Layout：#shared（swizzled 共享内存）、#dot_op（Tensor Core 输入）、
//    #mma（Tensor Core 输出）→ 每种 Layout 对应一类硬件资源
// 2. Software Pipeline（双缓冲）：
//    insert_slice_async（预取）+ async_wait（同步）+ scf.for（主循环）
// 3. ldmatrix 指令：ttg.convert_layout #shared→#dot_op 触发
//    → 从 shared mem 加载 Tensor Core 需要的矩阵片段
// 4. 256 条 mma.sync：tt.dot 对 128×128×32 GEMM 的展开
// ===========================================================
```

---

### 5.2 IR-2：CUDA Tile IR（矩阵乘法，nv_tileas + TMA + tcgen05）

```mlir
// ===========================================================
// Matmul nv_tileas：CUDA Tile IR 的矩阵乘法（sm_100 Blackwell）
// 核心特征：
//   - TMA 描述符驱动的异步加载（替代 TTGIR 的 cp.async）
//   - Producer-Consumer 流水线模型（替代 TTGIR 的 async_wait）
//   - tcgen05.mma（sm_100 Tensor Core，替代 Ampere 的 mma.sync）
//   - tcgen05.alloc（Tensor Memory，sm_100 专用累加器存储）
// ===========================================================

"nv_tileas.func"() {nv_tileas.kernel_spec} {
  ^bb0(%A: aa.memref, %B: aa.memref, %C: aa.memref,
       %M: iN, %N: iN, %K: iN,
       %TILE_M: iN, %TILE_N: iN, %TILE_K: iN):

    // ---- 获取 2D 块 ID ----
    %bid_m = "nv_tileas.get_program_id"() {dim=0} : () -> iN
    %bid_n = "nv_tileas.get_program_id"() {dim=1} : () -> iN

    // ---- 创建 TMA 描述符（编译时计算，零运行时开销）----
    // TMA 描述符描述：内存布局（stride/size）、数据类型、传输模式
    // tileiras 编译器据此生成硬件可执行的 TMA 指令
    %A_btile = "nv_tileas.make_memref"(%A, %TILE_M, %TILE_K) -> (aa.btile)
    %B_btile = "nv_tileas.make_memref"(%B, %TILE_K, %TILE_N) -> (aa.btile)
    %C_btile = "nv_tileas.make_memref"(%C, %TILE_M, %TILE_N) -> (aa.btile)

    // ← 对比 TTGIR：无 TMA 描述符，依赖 cp.async + 手动地址计算
    // ← 对比 HIVM：hivm.hir.load 的参数包含 stride/size，但粒度不同
    %tma_A = "nv_tileas.make_tiled_tma_desc"(%A_btile) {tmaIdx=0} -> (!tma.desc)
    %tma_B = "nv_tileas.make_tiled_tma_desc"(%B_btile) {tmaIdx=1} -> (!tma.desc)

    // ---- 分配 SRAM 双缓冲（Stage Buffer）----
    // 2 个 stage（ping-pong）：stage 0 计算时 stage 1 加载，反之亦然
    // ← 对比 TTGIR：ttg.alloc_tensor（shared mem）
    // ← 对比 HIVM：memref.alloc(..., #hivm.address_space<l1>)（L1 Buffer）
    %smem_A0 = "nv_tileas.alloc_tensor"() -> (tensor<TILE_M x TILE_K x bf16>)
    %smem_A1 = "nv_tileas.alloc_tensor"() -> (tensor<TILE_M x TILE_K x bf16>)
    %smem_B0 = "nv_tileas.alloc_tensor"() -> (tensor<TILE_K x TILE_N x bf16>)
    %smem_B1 = "nv_tileas.alloc_tensor"() -> (tensor<TILE_K x TILE_N x bf16>)

    // ---- 分配 Tensor Memory（sm_100 专用，累加器存储）----
    // tcgen05.alloc：分配专用 Tensor Memory（独立于 SRAM 和寄存器）
    // Tensor Memory 是 sm_100 的新特性，直接与 Tensor Core 相连
    // ← TTGIR（sm_80）：累加器在普通寄存器中（#mma layout）
    // ← HIVM：累加器在 L0C Buffer 中（Cube Unit 专用）
    %tmem_acc = "nv_tileas.tcgen05.alloc"() {size = 65536} -> (i32)

    // ---- 创建 Producer-Consumer 异步流水线 ----
    // 分别为 A 和 B 创建独立的 pipeline，实现异步加载
    // ← 对比 TTGIR：通过 insert_slice_async + async_wait 实现
    //   CUDA Tile IR 提供了更显式的 producer/consumer 原语
    // ← 对比 HIVM：AutoSync Pass 自动管理（程序员不可见）
    %pipeline_A = "nv_tileas.async.pipeline.create_pipeline"() -> (!pipeline)
    %pipeline_B = "nv_tileas.async.pipeline.create_pipeline"() -> (!pipeline)
    %iter_A     = "nv_tileas.async.pipeline.create_iterator"(%pipeline_A) -> (!iter)
    %iter_B     = "nv_tileas.async.pipeline.create_iterator"(%pipeline_B) -> (!iter)

    // ---- K 轴循环（分块 GEMM + 异步流水线）----
    "nv_tileas.for"(%c0, %K_tiles, %c1) {

        // ===== 生产者：TMA 异步加载当前 K 分块 =====

        // producer_acquire：申请 pipeline stage（等待 staging buffer 空闲）
        %stage_A = "nv_tileas.async.pipeline.producer_acquire"(%pipeline_A, %iter_A)
            -> (!stage)

        // producer_write：执行 TMA 异步加载（写入 staging buffer）
        %stage_A1 = "nv_tileas.async.pipeline.producer_write"(%stage_A, %pipeline_A) {
            // 触发 TMA 硬件引擎：HBM → SRAM（smem_A0 或 smem_A1）
            // 加载 A[bid_m, k_iter]（TILE_M × TILE_K 子块）
            // 对应底层：tcgen05.cp.im2col / TMA load 指令
            %async_A = "nv_tileas.async.tiled_tma_load"(
                %A_btile, %smem_A0, %tma_A, %bid_m, %k_iter, %TILE_K
            ) -> (!async)
            "nv_tileas.async.pipeline.yield"(%async_A) -> ()
        } -> (!stage)
        "nv_tileas.async.pipeline.producer_commit"(%pipeline_A, %stage_A1) -> ()

        // 类似地，异步加载 B[k_iter, bid_n]（使用 pipeline_B）

        // ===== 消费者：等待数据就绪后执行 Tensor Core 计算 =====

        // consumer_wait：等待 TMA 加载完成（mbarrier 信号）
        // ← 对比 TTGIR：async_wait {num=1}（全局等待至多 1 个 pending）
        //   consumer_wait 更精细：等待特定 pipeline 的特定 stage
        %stage_c = "nv_tileas.async.pipeline.consumer_wait"(%pipeline_A, %iter_A)
            -> (!stage)

        // consumer_read：从 staging buffer 读取已就绪的数据
        %stage_c1, %smem_a_data =
            "nv_tileas.async.pipeline.consumer_read"(%stage_c, %pipeline_A) {
            %data = "nv_tileas.copy"(%smem_A0) -> (tensor<...>)
            "nv_tileas.async.pipeline.yield"(%data) -> ()
        } -> (!stage, tensor<TILE_M x TILE_K x bf16>)

        // 同样等待 B 的数据（consumer_wait + consumer_read for pipeline_B）

        // ---- 布局转换：SRAM → Tensor Core 输入格式 ----
        // convert_layout：将共享内存中的数据转换为 dot 所需的 tensor layout
        // 对应底层：tcgen05.ld 指令（从 SRAM 加载到 Tensor Memory）
        // ← 对比 TTGIR：ttg.convert_layout #shared→#dot_op（触发 ldmatrix 指令）
        %A_reg = "nv_tileas.convert_layout"(%smem_a_data)
            : (tensor<TILE_M x TILE_K x bf16>) -> (tensor<...>)
        %B_reg = "nv_tileas.convert_layout"(%smem_b_data)
            : (tensor<TILE_K x TILE_N x bf16>) -> (tensor<...>)

        // ---- 核心：Tensor Core 矩阵乘累加 ----
        // nv_tileas.dot：触发 tcgen05.mma 指令（sm_100 Blackwell 专属）
        //   tcgen05.mma 操作：A（bf16）× B（bf16）+ ACC（f32）→ ACC（f32）
        //   ACC 存储在 Tensor Memory（tmem_acc 句柄指向的位置）
        // ← 对比 TTGIR (sm_80)：tt.dot → mma.sync.m16n8k16
        //   格式：A/B 在寄存器（dot_op layout），ACC 在寄存器（mma layout）
        // ← 对比 HIVM：hivm.hir.matmul → 达芬奇 Cube Unit 16×16×16
        //   格式：A 在 L0A，B 在 L0B，ACC 在 L0C
        %new_acc = "nv_tileas.dot"(%A_reg, %B_reg, %tmem_acc, %c1)
            : (tensor<...>, tensor<...>, i32, iN) -> (i32)

        // 释放 consumer stage（通知生产者可继续填充）
        "nv_tileas.async.pipeline.consumer_release"(%pipeline_A, %stage_c1) -> ()

        "nv_tileas.yield"(%new_acc) -> ()
    } // end nv_tileas.for（K 轴循环）

    // ---- 从 Tensor Memory 读回累加结果 ----
    // tcgen05.ld：将 Tensor Memory 中的 fp32 结果加载到 SRAM，准备写回
    %result = "nv_tileas.tcgen05.ld"(%tmem_acc)
        : (i32) -> (tensor<TILE_M x TILE_N x f32>)

    // ---- TMA store：SRAM → HBM（异步写回）----
    %tma_C = "nv_tileas.make_tiled_tma_desc"(%C_btile) {tmaIdx=2} -> (!tma.desc)
    %smem_c = "nv_tileas.alloc_tensor"() -> (tensor<TILE_M x TILE_N x f32>)
    %smem_c_filled = "nv_tileas.insert_slice"(%result, %smem_c, %c0, %TILE_N)
        -> (tensor<...>)
    "nv_tileas.async.tiled_tma_store"(%smem_c_filled, %C_btile, %tma_C, %bid_m, %bid_n)
        -> ()

    "nv_tileas.return"() -> ()
}

// ===========================================================
// CUDA Tile IR Matmul vs TTGIR Matmul 关键差异：
//
// 1. Tensor Core 版本：
//    TTGIR (sm_80): mma.sync.aligned.m16n8k16
//    CUDA Tile IR (sm_100): tcgen05.mma（新指令，吞吐量更高）
//
// 2. 累加器存储：
//    TTGIR: 普通寄存器（#mma layout，每线程 8 个 f32 寄存器）
//    CUDA Tile IR: Tensor Memory（tcgen05.alloc，独立存储，更大容量）
//
// 3. 数据加载机制：
//    TTGIR: insert_slice_async（cp.async）+ async_wait（全局等待）
//    CUDA Tile IR: TMA + producer_acquire/commit/consumer_wait/release
//
// 4. 线程映射：
//    TTGIR: 通过 Layout（#dot_op）显式描述
//    CUDA Tile IR: tileas-plan-cta 自动决策，用户不可见
// ===========================================================
```

---

### 5.3 IR-3：AscendNPU HFusion IR（矩阵乘法，高层语义层）

```mlir
// ===========================================================
// Matmul HFusion IR：高层语义表示
// 由 Triton-Ascend 后端从 TTIR 经过 Linalg 转换生成
// 核心特征：linalg 命名算子，tensor 类型，无任何硬件细节
// ===========================================================

// 模块：整个 matmul kernel 的高层表示
module @matmul_hfusion {

  // 函数签名：tensor 类型，类似 Python 的 numpy 语义
  // HFusion 完全不感知 AI Core / L0 / L1 / UB 等硬件概念
  // ← 对比 TTGIR：使用 !tt.ptr<f16>（指针 + 步长）
  // ← 对比 HIVM：使用 memref<..., #hivm.address_space<gm>>
  func.func @matmul_kernel(
      %A:      tensor<?x?xf16>,   // A 矩阵（动态形状，f16 类型）
      %B:      tensor<?x?xf16>,   // B 矩阵
      %C_init: tensor<?x?xf32>    // C 矩阵的初始值（通常为全零）
  ) -> tensor<?x?xf32> {

      // ===========================================================
      // 核心：linalg.matmul 命名算子
      //
      // 语义：C = A（f16）× B（f16）→ C（f32），矩阵乘法
      //   等价于：对所有 (m, n, k)：C[m,n] += A[m,k] × B[k,n]
      //
      // 特点：
      // 1. 高层命名算子：保留"矩阵乘法"语义，编译器可进行高层优化
      //    - 算子融合（如 linalg.matmul + linalg.relu 融合为单个 kernel）
      //    - 类型检查（f16 输入，f32 输出的混合精度）
      // 2. 无硬件映射：不涉及 Cube Unit / Vector Unit / L0/L1/UB
      //    → 由 HFusionToHIVM Pass 决定如何映射到硬件
      // 3. 自动分块：编译器 AutoBlockify Pass 自动决定 K 轴 Tile 大小
      //    → 对比 TTGIR：程序员通过 BLOCK_K 显式控制
      //    → 对比 HIVM：由 scf.for 循环显式表达
      //
      // ← 对比 TTGIR：复杂的 #mma/#dot_op/#shared Layout 定义
      //   + ttg.alloc_tensor + ttg.insert_slice_async + tt.dot
      // ← 对比 CUDA Tile IR：TMA 描述符 + pipeline + tcgen05.mma
      // ← 对比 HIVM：显式 L0A/L0B/L0C 分配 + hivm.hir.matmul + set_flag
      // ===========================================================
      %C = linalg.matmul
          ins(%A, %B : tensor<?x?xf16>, tensor<?x?xf16>)
          outs(%C_init : tensor<?x?xf32>)
          // 编译器自动处理：
          //   - 混合精度（f16 输入 × f16 输入 → f32 累加）
          //   - 达芬奇 Cube Unit 的 16×16×16 分块
          //   - K 轴的自动 Tiling 和循环生成
          //   - L1/L0A/L0B/L0C 的内存规划

      return %C : tensor<?x?xf32>
  }


  // ===========================================================
  // 替代表示（linalg.generic 显式形式，等价于 linalg.matmul）
  // 当编译器无法识别命名算子时，使用 generic 形式
  // ===========================================================
  func.func @matmul_kernel_generic(
      %A:      tensor<?x?xf16>,
      %B:      tensor<?x?xf16>,
      %C_init: tensor<?x?xf32>
  ) -> tensor<?x?xf32> {

      %C = linalg.generic {
          // indexing_maps：定义 A、B、C 各维度的访问模式
          //   (m, n, k)：三个迭代维度（m=行, n=列, k=内积）
          //   A[m, k]：按 (m, k) 索引
          //   B[k, n]：按 (k, n) 索引（注意与 A 共享 k 维度！）
          //   C[m, n]：按 (m, n) 索引（输出）
          indexing_maps = [
              affine_map<(m, n, k) -> (m, k)>,  // A：(m,k) 索引
              affine_map<(m, n, k) -> (k, n)>,  // B：(k,n) 索引
              affine_map<(m, n, k) -> (m, n)>   // C：(m,n) 索引
          ],
          // iterator_types：k 是"reduction"类型（求和归约），m/n 是并行
          // 编译器据此识别这是矩阵乘法（k 维度需要 reduction 处理）
          // ← 这是 HFusion 能够识别 matmul 模式并映射到 Cube Unit 的关键
          iterator_types = ["parallel", "parallel", "reduction"]
      } ins(%A, %B : tensor<?x?xf16>, tensor<?x?xf16>)
        outs(%C_init : tensor<?x?xf32>) {

          // 对每个 (m, n, k) 三元组执行：
          ^bb0(%a_val: f16,   // A[m, k]
               %b_val: f16,   // B[k, n]
               %c_val: f32):  // C[m, n]（累加值）

              // f16 升精度到 f32（混合精度 matmul 的标准做法）
              %a_f32 = arith.extf %a_val : f16 to f32
              %b_f32 = arith.extf %b_val : f16 to f32

              // 浮点乘法：A[m,k] × B[k,n]
              %mul = arith.mulf %a_f32, %b_f32 : f32

              // 累加到 C[m,n]：C[m,n] += A[m,k] × B[k,n]
              %c_new = arith.addf %c_val, %mul : f32

              linalg.yield %c_new : f32
      } -> tensor<?x?xf32>

      return %C : tensor<?x?xf32>
  }

} // end module

// ===========================================================
// HFusion Matmul IR 关键特征：
//
// 1. 极度简洁：linalg.matmul 一行表达完整矩阵乘法语义
//    → 对比 TTGIR：需要数十行 Layout 定义和 Pipeline 控制代码
//
// 2. 类型安全：f16 输入、f32 输出的混合精度在类型系统中表达
//    → 编译器知道如何映射到达芬奇 Cube Unit 的 f16 × f16 → f32
//
// 3. 编译器负责所有优化决策：
//    - AutoBlockify：决定 Tile 大小（对应 Triton 的 BLOCK_M/N/K）
//    - HFusionToHIVM：映射到 Cube Unit（K 轴循环、L0A/B/C 管理）
//    - AutoSync：插入流水线同步（隐藏 MTE 延迟）
//
// 4. 算子融合入口：
//    HFusion 级别可将 matmul + bias_add + activation 融合为单个 kernel
//    → 减少中间 tensor 的 HBM 往返次数（关键性能优化）
// ===========================================================
```

---

### 5.4 IR-4：AscendNPU HIVM IR（矩阵乘法，硬件指令层）

```mlir
// ===========================================================
// Matmul HIVM IR：达芬奇架构硬件 Tile 级表示
// 执行平台：昇腾 NPU AI Core
// 核心特征：
//   - 五级存储层次：GM → L1 → L0A/L0B → L0C → UB → GM
//   - hivm.hir.load/matmul/store 硬件指令
//   - 显式地址空间：#hivm.address_space<l0a/l0b/l0c/ub/gm>
//   - 编译器自动插入同步屏障（AutoSync Pass）
// ===========================================================

module @matmul_hivm {

  // Device 端 Kernel 函数（在 AI Core 上执行）
  func.func @matmul_kernel(
      // 所有参数在 GM（HBM 全局内存）中
      %A_gm: memref<?x?xf16, #hivm.address_space<gm>>,
      %B_gm: memref<?x?xf16, #hivm.address_space<gm>>,
      %C_gm: memref<?x?xf32, #hivm.address_space<gm>>
  ) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {

      // =====================================================
      // 步骤 1：分配片上多级缓存 Buffer
      // 每级 Buffer 的容量和用途均不同（达芬奇架构强制约束）
      // ← 对比 HFusion：无此步骤（编译器透明管理）
      // ← 对比 TTGIR：ttg.alloc_tensor（共享内存，仅 1 层）
      // ← 对比 CUDA Tile IR：alloc_tensor（SRAM，仅 1 层）
      // =====================================================

      // L0A Buffer：专供 Cube Unit 的 A 矩阵输入（~64KB）
      // 分块大小：128×128 f16（TILE_M × TILE_K）
      %A_l0a = memref.alloc() : memref<128x128xf16, #hivm.address_space<l0a>>

      // L0B Buffer：专供 Cube Unit 的 B 矩阵输入（~64KB）
      %B_l0b = memref.alloc() : memref<128x128xf16, #hivm.address_space<l0b>>

      // L0C Buffer：Cube Unit 的输出（累加器，~256KB，支持 fp32）
      // ← 对比 TTGIR：累加器在寄存器（#mma layout）
      // ← 对比 CUDA Tile IR：累加器在 Tensor Memory（tcgen05.alloc）
      %C_l0c = memref.alloc() : memref<128x128xf32, #hivm.address_space<l0c>>

      // UB Buffer：最终结果的后处理工作区（~256KB）
      %C_ub  = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>

      // =====================================================
      // 步骤 2：K 轴分块循环（核心 GEMM 逻辑）
      // ← 对比 HFusion：k 循环由编译器 AutoBlockify 自动生成
      // ← 对比 TTGIR：scf.for 显式循环，双缓冲 Software Pipeline
      // ← 对比 CUDA Tile IR：nv_tileas.for + producer/consumer
      // =====================================================

      scf.for %k = %c0 to %K step %TILE_K {

          // ---- 2.1 从 GM 加载 A 的当前 K 分块到 L0A ----

          // hivm.hir.load (gm → l0a)：
          //   触发 MTE 引擎执行 DMA 搬运
          //   数据路径：HBM(GM) → L1 → L0A（三级传输，对 HIVM 透明）
          //   同时完成格式转换：ND格式 → 分形（Fractal）格式（Cube 的最优输入）
          //   编译器（AutoSync）自动在后面插入同步屏障确保 L0A 数据就绪
          // ← 对比 TTGIR：insert_slice_async（cp.async）→ #shared（需 ldmatrix 再加载）
          //   HIVM 直接加载到 L0A（一步到位，无需额外 ldmatrix）
          // ← 对比 CUDA Tile IR：async.tiled_tma_load → SRAM → convert_layout
          //   HIVM 直接 gm→l0a，不经过 SRAM staging（路径更短）
          hivm.hir.load
              ins(%A_k_slice : memref<128x128xf16, #hivm.address_space<gm>>)
              outs(%A_l0a    : memref<128x128xf16, #hivm.address_space<l0a>>)
          // 编译器在此后自动插入同步：等待 MTE (GM→L0A) 完成
          // 对应原始 CANN 代码：SetFlag(MTE2, C), WaitFlag(C, MTE2)

          // ---- 2.2 从 GM 加载 B 的当前 K 分块到 L0B ----
          hivm.hir.load
              ins(%B_k_slice : memref<128x128xf16, #hivm.address_space<gm>>)
              outs(%B_l0b    : memref<128x128xf16, #hivm.address_space<l0b>>)
          // 同样，编译器自动在后面插入同步

          // ---- 2.3 Cube Unit 矩阵乘累加：L0A × L0B → L0C ----

          // hivm.hir.matmul：触发达芬奇 3D Cube Unit 执行矩阵乘法
          //   硬件单次计算粒度：16×16×16（固定值，即 Cube 的物理尺寸）
          //   对于 128×128×128：编译器展开为 (128/16)×(128/16)×(128/16) = 512 次
          //   数据路径：L0A × L0B → L0C（Cube Unit 直接读写，零延迟）
          //   accumulate=true：累加（而非清零），实现 K 轴多轮迭代的累加
          //
          // ← 对比 TTGIR：tt.dot → mma.sync.aligned.m16n8k16
          //   TTGIR: 16 条 mma.sync 指令（每 warp）
          //   HIVM:  512 次 Cube 调用（16×16×16 粒度，脉动阵列）
          //
          // ← 对比 CUDA Tile IR：nv_tileas.dot → tcgen05.mma
          //   两者都在专用 HW 单元执行，但 Cube 是脉动阵列，tcgen05 是 Warpgroup
          //
          // ← 对比 HFusion：linalg.matmul（无任何硬件信息）
          hivm.hir.matmul
              ins(%A_l0a, %B_l0b : memref<128x128xf16, #hivm.address_space<l0a>>,
                                    memref<128x128xf16, #hivm.address_space<l0b>>)
              outs(%C_l0c         : memref<128x128xf32, #hivm.address_space<l0c>>)
              {accumulate = true}
          // 编译器在此后自动插入同步：等待 Cube Unit 计算完成
          // 对应原始：SetFlag(C, MTE2) (Cube完成通知MTE可以继续)

      } // end scf.for（K 轴）

      // =====================================================
      // 步骤 3：将 L0C 累加结果搬出到 UB（供后续激活函数等 Vector 处理）
      // =====================================================

      // hivm.hir.move (l0c → ub)：
      //   将 Cube 的 fp32 输出从 L0C 搬入 UB（Vector Unit 工作区）
      //   这是因为后续可能需要 Vector Unit 处理（如加 bias、激活函数）
      //   ← 如果直接写回 GM，可以省略此步（HIVM 编译器会优化）
      hivm.hir.move
          ins(%C_l0c : memref<128x128xf32, #hivm.address_space<l0c>>)
          outs(%C_ub : memref<128x128xf32, #hivm.address_space<ub>>)

      // =====================================================
      // 步骤 4：将结果写回 GM（HBM）
      // =====================================================

      // hivm.hir.store (ub → gm)：
      //   触发 MTE 执行 UB → HBM 的 DMA 写回
      //   ← 对比 TTGIR：tt.store → st.global.v4.f32（线程级向量写）
      //   ← 对比 CUDA Tile IR：async.tiled_tma_store（TMA 引擎写回）
      hivm.hir.store
          ins(%C_ub  : memref<128x128xf32, #hivm.address_space<ub>>)
          outs(%C_gm : memref<128x128xf32, #hivm.address_space<gm>>)

      return
  }
} // end module

// ===========================================================
// HIVM Matmul IR 与其他三种 IR 的关键差异对比：
//
// ┌─────────────────┬──────────────────┬──────────────────────┬───────────────────┐
// │                 │ TTGIR            │ CUDA Tile IR         │ HIVM              │
// ├─────────────────┼──────────────────┼──────────────────────┼───────────────────┤
// │ 累加器位置       │ 寄存器(#mma)     │ Tensor Memory        │ L0C Buffer        │
// │ 数据加载路径     │ GM→Shared(cp.   │ GM→SRAM(TMA)        │ GM→L1→L0A/B      │
// │                 │ async)+ldmatrix  │ →寄存器              │ (MTE, 直达)       │
// │ K轴循环控制     │ scf.for+双缓冲   │ nv_tileas.for+       │ scf.for（编译器   │
// │                 │ Software Pipeline│ producer/consumer    │ AutoSync同步）    │
// │ Tensor Core粒度 │ m16n8k16        │ tcgen05.mma          │ 16×16×16(Cube)   │
// │ 同步机制        │ async_wait(显式) │ consumer_wait(显式)  │ AutoSync(自动)    │
// │ 写回机制        │ st.global.v4    │ TMA store            │ MTE store         │
// └─────────────────┴──────────────────┴──────────────────────┴───────────────────┘
//
// HIVM 的独特之处：
// 1. 累加器在 L0C（硬件专用，容量最大：256KB）
// 2. 数据直接加载到 L0A/L0B（无 SRAM staging），减少一次内存拷贝
// 3. Cube Unit 物理粒度 16×16×16（固定），脉动阵列设计
// 4. AutoSync Pass 自动插入同步（程序员可见的最底层，无需手写 SetFlag）
// ===========================================================
```

---

## 6. Triton 后端插件机制

### 6.1 架构设计：前端统一，后端插件化

```
Triton Python DSL (@triton.jit)
         │
         ▼
    TTIR（tt.* dialect）      ← 统一前端，硬件无关
         │
    ┌────┴──────────────────────────────────────┐
    │                                           │
    ▼                                           ▼
NVIDIA 后端                              Ascend 后端（triton-ascend）
（nvidia/ 子目录）                         （ascend/ 子目录）
    │                                           │
    ├─ TTGIR（ttg.* + Layout）                  ├─ Linalg IR（MLIR 公共方言）
    ├─ AccelerateMatmul Pass                    ├─ HFusion IR（Linalg 扩展）
    ├─ Software Pipeline Pass                   ├─ HFusionToHIVM 转换
    ├─ PTX 代码生成                              ├─ HIVM IR（达芬奇指令映射）
    └─ ptxas 汇编                               └─ bishengir-compile + CANN
```

### 6.2 Triton-Ascend 后端的关键 Pass

Triton-Ascend 作为 Ascend 硬件的 Triton 后端，实现了与 NVIDIA 路径不同的一套 Pass 流水线：

| Pass 名称 | 对应 NVIDIA Pass | 职责 |
|-----------|-----------------|------|
| `TritonToLinalg` | `ConvertTritonToTritonGPU` | TTIR → Linalg IR 转换 |
| `LinalgToHFusion` | — | Linalg → HFusion（昇腾特定）|
| `HFusionPreprocessing` | — | 类型合法化、OP 化简 |
| `HFusionFusion` | `PipelinePass`（部分） | 算子融合、Kernel 生成 |
| `HFusionToHIVM` | `TritonGPUToLLVM` | HFusion → HIVM 降低 |
| `AutoBlockify` | `PipelinePass` | K 轴自动 Tiling |
| `CVKernelMapping` | `AccelerateMatmul` | Cube+Vector Core 映射 |
| `AutoSync` | 隐含于 `insert_slice_async` | 自动插入同步屏障 |
| `PlanMemory` | 编译器推断 | 片上内存地址规划 |

### 6.3 CUDA Tile IR 在 Triton 生态中的定位

NVIDIA 已基于 CUDA Tile IR 开发了 Triton 的官方 NVIDIA 后端（替代原有的 TTGIR → PTX 路径）：

```
当前社区 Triton 编译路径（默认）：
  TTGIR → LLVM IR（NVPTX）→ PTX → SASS

NVIDIA Tile IR 官方后端路径：
  TTGIR → CUDA Tile IR（.cutile 字节码）
         │   ← 更好利用 TMA / tcgen05 等 sm_100+ 新特性
         ▼
      tileiras 编译器 → SASS
```

---

## 7. 三种 IR 核心差异横向对比

### 7.1 抽象层次对比

| 维度 | Triton (TTIR/TTGIR) | CUDA Tile IR | AscendNPU IR |
|------|---------------------|-------------|-------------|
| **最高抽象层** | TTIR：Tile 级操作，Python 直接编译 | cuTile Python：NumPy 风格 Tile 操作 | HFusion：Linalg 命名算子，无硬件细节 |
| **中间层** | TTGIR：GPU 感知布局，显式 warp/CTA | nv_tileaa：显式内存引用 | — |
| **低层** | LLVM IR：线程级展开 | nv_tileas：调度级汇编 + async pipeline | HIVM：硬件 Tile 级指令，显式地址空间 |
| **最终目标** | PTX（NVIDIA）/ NPU binary（Ascend）| SASS（cubin，NVIDIA 专属）| NPU 设备二进制（.o）|

### 7.2 并行粒度对比

| 维度 | Triton (NVIDIA) | CUDA Tile IR | AscendNPU IR |
|------|----------------|-------------|-------------|
| **并行单元** | CTA（Block）+ Warp（128 线程）| tile_block（线程透明）| AI Core（每 Core 独立）|
| **线程模型** | SIMT：128 线程协同（TTGIR Layout 描述）| 完全抽象：编译器决定线程映射 | 无线程概念：Cube/Vector/MTE 协同 |
| **矩阵计算粒度** | m16n8k16（Ampere）wgmma（Hopper）| tcgen05.mma（Blackwell 任意 Tile）| 16×16×16（Cube 物理粒度，固定）|
| **计算-访存重叠** | Software Pipeline（PipelinePass 自动）| TMA + producer/consumer（显式）| AutoSync（编译器自动）|

### 7.3 内存管理对比

| 维度 | Triton | CUDA Tile IR | AscendNPU HFusion | AscendNPU HIVM |
|------|--------|-------------|------------------|----------------|
| **内存一致性** | 编译器管理（强一致）| 框架保证（分级）| 完全透明（编译器）| 编译器自动同步（AutoSync）|
| **Shared/片上存储分配** | 编译器自动（alloc_tensor）| 程序员声明（alloc_tensor）| 完全透明 | 显式 memref.alloc + 地址空间 |
| **全局→片上搬运** | 隐式（tt.load 决定）| TMA 显式描述符 | 完全透明 | 显式 hivm.hir.load |
| **缓存层次** | Global + Shared（L2 自动）| Global + SRAM + Tensor Mem | 完全透明 | GM + L1 + L0A/B/C + UB（五级）|
| **同步机制** | async_wait（显式）| consumer_wait（显式）| 完全透明 | AutoSync（自动，对用户不可见）|

### 7.4 从同一 Triton 算子到四种 IR 的转换路径总结

```
同一份 Triton Python 代码 (@triton.jit)
          │
          ▼
       TTIR（统一）
      ╱              ╲
NVIDIA路径          Ascend路径（triton-ascend）
     │                        │
     ▼                        ▼
  TTGIR                  Linalg IR
(GPU Layout)                  │
     │                        ▼
     │                   HFusion IR
CUDA Tile IR            （命名算子）
（tileiras后端）               │
     │                        ▼
     ▼                   HIVM IR
   SASS               （硬件指令级）
（sm_100）                    │
                              ▼
                       NPU Binary
```

---

## 8. 竞争优势总结

### 8.1 Triton：跨硬件编程抽象与生态易用性

**核心优势**：
1. **跨平台可移植性**：同一份 `@triton.jit` 代码在 NVIDIA GPU（CUDA）和昇腾 NPU（via triton-ascend）上均可运行，生态统一
2. **高层次抽象**：程序员只需指定 BLOCK_SIZE，无需了解 warp/AI Core 内部细节
3. **PyTorch 生态深度集成**：`torch.compile` + Triton kernel，成为 PyTorch 自动 kernel fusion 的首选工具
4. **活跃的开源社区**：Flash Attention、PagedAttention 等关键算子的标准实现语言
5. **自动优化**：Software Pipeline、Prefetch、Layout 转换等由编译器自动完成

**局限性**：
- 对 NVIDIA 最新 Tensor Core（Hopper wgmma、Blackwell tcgen05）支持滞后
- 对昇腾 NPU 的支持成熟度尚不及 NVIDIA GPU

### 8.2 CUDA Tile IR：NVIDIA 新硬件特性深度适配

**核心优势**：
1. **原生 Tensor Core 抽象**：`ct.mma` 自动适配 m16n8k16 → wgmma → tcgen05，向前兼容
2. **原生 TMA 支持**：TMA 描述符管理完全由 Tile IR 处理，达到硬件带宽上限
3. **Blackwell 新特性一等公民**：Tensor Memory（tcgen05.alloc）是唯一原生支持路径
4. **跨代字节码稳定**：`.cutile` 字节码可在 sm_80 到 sm_120 上重新映射

**局限性**：
- 仅支持 NVIDIA GPU（不跨平台）
- 相比 Triton 生态较小，算子库不完善

### 8.3 AscendNPU IR：国产算力平台的分层开放与编译器驱动优化

**正确定位**：AscendNPU IR 不是要求程序员手写低层 IR，而是：
- **对用户**：通过 Triton-Ascend 使用与 NVIDIA 完全相同的 Python 语法
- **对编译器研究者**：提供 HFusion + HIVM 两层开放接口，支持自定义优化 Pass
- **对框架开发者**：提供 MLIR 标准接口，允许 PyTorch/TileLang 等框架接入

**核心优势**：
1. **自主可控**：全栈国产（华为昇腾 + 毕昇编译器 + AscendNPU IR），不依赖 NVIDIA/AMD 技术
2. **分层开放**：HFusion（Linalg 级）+ HIVM（Tile 级），框架按需选择对接层
3. **编译器自动优化**：AutoBlockify、CVKernelMapping、AutoSync 等 Pass 替代手动调优
4. **Triton 生态兼容**：通过 triton-ascend，直接复用 Triton 社区的算子代码
5. **MLIR 生态兼容**：符合标准 MLIR 规范，可接入 PyTorch（torch-mlir）、TileLang 等

**挑战与改进方向**：
- HIVM 层的极致性能调优（如 Ping-Pong 双缓冲）需要专业编译器知识
- 社区和文档相比 NVIDIA CUDA 生态尚不成熟

---

## 综合对比总结表

| 维度 | Triton | CUDA Tile IR | AscendNPU IR |
|------|--------|-------------|-------------|
| **前端语言** | Python（@triton.jit）| Python（@ct.kernel）| Python（@triton.jit，via triton-ascend）|
| **IR 层数** | TTIR → TTGIR → LLVM | cuda_tile → nv_tileaa → nv_tileas → LLVM | HFusion（Linalg）→ HIVM → binary |
| **并行粒度** | Block/Warp，Layout 显式 | tile_block，线程透明 | AI Core，三流水线自动调度 |
| **内存一致性** | 编译器强一致（async_wait）| 框架保证（consumer_wait）| 编译器自动（AutoSync）|
| **Tensor Core 指令** | mma.sync（Ampere）wgmma（Hopper）| tcgen05.mma（Blackwell）| 16×16×16 Cube（达芬奇）|
| **跨平台性** | 高（NVIDIA + AMD + Ascend via plugin）| 低（NVIDIA 独占）| 低（昇腾 NPU 独占）|
| **性能上限** | 良好（依赖编译器优化质量）| 极高（原生 Tensor Core 映射）| 极高（编译器全自动优化）|
| **开发效率** | 高（Python，接近算法表达）| 中（Python，但需理解 Tile 语义）| 高（与 Triton 相同 Python 语法）|
| **生态成熟度** | 最成熟（PyTorch 原生支持）| 新兴（CUDA 13.1 引入）| 发展中（国内主推，triton-ascend）|

---

*本报告 V2 修正了 V1 中关于 AscendNPU IR 前端的描述错误：AscendNPU IR 的主要前端是 Triton-Ascend，开发者使用与 NVIDIA Triton 相同的 Python 语法编写算子。报告新增了 AscendNPU IR 双层方言（HFusion + HIVM）的详细分析，以及 Vector Add 和 Matmul 的四种 IR 完整注释对比（TTGIR、CUDA Tile IR nv_tileas、HFusion、HIVM）。*
